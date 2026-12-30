// include/basalt/models/qwen4a3b/vulkan_model.hpp - Qwen4-35B-A3B on any backend::Device that has the ops: the model adapter over the offload layer and the
// backend interface. It reads the pack with the offload reader (offload::read_pack), places its tensors on the device, and runs the token path of the engine's
// decode (decode/layer_run.cpp: the hyper-connection read, the block, the write, twice a layer; the n-gram block before layer 1; the final mixer, the int8 head and the
// pick) on the table's ops. Nothing of the CUDA engine is used or changed; the reference is that engine's semantics, read.
//
// Placement (VulkanOptions):
//   * the dense layer tensors (the int8 projections, the FP8 hyper-connection matrices, the BF16 and f32 small tensors) are one bundle a layer (offload::LayerBundles),
//     resident when `layer_budget_bytes` holds them all (0: no bound) and otherwise a resident prefix and a LayerRing of slots the rest stream through;
//   * the embedding, the head and the final mixer are loaded once and stay;
//   * the experts: `expert_card_slots` of each layer's experts on the card (ExpertHomes, ExpertStream banks), every expert in RAM (the arena), the router's picks served
//     by MoeHandoff, the host's experts by the engine's CPU expert pool (offload::HostExperts);
//   * the n-gram table's rows are read from the pack (offload::PleRows, direct reads or RAM).
// NVFP4 experts, or STQ-Trellis (PAIR1) experts at a rate each (layout v8's per-expert types 192 to 212; the card's through the stq ops, the host's through the engine's CPU
// kernels, the slots of ExpertHomes in capacity classes); a pack of one of them. A pack with MXFP8, another trellis family or a mix is refused with the reason.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/op_model.hpp"
#include "basalt/backend/workload.hpp"
#include "basalt/offload/layer_ring.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/offload/ple_rows.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4a3b {

/// The most rows a prompt chunk may have: what the hand-off's plan holds with the model's 8 experts a row. The
/// default of the callers stays 16 until the chunks of more rows are measured on the device.
inline constexpr int kMaxPrefillChunk = offload::kHandoffMaxPairs / 8;
/// A prompt's pass of at most this many rows runs to its end when it is cancelled; one of more asks for a stop before every layer, with at most kLayersAhead layers queued behind the one that
/// runs, so a cancel waits for two layers at most. Calculated from the 14.6 ms a row a GB10 took in 2026-12: a pass of 64 rows is 0.93 s, two of the 40 layers of a pass of 2048 rows 1.5 s.
inline constexpr int kUnstoppedRows = 64;
inline constexpr int kLayersAhead = 1;
/// The most rows of a decode window: the accepted token and its drafts, or the rows of a scoring request. The rewind log keeps this many rows a window, whatever the prompt's chunk is.
inline constexpr int kDecodeWindowRows = 16;

class Dflash2Weights;

struct VulkanOptions {
    uint64_t layer_budget_bytes = 0;     ///< device bytes the layer bundles may take (resident + ring); 0: every layer resident
    int ring_slots = 2;
    int expert_card_slots = 0;           ///< experts of each layer on the card (0: every expert through the host)
    int max_cells = 4096;                ///< the KV capacity in cells (a multiple of 4)
    bool hc_act_e4m3 = false;            ///< a diagnostic: the hyper-connection read's products read E4M3-rounded activations, as the engine's FP8 read does (vk hc_read act_e4m3)
    bool dense_act_w8a8 = false;         ///< a diagnostic: the dense int8 projections read activations rounded to int8 with one scale a token (amax / 127), as the engine's int8 product does
    /// dense_act_w8a8 holds only for passes of at least this many rows; 1: every pass, a decode step too. With kPromptRows the chunks of a prompt alone are rounded, as the CUDA engine rounds them when it
    /// reads a prompt, and a decode step, a drafting window and a short rest of a prompt are not: the bits then depend on how the prompt was cut into chunks (model_run --dense-act prompt).
    int dense_act_min_rows = 1;
    static constexpr int kPromptRows = 32;
    static_assert(kPromptRows > kDecodeWindowRows, "a drafting window is never rounded as a prompt's chunk");
    /// Whether a pass of `rows` rows rounds the activations of the dense int8 projections.
    bool rounds_dense_act(int rows) const { return dense_act_w8a8 && rows >= dense_act_min_rows; }
    bool expert_act_f16 = false;         ///< a diagnostic: the experts read f16-rounded activations (as the CUDA engine's card tiles do) instead of the Q8_0 rule shared with the host
    bool serialize = false;              ///< a diagnostic: the device is idled after each stage of a step (and after each op of the card's experts), so a result that changes with it has a missing dependency
    uint64_t allocation_limit_bytes = 0; ///< the most one allocation holds (a bank is one allocation); 0: the device's own. The banks are cut by the smaller of this and binding_range_bytes
    uint64_t binding_range_bytes = 0;    ///< the most one buffer binding spans, which the cache's pools are split by (banks of whole pages); 0: the device's own (model_run --plan: none, one bank)
    offload::PleIo ple_io = offload::PleIo::Auto;
    int host_workers = 0;                ///< the CPU expert pool's threads; 0: the pool's default
    bool device_routing = true;          ///< with every expert on the card, route on the device (HandoffConfig::device_routing): no host wait in a layer
    bool fusion = false;                 ///< OFF by default until a GB10 has measured it (model_run --fusion): the fused forms of ops that were several dispatches (hc_read's norms and scale+silu, the shared expert's tail): the same bits, fewer dispatches; false is the A/B
    bool batch_host_routed = false;      ///< with experts on the host, batch the decode step too (default: that step runs its commands one by one, as measured faster; the prompt chunks stay batched)
    /// The NVFP4 experts' kernel (backend::ExpertKernel): Fp16 (cooperative matrices) adds in another order than the plain one, so the logits differ in their last bits, the same whatever the chunk or
    /// window. By name it runs or the model does not open; Auto takes the plain one where it cannot run, and the `kernels:` line says why.
    backend::ExpertKernel expert_kernel = backend::ExpertKernel::Plain;
    /// Alternative kernel forms (backend::KernelChoices), all off by default: the NVFP4 experts with 4 or 8 weight rows a workgroup, the BF16 matvec with 4, and the reduction tree through subgroup
    /// shuffles where the device's subgroups are always 32 wide. Every one gives the plain kernels' bits; which are faster is a measurement on the device (the microbench).
    int expert_rows = 0;
    bool expert_one_token = false;     ///< the coded experts of ONE TOKEN (backend::KernelChoices::expert_one_token): a workgroup reads a row's whole weight in one round trip; for a decode step only, and not bit for bit the other kernels' (model_run --expert-one-token)
    bool dense_rows = false;
    int dense_tokens_min_rows = 64;    ///< dense_tokens (below) runs only for matvecs of at least this many rows, i.e. for prompt chunks of 64 rows and more, never for a decode step or a drafting window (they get slower with it); the same bits either way. model_run --dense-min-rows
    bool dense_tokens = false;         ///< the dense matvecs and the int8 head of a window with a workgroup a (row, 16 tokens) (backend::KernelChoices::dense_tokens): a weight read once for the window; the same bits
    bool dense_matrix = false;         ///< the dense int8, FP8 and BF16 products of a window on fp16 cooperative matrices (backend::KernelChoices::dense_matrix): the activations are coded into fp16 values and a scale a token; not the plain form's bits, but a token's bits do not depend on the window's other tokens (model_run --dense-matrix)
    bool int8_matrix = false;          ///< the int8 head's whole-number product on int8 cooperative matrices (backend::KernelChoices::int8_matrix): the activations are rounded to int8 a token and the sum is an int32 on the matrices; the plain form's bits, bit for bit (model_run --int8-matrix)
    bool shuffle_tree = false;
    bool hazard_barriers = false;        ///< a command in a batch is ordered after the commands before it only where it conflicts with them (needs batch_commands): independent commands overlap; the same bits
    bool attend_lanes = false;         ///< decode attention's partials with a lane a (cell, query head) where the device takes a 512-lane workgroup and ~31 KiB of shared memory (else the plain attention)
    /// The forms the device runs by default (Device::default_kernels: the proven ones the device can take) are on without an option; the options above only ask for more. This turns forms OFF, by the
    /// names of backend::KernelChoices' fields separated by commas, or "all" (model_run --kernels-off): for tests and for finding faults. An unknown name is refused with the valid names.
    std::string kernels_off;
    bool false_ids_for_test = false;   ///< test hook (HandoffConfig::false_ids_for_test): a pass must fail and say why, never go on to a token
    int flush_layers = 0;              ///< a decode step submits what it has recorded after every this many layers (0: one submit a step). The GPU then starts after the first layers are recorded, not after the whole step; the commands, their order and the results are the same
    bool route_rank = false;           ///< the router's top-k by rank, not k barrier passes (backend::KernelChoices::route_rank): the same experts and weights
    bool act_lanes = false;            ///< the experts' activation rounding with a lane an element (backend::KernelChoices::act_lanes): the same bits
    bool argmax_split = false;        ///< the pick over the vocabulary in two stages on many workgroups (backend::KernelChoices::argmax_split): the same token
    bool ple_late = false;           ///< read the token's n-gram rows while the first layers run: the step is submitted up to the n-gram block, and the host hashes and reads the rows (and uploads them, queue-ordered behind what runs) while the GPU executes; the same commands and bits. Needs batching
    bool batch_commands = true;          ///< submit a step's commands in batches (Device::set_batching) instead of one by one: the same bits, about 2 submits a layer instead of ~50
    double rope_freq_base = 0;           ///< 0: the pack's qwen4exp.rope.freq_base (1e7 when it names none)
    double rope_scaling_factor = 0;      ///< 0: the pack's own rope.scaling.factor; the factor the request carries (--rope-scale F) when it has one
    bool kv_int8 = false;                ///< the K and V caches as int8 codes with an f16 scale per 64 values (the engine's --kv int8): half the cache; the rule is the op's (backend kv_append)
    int prefill_chunk = 1;               ///< the prompt tokens one layer pass takes in prefill(): 1 (the default) is the token-by-token path, 2 to kMaxPrefillChunk batches (device scratch for that many rows is kept)
    int sequences = 1;                   ///< the sequences the model holds, each with max_cells cells and a state of its own (VulkanModel::beside): all of them are allocated by open()
    int rewind_windows = 0;              ///< how many of the latest calls made while armed (arm_rewind) can be taken back; 0 keeps nothing and costs nothing
    std::vector<int> hidden_layers;      ///< the layers whose completed output a drafter reads of every token, in its order (VulkanModel::last_pass); empty keeps nothing and costs nothing
    /// The pack's own drafter (read_pack_drafter), which the model then runs on its device and hands out (VulkanModel::drafter()); null: none, and nothing of it costs. Set by draft_with(), which
    /// sets hidden_layers as well. Needs rewind_windows, and prefill_chunk of 2 or more; refused with dense_tokens, which is slower on the few rows of a drafting window.
    std::shared_ptr<const Dflash2Weights> drafter;
};

/// The drafter a pack carries.
struct PackDrafter {
    std::string kind;                                ///< by its name; empty: the pack has none. A DFlash 2 drafter goes before the MTP head or a DMTP block beside it
    std::shared_ptr<const Dflash2Weights> weights;   ///< null: it does not run here
    std::string refused;                             ///< why, in words
};
PackDrafter read_pack_drafter(const offload::Pack& pack);
/// `opt` for a model that runs `drafter`.
void draft_with(VulkanOptions& opt, std::shared_ptr<const Dflash2Weights> drafter);

/// Where the device and the host memory go, in bytes, from the pack and the options alone (no device).
struct MemoryReport {
    uint64_t embedding = 0, head = 0, output_mixer = 0;
    uint64_t layer_bundles = 0;          ///< every layer's bundle
    std::vector<uint64_t> layer_sizes;   ///< each layer's bundle, in layer order (the sizing reads the ring's smallest plan from them)
    uint64_t layers_resident = 0, ring = 0;
    uint64_t experts_card = 0;           ///< card_slots x layers x slot
    uint64_t kv = 0, scratch = 0;        ///< kv: the cells and the state of every sequence
    uint64_t qsa_scratch = 0;             ///< the attention layers' scratch: the selection, the steps, the blocks' scores and the partials, a layer each (of scratch)
    int sequences = 1;                   ///< VulkanOptions::sequences
    uint64_t sequence = 0;               ///< the most one more sequence takes, of kv and scratch together
    uint64_t handoff_host = 0;           ///< host: the hand-off's buffers the device reads (they grow with the prompt chunk)
    uint64_t chunk_buffer = 0;           ///< the largest single buffer that grows with the prompt chunk: it must fit one binding and one allocation
    uint64_t drafter = 0;                ///< the pack's drafter: its weights, its ring and its rows (VulkanOptions::drafter)
    uint64_t checkpoint_block = 0;            ///< host: one checkpoint of the running state (what the server's prompt and conversation caches hold blocks of)
    uint64_t experts_ram = 0, ple_table = 0;   ///< host: the arena (every expert) and the n-gram table (only with ple_io ram)
    int resident_layers = 0, ring_slots = 0;
    int kv_banks = 1, kv_pages_per_bank = 0;   ///< each attention layer's K and V pools: banks of whole pages when the pool is above one binding
    uint64_t device_total() const { return embedding + head + output_mixer + layers_resident + ring + experts_card + kv + scratch + drafter; }
    std::string text() const;
};

/// A refusal in words, or empty: a pack this adapter reads (dense_i8 projections, NVFP4 experts, every tensor the layers name).
std::string refusal(const offload::Pack& pack);

/// What the model needs of a backend: the ops its forward calls, the element formats of its tensors and the device bytes it keeps (the report's total).
backend::Workload workload_of(const offload::Pack& pack, const VulkanOptions& opt);

/// The rotation the pack's own keys resolve to, in words (model_run --plan prints it): empty with the reason in `err` when the keys name something this adapter does not read.
bool rope_description(const std::string& path, const offload::PackProfile& profile, const VulkanOptions& opt, std::string& text, std::string& err);

/// The memory the options ask for, from the pack alone.
bool plan_memory(const offload::Pack& pack, const VulkanOptions& opt, MemoryReport& out, std::string& err);

/// What a step leaves for a test to look at (each costs a download and a wait): the row the experts of each layer read, the stack after each layer, the final
/// mixer's output (the head's input), and the n-gram rows of the token.
/// One op's output at a step, downloaded (for the per-op comparison of two runs): the row the experts read, the block, the router's logits, and so on.
struct TracedOp {
    std::string name;
    int layer = -1;
    std::vector<float> values;
};

struct StepTrace {
    bool want_ops = false;               ///< set by the caller: also keep every op's output below (each costs a download and a wait)
    bool want_experts_hidden = false;    ///< set by the caller, with want_ops: also the hidden rows of the experts of a layer ("experts_hidden"; whole only where the card runs every expert)
    std::string only_op;                 ///< set by the caller, with want_ops: keep the outputs of the ops of this name alone; empty: all
    std::vector<TracedOp> ops;           ///< in the order the step ran them
    std::vector<std::vector<float>> expert_input, stacks;
    std::vector<float> head_input, ple_rows;
};

/// Which rows of a batched step get logits: none (a prompt's middle chunks), the last row's (the end of a prompt), or every row's (the parity tests).
using backend::HeadRows;

/// Where the HOST's time of decode steps went (VulkanModel::step), summed over `steps` steps: what the GPU timestamps do not show. Wall clock, milliseconds.
struct StepTimes {
    int steps = 0;
    double ple_ms = 0;       ///< the n-gram rows of the token (PleRows::embed: the hash and the table reads)
    double upload_ms = 0;    ///< the token, the position and the n-gram rows uploaded, the embedding recorded
    double layers_ms = 0;    ///< the layers recorded (every dispatch call, the per-layer uploads, the hand-off)
    double head_ms = 0;      ///< the final mixer, the head and the argmax recorded
    double wait_ms = 0;      ///< the readback of the pick: the submit of what is gathered, the wait for the GPU, the copy back
    double total_ms = 0;     ///< the whole call
    double lead_ms = 0;      ///< from the start of the call to the first submit of the step's commands: how long the GPU waits for the host at the start of a step
};

struct Seq;   // one sequence of the model (vulkan_model_core.hpp)

class VulkanModel final : public backend::OpModel {
public:
    VulkanModel();
    ~VulkanModel() override;
    VulkanModel(const VulkanModel&) = delete;
    VulkanModel& operator=(const VulkanModel&) = delete;

    /// Reads the pack at `path` against `profile`, refuses what it cannot run, places the tensors and opens the hand-off. `dev` must outlive the model.
    bool open(backend::Device& dev, const offload::PackProfile& profile, const std::string& path, const VulkanOptions& opt, std::string& err);
    bool is_open() const;
    /// Instead of open(): this object is the next sequence of `first`, an open model that was asked for more (VulkanOptions::sequences). They share the weights, the scratch and the device, which
    /// stay until the last of them goes, and take turns: one call at a time, from one thread. The pack's drafter stays with the first.
    bool open_beside(VulkanModel& first, std::string& err);
    std::unique_ptr<backend::OpModel> beside(std::string& err) override;

    // backend::OpModel (the serving session's view): these run the model's own step, step_batch, reset, position and vocab below
    backend::Device& device() override;
    bool step(int token, std::vector<float>* logits, int& greedy, std::string& err) override { return step(token, logits, greedy, err, nullptr); }
    bool step_batch(const int32_t* tokens, int n, HeadRows head, std::vector<float>* logits, std::vector<int>* greedy, std::string& err) override {
        return step_batch(tokens, n, head, logits, greedy, err, nullptr);
    }
    bool last_logits(std::vector<float>& out, std::string& err) override;
    int max_rows() const override;
    int window_rows() const override;  ///< the smaller of max_rows() and kDecodeWindowRows
    int draft_rows() const override;   ///< window_rows() when rewind windows are kept, else 1
    int capacity() const override;

    /// Runs one token at the next position: the logits of the next token (when `logits` is given) and the device's greedy pick.
    bool step(int token, std::vector<float>* logits, int& greedy, std::string& err, StepTrace* trace);
    /// Runs `n` tokens (1 to prefill_chunk) at the next positions in ONE pass over the layers: the dense products over n rows, the delta-net recurrence over the rows in order, the n new keys
    /// written and each query attending causally (a query sees the cells up to its own), the experts over n rows, the n-gram block and the hash over n tokens. Each row's arithmetic is
    /// the one-token step's (the ops are the same per row), so the state after the pass is the state after n step() calls, and what differs, if anything, is stated by the tests.
    /// `head` picks the rows that get the final mixer, the int8 head and the pick: `logits` then holds [rows][vocab] and `greedy` one pick a row (either may be null).
    /// A trace gets the stack after each layer of ALL n rows (stacks[l] is [n][hc * n_embd]), and the rows the experts read the same way.
    bool step_batch(const int32_t* tokens, int n, HeadRows head, std::vector<float>* logits, std::vector<int>* greedy, std::string& err, StepTrace* trace);
    /// Feeds a prompt of `n` tokens in chunks of `prefill_chunk` (a chunk of 1 is step()); only the last token gets logits and a pick.
    bool prefill(const int32_t* tokens, int n, std::vector<float>* logits_last, int& greedy_last, std::string& err);
    /// Forgets the sequence (the state of every delta-net layer, the caches, the history of the n-gram block); the next step is position 0.
    bool reset(std::string& err) override;

    /// While on, a step() or step_batch() can be taken back by rewind_to, as long as it is among the last VulkanOptions::rewind_windows of them. For windows that hold drafts:
    /// each such call first copies the running state (about 66 MB for this model). Off (the default), or with rewind_windows 0, a call makes the commands it always made.
    void arm_rewind(bool on) override;
    void set_stop(std::function<bool()> stop) override;   ///< asked before each layer of a pass of more than kUnstoppedRows rows
    bool stopped() const override;
    /// The next token is the one at position `pos` again: the rows before it are kept, everything after it is as if it had not been read. `pos` is the current position (nothing
    /// happens), 0, or a row of a call that can be taken back (that call's position + K keeps its first K rows). Any other is refused in words and changes nothing.
    bool rewind_to(int pos, std::string& err) override;
    /// The running state (what a rewind cannot rebuild from the cells) as host bytes, at position(): for returning to a position later than rewind_windows reaches, as after a
    /// prompt's shared prefix. Taken between calls, between two prefill() calls too; it waits for the device.
    uint64_t running_bytes() const override;
    bool save_running(uint8_t* dst, uint64_t bytes, std::string& err) override;
    /// Back to the position a checkpoint was saved at. The cells are not in it: this sequence must have read the same tokens up to `pos` and not have replaced them since, which is
    /// checked against its own token history; otherwise it is refused in words and nothing changes.
    bool restore_running(int pos, const uint8_t* src, uint64_t bytes, std::string& err) override;
    /// The attention layers' cells (the pools and the pooled keys, in position order whatever banks hold them) to and from the host, for a conversation parked out of the
    /// device. Written at position 0, then adopt(): the model goes on as the sequence of those tokens.
    std::vector<CellLayer> cell_layers() const override;
    bool read_cells(int layer, CellPart part, uint64_t offset, void* host, uint64_t bytes, std::string& err) override;
    bool write_cells(int layer, CellPart part, uint64_t offset, const void* host, uint64_t bytes, std::string& err) override;
    bool adopt(const int32_t* tokens, int n, const uint8_t* running, uint64_t bytes, std::string& err) override;

    /// What the last pass, a step() or a step_batch(), left of its rows for a drafter, until the next one; a rewind_to() leaves it as it is. No rows after a pass that failed, and without
    /// VulkanOptions::hidden_layers. `hidden` is f32 [rows][layers][n_embd]: for each layer asked for, the row the next layer's attention half reads (the hyper-connection read's output).
    struct LastPass {
        backend::Span hidden;
        const int32_t* tokens = nullptr;   ///< the rows' tokens
        int rows = 0;
    };
    LastPass last_pass() const;
    /// The pack's drafter over those rows (VulkanOptions::drafter), or null.
    backend::OpDrafter* drafter() override;
    bool keeps_row_logits() const override { return true; }
    bool row_logits(int row, std::vector<float>& out, std::string& err) override;

    int position() const override;
    int vocab() const override;

    const offload::Pack& pack() const;
    const MemoryReport& memory() const;
    /// The options the model runs with: what it was opened with, and what the device decided since (the kernel forms it takes, the batching it does).
    const VulkanOptions& options() const;
    offload::HandoffReport handoff_report() const;
    /// The host's time in the decode steps so far (step(), not step_batch()).
    StepTimes step_times() const;
    offload::RingCounters ring_counters() const;
    /// The startup lines: the pack, the placement and the memory.
    std::string startup() const override;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;   // shared by the sequences of one model
    Seq* seq_;                     // this object's, one of impl_'s
};

}  // namespace basalt::models::qwen4a3b
