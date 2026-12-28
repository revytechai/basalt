// include/basalt/offload/moe_handoff.hpp - the per-layer router -> host -> combine protocol of a mixture-of-experts layer whose experts
// are partly on the card and partly in RAM, over timeline events and no spinning. The shape is the one Qwen4's decode tail has (a ring of
// ids and rows the host serves while the card computes its own entries, then a combine that takes every row from where its tier left it):
//
//   begin   on the compute queue: the router writes ids and weights, and the layer's input rows are copied, into one host-visible buffer
//           (H_in); then event T.
//   serve   the host: waits for T (bounded), looks the ids up in ExpertHomes, rounds the rows once (the same rows for the card and the
//           host, so a pair rounds alike wherever it runs), and queues the card's part: the rows of the card's pairs gathered, gate/up
//           (the hidden rows rounded to Q8_0 on the device between them) and down, the results placed at their pairs. If any pair is off the card it queues a host event E
//           and, behind it, the copy of the host's rows into the pairs' places; then the combine and the layer's done event. Then it
//           runs the host's experts (the caller's hook) into H_out and fires E. The card's experts run while the host's do.
//   finish  waits (bounded) for the done event; a host that never fired ends in a timeout that names the layer, not in a hang.
//
// The device reads H_in, the rounded rows, the plan and H_out where they are (host_as_buffer); the host writes them before the submit
// that reads them. A layer with no pair off the card makes no E. The card's experts are read through the banked ops (a table of the
// bank and the byte offset of each expert's blob), so a slot may be padded past its blob: the table says where each blob starts.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/offload/expert_homes.hpp"
#include "basalt/offload/expert_stream.hpp"
#include "basalt/offload/pair_plan.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace basalt::offload {

constexpr int kHandoffMaxPairs = backend::kMoePlanMaxPairs;   // rows * k a layer may route: what the device builds a plan of
constexpr int kHandoffGroupMax = 16;                        // rows of one expert in a job: the stq ops' token bound and the grouped shaders' rows

/// What a hand-off's buffers take for `rows` rows of `k` experts: the device's, the host's that the device reads, and the largest single one. `stq`: with the trellis experts' scratch;
/// `coded`: with the codes and scales of the coded experts.
struct HandoffBytes { uint64_t device = 0, host = 0, largest = 0; };
HandoffBytes handoff_bytes(int rows, int k, int n_embd, int n_ff, int n_expert, bool stq, bool coded = false);

struct HandoffConfig {
    int rows_max = 16;
    int k = 8;                          ///< experts a row routes to
    int n_embd = 0, n_ff = 0, n_expert = 0;
    backend::ExpertFormat fmt = backend::ExpertFormat::Nvfp4;
    uint64_t blob_bytes = 0;            ///< one expert's blob; a slot may be larger (padded), never smaller (fmt Stq: unused, each blob has its own size)
    /// fmt Stq: the type of each expert's blob, [layer * n_expert + expert], an STQ-Trellis PAIR1 type 192 + (n - 24) / 2. The blob of an expert
    /// is [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d] at its own rate, and a layer's rates may differ expert by expert.
    std::vector<int> expert_types;
    float swiglu_limit = 0.0f;
    bool renorm = true;
    float renorm_floor = 6.103515625e-05f;   ///< 2^-14
    uint64_t stall_ns = 0;              ///< for tests: how long a wait for the device or the host may take before it is an error; 0: the device's own bound (Device::host_wait_bound_ns)
    /// The card's pairs are grouped by expert and each expert's gate/up and down run once over all its rows (up to group_max rows a job, more rows another job), the weights
    /// decoded once an expert; false: one chain a pair, as before (the bits are the same, the dispatches are not).
    bool group_experts = true;
    /// Rows of one expert a job takes, whose weights are then read and decoded once: 0, the default, is the most the expert kernel that runs takes (kHandoffGroupMax for the grouped shaders and the
    /// stq ops, Device::coded_group_max for the coded experts); a smaller number stands.
    int group_max = 0;
    bool false_ids_for_test = false;    ///< test hook, device routing: the plans are made as if the model had one expert, so the router's others are outside it; check_plans must say so
    // test hooks, off in production: the host never fires its event; the host rows are zeroed after they were written
    bool never_fire_for_test = false;
    bool zero_rows_for_test = false;
    /// a diagnostic: the device is synchronised (idle) after every op the card's part queues, so no op can overlap another or read what an earlier one has not finished writing.
    /// A run whose result changes with this on has a missing dependency; one that does not has an arithmetic difference.
    bool serialize = false;
    /// a diagnostic: the experts read f16-rounded activations (the rows, and the hidden rows between the two products) instead of the host's Q8_0 rule, as the other engine's
    /// card tiles do; the card's part only reads them, and the hidden rows go through the host for the rounding (slow). Off by default.
    bool act_f16 = false;
    bool wrong_group_for_test = false;  ///< test hook: a group takes the rows of the next expert too, under its own weights: those rows must come out wrong
    /// STQ experts: the whole layer's card pairs through ONE dispatch an op (backend::OpTable::stq_experts), each expert's rate and blob read from tables on the device, the rows read
    /// and the results written in place. false (or a backend without the op, or group_experts off): a chain of ten ops a job.
    bool batch_experts = true;
    bool wrong_rate_for_test = false;   ///< test hook: each pair reads the NEXT pair's rate; its blob decodes at another rate, so its rows must come out wrong
    /// ROUTING ON THE DEVICE. When every expert of every layer has a card slot (so no pair is ever the host's, and no expert moves), the router's choices, the grouping of the pairs by expert and the
    /// experts' tables are built by the device (the moe_plan op) and the layer's experts and combine are queued behind the router with no host in between: no readback of the router's output,
    /// no event, no host wait; with command batching a whole token is one submit. The results are the host-routed ones, bit for bit (the same order and jobs, pair_plan.hpp). With any expert
    /// off the card the host must see the router's choices (one wait on the router's event a layer, the minimum: it cannot compute its experts without the ids), and this does nothing.
    /// It needs the ops moe_plan, moe_route, moe_combine, and for FP4 and MXFP8 the grouped banked ops and quantize_q8_0, for STQ stq_experts; a backend without them runs the host's path.
    bool device_routing = true;
    /// The host-routed layer waits for the router's event (it must) and NOT for its own done event: finish() returns at once and the events are let go when the next layer's router wait (which the
    /// queue order puts after them) has returned. Everything the host writes for the next layer (the plan, the rounded rows, its rows) it writes after that wait. One host round trip a layer, not two.
    bool defer_done_wait = true;
};

/// One pair the host computes: pair index `pair` = row * k + j, the expert, and which row of the rounded input it reads.
struct HostPair {
    int pair = 0;
    int row = 0;
    int expert = 0;
};

struct HostHooks {
    /// Rounds `rows` input rows once, as the host's kernels take them; the card reads the rounded rows too. Empty: the rows as they are.
    std::function<void(int rows, const float* x, float* rounded)> quantise;
    /// Computes the host's pairs from the rounded rows: pair p's output row (n_embd floats) goes to out + p * n_embd.
    std::function<backend::Outcome(int layer, const std::vector<HostPair>& pairs, const float* rounded, float* out)> compute;
};

struct HandoffReport {
    int64_t layers = 0, card_pairs = 0, host_pairs = 0;
    double wait_us_sum = 0, wait_us_max = 0;   ///< the host's wait for the router's event, per layer
    double wait_us_mean() const { return layers ? wait_us_sum / (double) layers : 0.0; }
};

class MoeHandoff {
public:
    MoeHandoff(backend::Device& dev, ExpertHomes& homes, ExpertStream& stream, const HandoffConfig& cfg);
    ~MoeHandoff();
    MoeHandoff(const MoeHandoff&) = delete;
    MoeHandoff& operator=(const MoeHandoff&) = delete;

    backend::Outcome open();
    /// The layer before did not run to its end: its events go, so the next layer may begin (the model's state was
    /// reset, or the layer failed). A host event dropped unfired is completed, so the queue behind it ends.
    void abort();
    /// Queues the router and the copy of `x` ([rows][n_embd] f32, a device span) to the host, then event T.
    backend::Outcome begin(int layer, backend::Span logits, backend::Span x, int rows);
    /// The host's side of the layer (see the header comment); returns when the host's rows are written and E is fired.
    backend::Outcome serve(int layer, HostHooks& hooks);
    /// Ends the layer. The rows are in output() for what is queued on the device's queue afterwards. The host may read them at once only when the layer was served by the host without
    /// defer_done_wait: then this waits for the combine. Routed on the device, or with the wait deferred, a readback on the queue comes first.
    backend::Outcome finish();
    /// Routed on the device: what the plans of the passes since the last call had to say about their experts (MoePlanArgs::faults), as an error that names the layer; else ok. To be called when the
    /// pass was waited for, before anything it computed is used: a readback on the device's queue ends with the barrier this needs. Reads host memory, no command and no wait of its own.
    backend::Outcome check_plans();
    /// The combined rows [rows][n_embd] f32 of the layer last served.
    backend::Span output() const { return out_span_; }
    /// The hidden rows of the layer's pairs, [pair][n_ff] in the plan's order, as gate and up left them: whole only where the card ran every pair. For a trace.
    backend::Span hidden_rows() const { return {hh_, 0, (uint64_t) rows_ * (uint64_t) cfg_.k * (uint64_t) cfg_.n_ff, backend::Dtype::F32}; }
    /// True when the layers are routed on the device (no host wait a layer): decided at open().
    bool device_routed() const { return dev_route_; }
    /// What each row's lookup found, for the promotions the caller makes.
    const std::vector<Lookup>& lookups() const { return lookups_; }
    HandoffReport report() const { return report_; }

private:
    struct Shared {   // a host buffer and its device view
        backend::HostBuffer host;
        backend::Buffer view;
    };
    backend::Outcome make_shared(uint64_t bytes, Shared& s, const char* what);
    /// open(), in the order it does them (moe_handoff.cpp).
    backend::Outcome open_check(bool stq, int pairs_max);
    backend::Outcome open_host_buffers(int pairs_max);
    backend::Outcome open_device_buffers(bool stq, int pairs_max);
    backend::Outcome open_device_routing(bool stq, int pairs_max);
    bool device_routing_possible(bool stq, int pairs_max) const;
    backend::Outcome build_layer_table(int l, bool stq, const std::vector<int32_t>& every);
    backend::Span f32(const Shared& s, uint64_t byte_off, uint64_t count) const;
    void close();
    uint64_t wait_bound_ns() const { return cfg_.stall_ns != 0 ? cfg_.stall_ns : dev_.host_wait_bound_ns(); }

    backend::Device& dev_;
    ExpertHomes& homes_;
    ExpertStream& stream_;
    HandoffConfig cfg_;
    bool open_ = false;
    Shared hin_, hxq_, hplan_, hout_, htab_;   // htab_: the banked ops' table, [expert][bank, byte offset]
    backend::Buffer xp_, hh_, hq_, yy_, parts_, out_;
    // fmt Stq: a pair's scratch, one region a pair so no pair's chain reads another's (qi codes and block scales of the gate/up input, gate, up, the SwiGLU's out, the down input's)
    backend::Buffer sq_qg_, sq_dg_, sq_qu_, sq_du_, sq_g_, sq_u_, sq_qd_, sq_dd_;
    backend::Buffer sq_qgu_, sq_dgu_, sq_gu_;   // the batched form's: the gate's and the up's together, [which][pair][...]
    /// The coded NVFP4 experts (Device::coded_experts, read at open(): select the kernels first): the rows and the hidden rows as codes and block scales, and the card's pairs through moe_experts.
    bool coded_ = false;
    backend::Buffer codes_x_, scales_x_, codes_h_, scales_h_;
    backend::Outcome open_check_coded();
    backend::Outcome serve_coded(const backend::ExpertBanks& banks, backend::Span ids, backend::Span x, backend::Span y, int rows, int pairs);
    /// A job: `count` consecutive card pairs (in the plan's order) of one expert, from `first`.
    using Job = PairJob;
    /// The card's C pairs (the plan's experts, sorted by expert when grouped) through the stq ops, a chain a job over its rows (fills yy_).
    backend::Outcome serve_stq(int layer, int C, const std::vector<Job>& jobs);
    /// serve(), in the order it does them (moe_handoff.cpp): one layer's frame, the router's wait, the lookups, the card's order, the rounded rows, the card's part (three forms), the combine, the host's experts.
    struct ServeFrame;
    backend::Outcome serve_wait(ServeFrame& f);
    void serve_frame(ServeFrame& f);
    backend::Outcome serve_route(ServeFrame& f);
    void serve_order(ServeFrame& f);
    void serve_round_rows(ServeFrame& f, HostHooks& hooks);
    backend::Outcome serve_queue_card(ServeFrame& f);
    backend::Outcome serve_card_stq_batched(ServeFrame& f);
    backend::Outcome serve_card_stq_chain(ServeFrame& f);
    backend::Outcome serve_card_banked(ServeFrame& f);
    backend::Outcome banked_inputs(ServeFrame& f, backend::ExpertBanks& banks, backend::Span& xp, backend::Span& yy);
    backend::Outcome round_hidden_rows(int C, backend::Queue& q, const backend::Span& hh, const backend::Span& hq);
    backend::Outcome serve_combine(ServeFrame& f);
    backend::Outcome serve_host(ServeFrame& f, HostHooks& hooks);
    backend::Span out_span_;
    /// Device routing (HandoffConfig::device_routing): decided at open() (every expert on the card, the ops there), the layer's tables built once, begin() queues the router only and serve() the plan and
    /// the experts behind it. No event, no host wait: finish() has nothing to wait for.
    backend::Outcome serve_device(int layer);
    /// The STQ experts of one layer: the batched chain of the stq ops (serve_device's first form).
    backend::Outcome serve_stq_experts(const backend::ExpertBanks& banks, backend::Span sorted, backend::Span x, backend::Span parts, int pairs,
                                       uint64_t P);
    /// The scratch the stq ops read and write (the gate's and the up's codes and scales, their rows, the down input's codes and scales, the experts' output), sized for the
    /// layer's most pairs, and the geometry the ops take.
    void stq_scratch(backend::StqExpertsArgs& args, int pairs) const;
    /// The plain experts of one layer: the rows rounded on the device, then the grouped gate/up and down (serve_device's third form).
    backend::Outcome serve_plain(const backend::ExpertBanks& banks, backend::Span sorted, backend::Span x, backend::Span parts, int rows, int pairs, uint64_t P);
    bool dev_route_ = false, dev_pending_ = false;
    backend::Span x_dev_;                          // begin()'s rows, read by serve_device
    Shared hfault_;                                // [layers][kMoePlanFaults]: what moe_plan reports, 0 while nothing is wrong
    backend::Buffer plan_dev_, xqd_;               // the device-built plan (moe_plan_ints) and the rounded rows
    std::vector<Shared> dtab_;                     // per layer: the banked ops' table, [expert][bank, byte offset]; static while every expert stays on the card
    std::vector<backend::Buffer> dtyp_;            // per layer (STQ): the PAIR1 type of each expert
    uint64_t ids_off_ = 0, wts_off_ = 0, x_off_ = 0;   // byte offsets in H_in
    std::unique_ptr<backend::Event> t_, e_, done_;
    std::unique_ptr<backend::Event> held_e_, held_done_;   // the last layer's, kept until the next layer's router wait has returned (HandoffConfig::defer_done_wait)
    int layer_ = -1, rows_ = 0;
    std::vector<Lookup> lookups_;
    HandoffReport report_;
};

}  // namespace basalt::offload
