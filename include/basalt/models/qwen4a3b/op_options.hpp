// include/basalt/models/qwen4a3b/op_options.hpp - the VulkanOptions the program starts Qwen4-35B-A3B with, and the line that says what is active.
//
// The program's speed is model_run's: the same device routing, command batching and fused ops (VulkanOptions' defaults, which model_run runs with), the prompt in batched layer
// passes, every layer resident and every expert on the card. start_options() is the one place those are set, and op_session_test holds each field.
#pragma once

#include "basalt/models/qwen4a3b/auto_size.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"

#include <string>

namespace basalt::model { struct OpModelRequest; }

namespace basalt::models::qwen4a3b {

/// Options a build of VulkanModel may not have yet (the fused forms, batching the host-routed decode step): the start line and the tests say them where they are and leave
/// them out where they are not. Dependent on the options type, so a missing member is false, not an error.
template <class O> inline constexpr bool kOptionsHaveFusion = requires(O o) { o.fusion; };
template <class O> inline constexpr bool kOptionsHaveBatchHostRouted = requires(O o) { o.batch_host_routed; };

/// The least rows of a layer pass over a prompt that a start has. A verify window (kDecodeWindowRows) never has more rows than this, so every start's pass holds one.
inline constexpr int kProgramPrefillRows = 16;
static_assert(kProgramPrefillRows >= kDecodeWindowRows, "a pass holds a verify window");
/// The most rows of a pass at a start without --prefill, on a GPU: there the kernels for many rows are several times as fast, with the same results (a GB10, 2026-12-27). The session comes to it step by
/// step, as fast as the device is (OpSession::kPassMs), and the sizing lowers it to what fits. A driver that computes on the CPU gains nothing from it and starts with kProgramPrefillRows.
inline constexpr int kProgramPromptRows = 512;
/// The rows of a verify window a start chooses for itself, where the user gave no --spec: the device is a GPU, the pack has a DFlash 2 drafter that runs here, and the card holds the drafter
/// beside the model. Measured on a GB10 on 2026-12-27 with the program itself, four texts of 200 tokens: --spec 4 gives the same tokens and 30.3, 48.2, 38.6 and 31.1 tokens a second against
/// 30.6, 30.6, 30.2 and 30.0 without. The CUDA engine's own default is 8 rows (src/models/qwen4exp/cli/options.cpp).
inline constexpr int kProgramSpecRows = 4;
/// The KV cells of a start that asks for no --max-context: the engine's default (flag_defaults.hpp). A start that asks for more gets what it asked, a multiple of 4: the cache is
/// allocated whole at the start (about 20 KiB a position on the 10 attention layers in fp16), and VulkanModel refuses by name what the device cannot hold.
inline constexpr int64_t kProgramDefaultCells = 8192;

/// The most requests a start runs at once (--max-running; 1 without it, as on CUDA: flag_defaults.hpp max_running and flag_rules.hpp resolve_batch_slots). They take turns, so more of them
/// give each user less and no user more. CUDA runs up to 64 (kernels::kMaxBatchSlots), in one pass over the weights.
inline constexpr int kProgramRequests = 8;

/// Whether a start may run `sessions` requests at once on this backend: the most is kProgramRequests. False with the
/// reason in `err` (the program's own words) when it asked for more. The start of the model asks this before it opens
/// anything, so a user with a real pack is refused where the setting is, not where the pack is read.
bool check_requests(int sessions, std::string& err);

/// The KV formats the program runs Qwen4 with on a backend, the engine's names: fp16 (the default) and int8 (codes with an f16 scale per 64 values, half the cache).
/// The engine's nvfp4, k8v4 and k8v5 are not here: false with the reason naming what is.
inline bool parse_kv(const std::string& kv, bool& int8, std::string& err) {
    int8 = kv == "int8";
    if (kv.empty() || kv == "fp16" || kv == "int8") return true;
    err = "--kv " + kv + ": this backend runs fp16 (the default) and int8";
    return false;
}

/// The options of a program start: `max_context` is --max-context (0: the default), `expert_cache` is --expert-cache (0 or less: every expert on the card), `window_rows` is --spec
/// (above 1 the rows of the last verify window can be taken back, which keeps about 103 MB on the device).
VulkanOptions start_options(int64_t max_context, int expert_cache, int n_expert, bool kv_int8 = false, int window_rows = 1);

/// The rows a prompt chunk is asked to have: --prefill as given, between kProgramPrefillRows and kMaxPrefillChunk; 0 or less (not given): kProgramPromptRows on a GPU, else kProgramPrefillRows. The
/// sizing lowers it to what fits.
int asked_chunk(int64_t rows, backend::DeviceKind kind);
/// What the start says where --prefill names a number a chunk cannot have on this backend; empty: nothing to say.
std::string asked_chunk_note(int64_t rows);

/// The options a start request asks for, before the sizing: start_options over the request's own numbers, the requests that run at once, the rows of a prompt chunk and the factor of
/// --rope-scale (0: the pack's own stands).
VulkanOptions asked_options(const model::OpModelRequest& request, int n_expert, bool kv_int8, int window_rows, backend::DeviceKind kind);

/// What the user set of a start's placement: kept as given, or refused with what would fit. The rest the start may lower.
struct UserSet { bool max_context = false, expert_cache = false; };
/// What the user set of a start's placement: --max-context, by its flag, and --expert-cache, by a number above 0 (auto and 0 leave the count to the sizing).
UserSet user_set_of(const model::OpModelRequest& request);
/// What the user set of the memory the sizing leaves free: --vram-reserve-mib (given: that many MiB; not given: the model's own, lowered to 300 MiB on a card that cannot hold the smallest plan
/// otherwise, as the CUDA engine's expert cache does) and --ram-reserve-mib (RAM left to the system; the program's default is 2048).
struct Reserves { int vram_mib = 0; bool vram_given = false; int64_t ram_mib = 2048; };
/// The reserves of a start request: --vram-reserve-mib as the request carries it, and the RAM reserve the program set from --ram-reserve-mib (platform::ram_reserve()).
Reserves reserves_of(const model::OpModelRequest& request);
/// The placement of a program start: `asked` (start_options'), then lowered to what `caps` (the device) and `host_available` (RAM) can hold where the user set nothing (auto_size.hpp;
/// the program reads what was set from the flags the command line gave). With room for everything (the GB10) the result is `asked`. The number of requests (VulkanOptions::sequences) is never
/// lowered: where it does not fit the refusal says how many would.
Sizing start_sizing(const offload::Pack& pack, const backend::Capabilities& caps, uint64_t host_available, const VulkanOptions& asked, UserSet set, int n_expert, const Reserves& reserves = {});

/// Who drafts a program start's verify windows, for its report.
struct Drafting {
    std::string line;             ///< the start's note, a warning where the pack's drafter does not run here; empty: nothing to say
    std::string drafts = "off";   ///< the same in short, for the active line
};
/// The drafter of a start with `window_rows` (--spec) and `asked` (--drafter as given, or empty) into `opt`: the pack's, where it has one that runs here. Without `asked` one that does not run
/// costs its drafts, never the start; asked for by name it is refused with the reason in `err`.
bool plan_drafting(const offload::Pack& pack, const std::string& asked, int window_rows, VulkanOptions& opt, Drafting& out, std::string& err);
/// The same, over a pack's drafter that was read already (read_pack_drafter): the start reads it once and decides with it.
bool plan_drafting(const PackDrafter& own, const std::string& asked, int window_rows, VulkanOptions& opt, Drafting& out, std::string& err);

/// The pack's drafter, as a start knows it: whether the pack's DFlash 2 drafter runs on this backend, and the words for when it does not.
struct DrafterHere {
    bool runs = false;      ///< the pack has a DFlash 2 drafter that runs here
    std::string absent;     ///< why not: the pack has no drafter, or its drafter is another kind that does not run here
};

/// The rows of a verify window a start runs, and why.
struct SpecChoice {
    bool ok = true;         ///< false: the rows are refused; `err` says why
    std::string err;        ///< not ok: the refusal
    int rows = 1;           ///< the rows of the window: 1 is one row a window, no drafts
    std::string line;       ///< the start's note: what it chose and why (empty: nothing to say)
};

/// The rows of a verify window: the user's (--spec; 0 and 1 are given too: one row a window, no drafts, and more than the backend runs is refused by name), or the start's own where the device and the
/// memory allow it. `given` false: the start chooses kProgramSpecRows rows when the device is a discrete or an integrated GPU, the pack has a DFlash 2 drafter that runs here (`drafter`), and the
/// placement with the drafter is the one without it (`with_drafter` against `without_drafter`: the same experts on the card, the same resident layers, no fewer positions and no shorter prompt
/// chunk). Else the rows are one, and `line` says which condition failed.
SpecChoice choose_spec_rows(backend::DeviceKind kind, bool given, int asked_rows, const DrafterHere& drafter, const Sizing& with_drafter, const Sizing& without_drafter);

/// What a start with several requests at once (VulkanOptions::sequences) gives each of them, for the user.
std::string requests_line(const VulkanOptions& opt, const MemoryReport& mem);

/// What is active, for the start line: the prompt's pass, the routing, the command batching, the fusion, where the experts are and who drafts (Drafting::drafts). `opt` are the options the model
/// runs with: what it was opened with, and what the device decided since (the kernel forms it takes, the batching it does).
std::string active_line(const VulkanOptions& opt, int n_expert, const std::string& drafts = "off");
/// The same, over the model itself: the start line is built from the model, so it cannot say what was asked and not what runs.
std::string active_line(const VulkanModel& model, int n_expert, const std::string& drafts = "off");

}  // namespace basalt::models::qwen4a3b
