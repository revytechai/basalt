// src/models/qwen4a3b/op_factory.cpp - Qwen4-35B-A3B on a backend, as the program starts it (model/op_start.hpp): the VulkanModel over the device the
// backend chose, with the placement the program asks for.
#include "basalt/model/op_registry.hpp"
#include "basalt/models/qwen4a3b/auto_size.hpp"
#include "basalt/models/qwen4a3b/dflash2_weights.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4a3b {

UserSet user_set_of(const model::OpModelRequest& request) {
    const auto given = [&request](const char* flag) { return std::find(request.given_flags.begin(), request.given_flags.end(), flag) != request.given_flags.end(); };
    return UserSet{given("--max-context"), request.expert_cache > 0};   // --expert-cache auto is -1, and 0 is auto too, as for the CUDA start: neither is a number to keep
}

VulkanOptions start_options(int64_t max_context, int expert_cache, int n_expert, bool kv_int8, int window_rows) {
    VulkanOptions opt;   // every other field is VulkanOptions' default, which is what model_run runs with
    // every expert on the card unless --expert-cache asks for fewer: the experts left to the host run on the CPU pool, a placement whose output is
    // not yet repeatable on NVIDIA's Vulkan, so a smaller cache is said at the start and never chosen for the user
    opt.expert_card_slots = expert_cache > 0 ? std::min(expert_cache, n_expert) : n_expert;
    const int64_t want = max_context > 0 ? max_context : kProgramDefaultCells;
    opt.max_cells = (int) std::max<int64_t>(64, std::min<int64_t>(want, INT32_MAX / 2) / 4 * 4);
    opt.prefill_chunk = kProgramPrefillRows;
    opt.kv_int8 = kv_int8;
    opt.rewind_windows = window_rows > 1 ? 1 : 0;   // a verify window's rejected rows are taken back; without drafts nothing is kept for it
    return opt;
}

int asked_chunk(int64_t rows, backend::DeviceKind kind) {
    if (rows > 0) return (int) std::clamp<int64_t>(rows, kProgramPrefillRows, kMaxPrefillChunk);
    return kind == backend::DeviceKind::Discrete || kind == backend::DeviceKind::Integrated ? kProgramPromptRows : kProgramPrefillRows;
}

std::string asked_chunk_note(int64_t rows) {
    const int taken = asked_chunk(rows, backend::DeviceKind::Unknown);
    if (rows <= 0 || rows == model::kPromptChunkAuto || rows == taken) return "";
    return "--prefill " + std::to_string(rows) + ": a prompt chunk on this backend has " + std::to_string(kProgramPrefillRows) + " to " + std::to_string(kMaxPrefillChunk) + " rows, " + std::to_string(taken) + " are taken";
}

VulkanOptions asked_options(const model::OpModelRequest& request, int n_expert, bool kv_int8, int window_rows, backend::DeviceKind kind) {
    VulkanOptions opt = start_options(request.max_context, request.expert_cache, n_expert, kv_int8, window_rows);
    opt.sequences = std::max(1, request.sessions);
    opt.prefill_chunk = asked_chunk(request.prompt_chunk_rows, kind);
    opt.rope_scaling_factor = request.rope_scaling_factor;
    return opt;
}

namespace {

// the placement with the drafter and without it: the same, or what the drafter costs
std::string placement_diff(const Sizing& with_drafter, const Sizing& without_drafter) {
    if (!with_drafter.ok) return "the drafter does not fit beside the model (" + with_drafter.err + ")";
    std::string d;
    const auto add = [&](const std::string& what) {
        if (!d.empty()) d += ", ";
        d += what;
    };
    if (with_drafter.opt.expert_card_slots != without_drafter.opt.expert_card_slots)
        add("the card would hold " + std::to_string(with_drafter.opt.expert_card_slots) + " of " + std::to_string(without_drafter.opt.expert_card_slots) + " experts a layer");
    if (with_drafter.mem.resident_layers != without_drafter.mem.resident_layers)
        add(std::to_string(with_drafter.mem.resident_layers) + " of " + std::to_string(without_drafter.mem.resident_layers) + " layers would stay resident");
    if (with_drafter.opt.max_cells < without_drafter.opt.max_cells)
        add("the cache would hold " + std::to_string(with_drafter.opt.max_cells) + " of " + std::to_string(without_drafter.opt.max_cells) + " positions");
    if (with_drafter.opt.prefill_chunk < without_drafter.opt.prefill_chunk)
        add("a prompt chunk would be " + std::to_string(with_drafter.opt.prefill_chunk) + " of " + std::to_string(without_drafter.opt.prefill_chunk) + " rows");
    return d;
}

// the pack's drafter, as the start knows it: whether it runs here, and why not when it does not
DrafterHere drafter_here(const PackDrafter& own) {
    DrafterHere d;
    if (own.weights != nullptr) {
        d.runs = true;
        return d;
    }
    d.absent = own.kind.empty() ? "the pack has no drafter"
                                : "the pack's drafter is " + own.kind + ", which does not run on this backend (" + own.refused + ")";
    return d;
}

}  // namespace

SpecChoice choose_spec_rows(backend::DeviceKind kind, bool given, int asked_rows, const DrafterHere& drafter, const Sizing& with_drafter, const Sizing& without_drafter) {
    SpecChoice c;
    if (given) {
        if (asked_rows > kDecodeWindowRows) {
            c.ok = false;
            c.err = "--spec " + std::to_string(asked_rows) + ": a verify window on this backend holds at most " + std::to_string(kDecodeWindowRows) + " rows";
            return c;
        }
        c.rows = std::max(1, asked_rows);   // 0 and 1 are one row a window: no drafts
        return c;
    }
    if (kind != backend::DeviceKind::Discrete && kind != backend::DeviceKind::Integrated) {
        c.line = "drafting is off: the device is not a GPU (" + std::string(backend::device_kind_name(kind)) + ")";
        return c;
    }
    if (!drafter.runs) {
        c.line = "drafting is off: " + drafter.absent;
        return c;
    }
    if (const std::string diff = placement_diff(with_drafter, without_drafter); !diff.empty()) {
        c.line = "drafting is off: " + diff;
        return c;
    }
    c.rows = kProgramSpecRows;
    c.line = "drafting is on: the device is a GPU, the pack's DFlash 2 drafter runs here, and the card holds the drafter beside the model";
    return c;
}

namespace {

// the placement for exactly the requests `asked` holds
Sizing sizing_for(const offload::Pack& pack, const backend::Capabilities& caps, uint64_t host_available, const VulkanOptions& asked, UserSet set, int n_expert, const Reserves& reserves) {
    const SizeProbe probe = [&pack](const VulkanOptions& o, MemoryReport& m, std::string& why) { return plan_memory(pack, o, m, why); };
    const uint64_t vram = reserves.vram_given ? (uint64_t) std::max(reserves.vram_mib, 0) << 20 : sizing_reserve_bytes();
    const uint64_t ram = (uint64_t) std::max<int64_t>(reserves.ram_mib, 0) << 20;
    Sizing s = choose_sizing(probe, sizing_budget(caps, host_available, vram, ram), asked, n_expert, set.expert_cache, set.max_context, *pack.profile);
    // a card that cannot hold the smallest plan beside the model's reserve takes the small-card reserve when the user did not name one (the CUDA engine's rule)
    if (!s.ok && s.smallest_plan && !reserves.vram_given && vram > kSizingSmallCardReserveBytes) {
        Sizing t = choose_sizing(probe, sizing_budget(caps, host_available, kSizingSmallCardReserveBytes, ram), asked, n_expert, set.expert_cache, set.max_context, *pack.profile);
        const std::string lowered = std::to_string(vram >> 20) + " MiB to " + std::to_string(kSizingSmallCardReserveBytes >> 20) + " MiB";
        if (t.ok) {
            t.line += "; the card reserve is lowered from " + lowered + " because the smallest plan does not fit with it (--vram-reserve-mib sets it)";
            return t;
        }
        if (t.smallest_plan) t.err += " (the card reserve was already lowered from " + lowered + ", the least it goes by itself)";
        return t;
    }
    return s;
}

}  // namespace

Sizing start_sizing(const offload::Pack& pack, const backend::Capabilities& caps, uint64_t host_available, const VulkanOptions& asked, UserSet set, int n_expert, const Reserves& reserves) {
    Sizing s = sizing_for(pack, caps, host_available, asked, set, n_expert, reserves);
    if (s.ok || asked.sequences < 2) return s;
    VulkanOptions fewer = asked;
    while (--fewer.sequences > 0) {
        const Sizing t = sizing_for(pack, caps, host_available, fewer, set, n_expert, reserves);
        if (!t.ok) continue;
        s.err = "--max-running " + std::to_string(asked.sequences) + " does not fit the memory: " + s.err + ". --max-running " + std::to_string(fewer.sequences) + " fits, with " +
                std::to_string(t.opt.max_cells) + " positions a request; a smaller --max-context" + (asked.kv_int8 ? "" : " or --kv int8") + " makes room for more";
        break;
    }
    return s;   // (where one request does not fit either, the reason is not their number)
}

Reserves reserves_of(const model::OpModelRequest& request) {
    return {request.vram_reserve_mib, request.vram_reserve_given, (int64_t) (platform::ram_reserve() >> 20)};
}

namespace {
template <class O> const char* fusion_text(const O& o) {
    if constexpr (kOptionsHaveFusion<O>) return o.fusion ? "on" : "off";
    else return "not switchable in this build";
}
template <class O> bool host_decode_one_by_one(const O& o) {
    if constexpr (kOptionsHaveBatchHostRouted<O>) return !o.batch_host_routed;
    else return false;
}
}  // namespace

namespace {

// the drafter the user named: this backend runs the pack's DFlash 2 alone, and it must run here
bool drafter_named_ok(const PackDrafter& own, const std::string& asked, std::string& err) {
    if (asked.empty()) return true;
    if (asked != "dflash2") {
        err = "--drafter " + asked + ": of the drafters this backend runs the pack's DFlash 2 alone (--drafter dflash2, or no --drafter)";
        return false;
    }
    if (!own.weights) {
        err = "--drafter dflash2: " + (own.kind.empty() ? "the pack has no drafter" : "the pack's drafter is " + own.kind + ", which does not run on this backend: " + own.refused) +
              "; without --drafter the start drafts by prompt lookup alone";
        return false;
    }
    return true;
}

// the drafter the user named is not used: the window is one row
std::string drafting_warning(const std::string& asked) {
    return "WARNING: --drafter " + asked + ": nothing drafts without --spec 2 or more";
}

}  // namespace

bool plan_drafting(const PackDrafter& own, const std::string& asked, int window_rows, VulkanOptions& opt, Drafting& out, std::string& err) {
    out = Drafting{};
    if (!drafter_named_ok(own, asked, err)) return false;   // a drafter the user named is checked in every case: a window of one row does not excuse it
    if (window_rows < 2) {
        if (!asked.empty()) out.line = drafting_warning(asked);
        return true;
    }
    draft_with(opt, own.weights);
    const std::string windows = "verify windows of up to " + std::to_string(window_rows) + " rows, drafted by ";
    if (own.weights) {
        out.line = windows + "the pack's DFlash 2 drafter (" + std::to_string(std::min(own.weights->shape.block, window_rows) - 1) + " drafts at most) and by prompt lookup";
        out.drafts = "DFlash 2 and prompt lookup";
    } else if (own.kind.empty()) {
        out.line = windows + "prompt lookup; the pack has no drafter";
        out.drafts = "prompt lookup";
    } else {
        out.line = "WARNING: the pack's drafter is " + own.kind + ", which does not run on this backend (" + own.refused + "): drafting runs without it; " + windows + "prompt lookup alone";
        out.drafts = "prompt lookup alone, without the pack's " + own.kind;
    }
    return true;
}

bool plan_drafting(const offload::Pack& pack, const std::string& asked, int window_rows, VulkanOptions& opt, Drafting& out, std::string& err) {
    out = Drafting{};
    if (window_rows < 2 && asked.empty()) return true;   // nothing drafts and nothing was named: the pack's drafter is not read
    const PackDrafter own = read_pack_drafter(pack);
    if (!drafter_named_ok(own, asked, err)) return false;   // a drafter the user named is checked in every case
    if (window_rows < 2) {
        out.line = drafting_warning(asked);
        return true;
    }
    return plan_drafting(own, asked, window_rows, opt, out, err);
}

std::string requests_line(const VulkanOptions& o, const MemoryReport& mem) {
    return "up to " + std::to_string(o.sequences) + " requests at once (--max-running), " + std::to_string(o.max_cells) + " positions each, " + std::to_string(mem.sequence >> 20) +
           " MiB of the device a request. They take turns: together they are as fast as one request alone, and each of them gets its share" +
           (o.drafter ? ". The pack's drafter works for the first of them; the others draft by prompt lookup" : "");
}

std::string active_line(const VulkanOptions& o, int n_expert, const std::string& drafts) {
    std::string s = "active: prompt in passes of " + std::to_string(o.prefill_chunk) + " rows (" + (o.prefill_chunk >= 2 ? "batched" : "token by token") + "), routing on the " +
                    (o.expert_card_slots >= n_expert && o.device_routing ? "device" : "host") + ", command batching " + (o.batch_commands ? "on" : "off") + ", fused ops " +
                    fusion_text(o) + ", " + std::to_string(o.expert_card_slots) + " of " + std::to_string(n_expert) + " experts a layer on the card, " +
                    std::to_string(o.max_cells) + " positions, KV " + (o.kv_int8 ? "int8" : "fp16") + ", drafts: " + drafts;
    s += std::string(", kernel forms chosen by the device from its features (the next line says which run and why one is off)") + (o.kernels_off.empty() ? "" : "; turned off: " + o.kernels_off);
    if (o.expert_card_slots < n_expert && host_decode_one_by_one(o)) s += " (the decode step submits one command at a time while experts are on the host)";
    return s;
}

std::string active_line(const VulkanModel& model, int n_expert, const std::string& drafts) { return active_line(model.options(), n_expert, drafts); }

/// Whether a start may run `sessions` requests at once on this backend: the most is kProgramRequests. False with the
/// reason in `err` when it asked for more. The words are the program's own: a user with a real pack is refused here,
/// before the pack is read.
bool check_requests(int sessions, std::string& err) {
    if (sessions <= kProgramRequests) return true;
    err = "--max-running " + std::to_string(sessions) + ": this backend runs at most " + std::to_string(kProgramRequests) +
          " requests at once; with --max-running " + std::to_string(kProgramRequests) + " the others wait for a place";
    return false;
}

namespace {

namespace {

/// What the model's factory needs: the request, the pack, the sizes and the drafter.
struct MakeCtx {
    backend::Device& device;
    model::OpModelRequest& req;
    std::string& err;
    int n_expert = 0;
    bool int8 = false;
    bool rows_given = false;
    bool context_given = false;
    int rows = 0;
    offload::Pack pack;
    PackDrafter own;
    VulkanOptions asked, with_drafter, opt;
    Sizing sized_without, sized_with;
    Drafting drafting;
};

}  // namespace

/// The rows of a verify window: the user's, or the start's own where the device and the memory allow it, and the requests the backend runs at once.
bool make_start(MakeCtx& c) {
    if (!parse_kv(c.req.kv, c.int8, c.err)) return false;
    // the rows of a verify window: the user's (--spec; 0 and 1 are given too: one row a window, no drafts), or the start's own where the device and the memory allow it
    if (c.rows_given) {
        const SpecChoice given = choose_spec_rows(c.device.desc().kind, true, c.rows, DrafterHere{}, Sizing{}, Sizing{});
        if (!given.ok) { c.err = given.err; return false; }
        c.rows = given.rows;
    }
    if (!check_requests(c.req.sessions, c.err)) return false;
    return true;
}

/// The placement: the pack, its drafter, the options and the sizes, and the rows the start runs.
bool make_sizing(MakeCtx& c) {
    // with no --expert-cache and no --max-context the placement is chosen from what the card and the RAM have free (auto_size.hpp), for the KV format asked; a setting the user gave stands or is refused
    if (!offload::read_pack(c.req.path, offload::kQwen4A3b, c.pack, c.err)) return false;
    c.context_given = std::find(c.req.given_flags.begin(), c.req.given_flags.end(), "--max-context") != c.req.given_flags.end();
    // the pack's drafter: the start reads it once and decides with it (read_pack_drafter); where the window is one row it is not read at all, unless the user named a drafter
    if (!c.rows_given || c.rows >= 2 || !c.req.drafter.empty()) c.own = read_pack_drafter(c.pack);
    // the drafter the user named: this backend runs the pack's DFlash 2 alone, and it must run here (in every case: a window of one row does not excuse it)
    if (!drafter_named_ok(c.own, c.req.drafter, c.err)) return false;
    c.asked = asked_options(c.req, c.n_expert, c.int8, c.rows, c.device.desc().kind);
    if (const std::string note = asked_chunk_note(c.req.prompt_chunk_rows); !note.empty()) c.req.notes.push_back(note);
    // the placement with the drafter and without it: the start chooses its rows where the two are the same
    c.with_drafter = c.asked;
    if (c.own.weights != nullptr) draft_with(c.with_drafter, c.own.weights);
    if (!c.rows_given) c.with_drafter.rewind_windows = 1;   // the start's c.own c.rows keep the rewind; the user's c.rows set it
    const UserSet set = user_set_of(c.req);
    c.sized_without = start_sizing(c.pack, c.device.desc().caps, platform::available_memory(), c.asked, set, c.n_expert, reserves_of(c.req));
    c.sized_with = c.sized_without;
    if (c.own.weights != nullptr && (!c.rows_given || c.rows >= 2))
        c.sized_with = start_sizing(c.pack, c.device.desc().caps, platform::available_memory(), c.with_drafter, set, c.n_expert, reserves_of(c.req));
    // a drafter the user named has to run: where its plan does not fit, the start is refused with the reason (one the start chose for itself is only turned off)
    if (!c.req.drafter.empty() && c.own.weights != nullptr && !c.sized_with.ok) {
        c.err = c.sized_with.err;
        return false;
    }
    // the rows: the user's, or the start's own
    if (!c.rows_given) {
        const SpecChoice chosen = choose_spec_rows(c.device.desc().kind, false, 0, drafter_here(c.own), c.sized_with, c.sized_without);
        if (!chosen.ok) { c.err = chosen.err; return false; }
        c.rows = chosen.rows;
        if (!chosen.line.empty()) c.req.notes.push_back(chosen.line);
    }
    c.req.window_rows = c.rows;   // the c.rows the start runs: the serve loop and the prompt lookup follow them
    return true;
}

/// The drafting: the pack's drafter, where the rows ask for it.
bool make_drafting(MakeCtx& c) {
    // the drafting: the pack's drafter, where the rows ask for it
    if (!plan_drafting(c.own, c.req.drafter, c.rows, c.asked, c.drafting, c.err)) return false;
    if (!c.drafting.line.empty()) c.req.notes.push_back(c.drafting.line);
    const Sizing& sized = c.rows >= 2 ? c.sized_with : c.sized_without;
    if (!sized.ok) { c.err = sized.err; return false; }
    c.opt = sized.opt;
    c.req.notes.push_back(sized.line);
    if (c.opt.sequences > 1) c.req.notes.push_back(requests_line(c.opt, sized.mem));
    return true;
}

std::unique_ptr<backend::OpModel> make(backend::Device& device, model::OpModelRequest& req, std::string& err) {
    MakeCtx c{device, req, err, 0, false, false, false, 0, {}, {}, {}, {}, {}, {}, {}, {}};
    c.n_expert = (int) offload::kQwen4A3b.n_expert;
    c.rows_given = req.window_rows_given || req.window_rows != 0;
    c.rows = req.window_rows;
    if (!make_start(c)) return nullptr;
    if (!make_sizing(c)) return nullptr;
    if (!make_drafting(c)) return nullptr;
    auto model = std::make_unique<VulkanModel>();
    if (!model->open(c.device, offload::kQwen4A3b, c.req.path, c.opt, c.err)) return nullptr;
    if (c.opt.expert_card_slots >= c.n_expert) {
        c.req.notes.push_back("all " + std::to_string(c.n_expert) + " experts of every layer are on the card");
    } else {
        c.req.notes.push_back("WARNING: " + std::to_string(c.opt.expert_card_slots) + " of " + std::to_string(c.n_expert) +
                            " experts a layer are on the card, the rest run on the host: this placement is not yet repeatable on NVIDIA's Vulkan");
    }
    if (c.context_given && c.req.max_context > c.opt.max_cells) c.req.notes.push_back("the context holds " + std::to_string(c.opt.max_cells) + " positions, a multiple of 4 as the cache is paged");
    // the line says what the model runs: the device's own choice of the kernel forms is in the options the model opened with
    c.req.notes.push_back(active_line(*model, c.n_expert, c.drafting.drafts));
    c.req.notes.push_back(model->startup());
    return model;
}

}  // namespace

void register_vulkan_op_model() { model::register_op_model("qwen4exp", "vulkan", make); }

}  // namespace basalt::models::qwen4a3b
