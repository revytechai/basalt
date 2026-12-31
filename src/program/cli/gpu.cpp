#include "gpu.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/gpu_listing.hpp"
#include "basalt/program/options.hpp"
#include "../generate/session_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string>

namespace basalt::program::cli {

namespace {

namespace bp = basalt::program;

// the choice over the listed cards, with the model's modes and the peer reserves checked: no CUDA call
void make_choice(CommonOptions& o, const model::ModelAdapter* adapter, GpuStart& st) {
    st.choice = bp::choose_gpus(st.spec, st.mode, o.gpu_share, st.visible, st.known);
    if (st.choice.error.empty() && adapter != nullptr)
        st.choice.error = bp::check_gpu_modes(st.choice, o.model_name, adapter->gpu_modes(), st.visible);
    if (st.choice.error.empty() && !o.peer_reserves_mib.empty()) {
        const size_t peers = st.choice.cards.size() > 1 ? st.choice.cards.size() - 1 : 0;
        if (st.choice.mode != bp::GpuMode::Peer || peers == 0) {
            st.choice.error = "peer-reserve-mib: a per-peer list needs gpu-mode peer with two or more cards";
        } else if (o.peer_reserves_mib.size() != peers) {
            st.choice.error = "peer-reserve-mib: expected one value for every peer or one per peer (" +
                              std::to_string(peers) + (peers == 1 ? " peer" : " peers") + "), got " +
                              std::to_string(o.peer_reserves_mib.size());
        }
    }
}

// a refused choice ends the start; otherwise its notes and warning are logged and the CUDA view is narrowed to the cards
std::optional<int> announce_and_apply(const CommonOptions&, GpuStart& st) {
    if (!st.choice.error.empty()) { basalt::log::error("basalt", "%s", st.choice.error.c_str()); return 2; }
    for (const std::string& s : st.choice.notes) basalt::log::info("basalt", "%s", s.c_str());
    if (!st.choice.warning.empty()) basalt::log::warn("basalt", "%s", st.choice.warning.c_str());
    bp::apply_gpus(st.visible, st.choice.cards);
    st.applied = true;
    return std::nullopt;
}

// --backend names a backend other than CUDA
bool names_other_backend(const CommonOptions& o) { return !o.backend.empty() && o.backend != basalt::backend::kBackendAuto && o.backend != basalt::backend::kBackendCuda; }

}  // namespace

std::optional<int> select_gpu_cards(CommonOptions& o, const model::ModelAdapter* adapter, GpuStart& st) {
    std::string gerr;
    if (!bp::parse_gpu_spec(o.gpu, st.spec, gerr) || !bp::parse_gpu_mode(o.gpu_mode, st.mode, gerr)) {
        if (o.gpu_plan) {
            bp::GpuChoice bad;
            bad.error = gerr;
            std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
        } else {
            basalt::log::error("basalt", "%s", gerr.c_str());
        }
        return 2;
    }
    st.visible = bp::visible_gpus(st.known);
    // an empty or missing listing (a host without NVML, hidden cards) says why, and with no gpu setting the choice waits
    // for the backend instead of failing before it is chosen; the dry run keeps its own answer
    const bp::ListingVerdict verdict = bp::judge_card_listing(st.known, st.visible.size(), st.spec.kind == bp::GpuSpec::Kind::Unset,
                                                              std::getenv("CUDA_VISIBLE_DEVICES") != nullptr, names_other_backend(o));
    st.hidden = verdict.hidden;
    if (!o.gpu_plan) {
        if (!verdict.note.empty()) basalt::log::info("basalt", "%s", verdict.note.c_str());
        if (verdict.defer_choice) { st.deferred = true; return std::nullopt; }
    }
    make_choice(o, adapter, st);
    if (o.gpu_plan) {   // the dry run reads each chosen card and prints in select_gpu_cuda; the view is narrowed here, before the probe of the backends opens what it sees
        if (st.choice.error.empty()) {
            bp::apply_gpus(st.visible, st.choice.cards);
            st.applied = true;
        }
        return std::nullopt;
    }
    return announce_and_apply(o, st);
}

namespace {

// the card's compute capability, for a tensor split; 0.0 where the driver does not say
void read_capability(basalt::model::GpuCards::Card& c) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c.device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, c.device) != cudaSuccess) {
        (void) cudaGetLastError();
        major = minor = 0;
    }
    c.info.cc_major = major;
    c.info.cc_minor = minor;
}

// the cards the load receives: with several (and for the dry run), each one's free memory before anything is loaded; the shares as given
bool take_cards(CommonOptions& o, const model::ModelAdapter* adapter, GpuStart& st, std::vector<GpuCard>& chosen_cards, bool read_free) {
    const std::vector<bp::GpuCard>& visible = st.visible;
    bp::GpuChoice& choice = st.choice;
    if (!st.applied) bp::apply_gpus(visible, choice.cards);
    int seen = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&seen);
    if (count_status != cudaSuccess || seen < (int) choice.cards.size()) {
        (void) cudaGetLastError();
        choice.error = "gpu " + (o.gpu.empty() ? std::string("0") : o.gpu) + ": CUDA sees " + std::to_string(seen) + " of the " +
                       std::to_string(choice.cards.size()) + " GPUs chosen";
        if (count_status != cudaSuccess)
            choice.error += std::string(" (cudaGetDeviceCount: ") + cudaGetErrorName(count_status) + ", " +
                            cudaGetErrorString(count_status) + ")";
        return false;
    }
    basalt::model::GpuCards& gc = o.gpus;
    gc = {};
    gc.mode = choice.mode;
    gc.given = choice.shares;
    gc.diag_cut = o.diag_gpu_cut;
    gc.diag_same = o.diag_gpu_same;
    gc.main_first = adapter != nullptr && adapter->gpu_modes().split_main_first;
    for (size_t d = 0; d < choice.cards.size(); ++d) {
        const int i = choice.cards[d];
        basalt::model::GpuCards::Card c;
        c.device = (int) d;
        c.info = (size_t) i < visible.size() ? visible[(size_t) i] : bp::GpuCard{};
        c.index = i;
        if (choice.mode == bp::GpuMode::Tensor && !o.gpu_plan) read_capability(c);
        c.label = bp::gpu_label(visible, i);
        if (read_free) {   // with what the start replaces counted free (--plan-reclaim-mib), up to the card's memory
            const uint64_t free = basalt::core::card_free_bytes((int) d), add = bp::reclaim_of(o.plan_reclaim, i);
            c.free = c.info.vram > free ? std::min(free + add, c.info.vram) : free + (c.info.vram ? 0 : add);
        }
        gc.cards.push_back(c);
        chosen_cards.push_back(c.info);
    }
    return true;
}

// the dry run of the start on the chosen cards: a context on each and its free memory, nothing allocated past them
int print_plan(CommonOptions& o, const model::ModelAdapter* adapter, GpuStart& st, std::vector<GpuCard>& chosen_cards) {
    const std::vector<bp::GpuCard>& visible = st.visible;
    const bp::GpuChoice& choice = st.choice;
    std::string memory;
    if (choice.error.empty() && adapter != nullptr && take_cards(o, adapter, st, chosen_cards, true))
        memory = generate::memory_plan_json(o, *adapter);
    std::string lossy;
    for (const auto& f : o.lossy) lossy += (lossy.empty() ? "" : ",") + f.flag;
    std::printf("%s\n", bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context,
                                         o.model_name, lossy, o.community_kv,
                                         adapter != nullptr ? model::kv_formats_json(adapter->kv_formats()) : std::string(),
                                         memory).c_str());
    return choice.error.empty() ? 0 : 2;
}

// An integrated GPU takes its memory from the system's: what the driver reports for it, beside the RAM the host has
// and the reserve the planner keeps clear of that report.
void note_integrated(const CommonOptions& o, const basalt::model::GpuCards& gc) {
    for (size_t d = 0; d < gc.cards.size(); ++d) {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int) d) != cudaSuccess || integrated == 0) {
            (void) cudaGetLastError();
            continue;
        }
        int prev = 0;
        (void) cudaGetDevice(&prev);
        size_t free_b = 0, total_b = 0;
        const bool read = cudaSetDevice((int) d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const std::string why = read ? "" : cudaGetErrorString(cudaGetLastError());
        (void) cudaSetDevice(prev);
        if (!read) {
            basalt::log::warn("basalt", "gpu %zu is an integrated GPU and its memory is not readable: %s", d,
                              why.c_str());
            continue;
        }
        basalt::log::info("basalt", "gpu %zu is integrated: cudaMemGetInfo %llu MiB free of %llu MiB; host RAM %llu MiB available "
                                    "of %llu MiB; --vram-reserve-mib %s",
                          d, (unsigned long long) (free_b >> 20), (unsigned long long) (total_b >> 20),
                          (unsigned long long) (basalt::platform::available_memory() >> 20),
                          (unsigned long long) (basalt::platform::total_physical_memory() >> 20),
                          o.vram_reserve_given ? std::to_string(o.vram_reserve_mib).c_str() : "unset (the model's default)");
    }
}

// Pre-allocate the 64-byte mapped wait-abort word on each chosen card before model loading claims VRAM/pinned RAM.
// An opted-in model sets its stack limit before the load measures VRAM.
void prepare_cards(const basalt::model::GpuCards& gc, const model::ModelAdapter* adapter) {
    const size_t stack_bytes = adapter != nullptr ? adapter->kernel_stack_limit_bytes() : 0;
    bool stack_set = stack_bytes != 0;
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (!have_prev) (void) cudaGetLastError();
    for (const auto& c : gc.cards) {
        if (cudaSetDevice(c.device) != cudaSuccess) {
            (void) cudaGetLastError();
            stack_set = false;
            continue;
        }
        (void) basalt::kernels::wait_abort_try_init();
        if (!stack_bytes) continue;
        if (const cudaError_t e = cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes); e != cudaSuccess) {
            stack_set = false;
            basalt::log::warn("basalt", "gpu %d: stack limit %zu bytes refused: %s", c.device, stack_bytes,
                              cudaGetErrorString(e));
            (void) cudaGetLastError();
        }
    }
    if (have_prev) (void) cudaSetDevice(prev);
    if (stack_set) basalt::log::info("basalt", "gpu stack limit: %zu bytes a thread", stack_bytes);
}

}  // namespace

std::optional<int> select_gpu_cuda(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter, GpuStart& st) {
    if (st.deferred) {   // the backend is CUDA after all: the choice that waited runs now, as it always did
        make_choice(o, adapter, st);
        if (const auto code = announce_and_apply(o, st)) return code;
    }
    if (o.gpu_plan) return print_plan(o, adapter, st, chosen_cards);
    // (one card: no context made here)
    if (!take_cards(o, adapter, st, chosen_cards, st.choice.cards.size() > 1)) { basalt::log::error("basalt", "%s", st.choice.error.c_str()); return 2; }
    basalt::model::GpuCards& gc = o.gpus;
    int drv = 0, rt = 0;
    (void) cudaDriverGetVersion(&drv);
    (void) cudaRuntimeGetVersion(&rt);
    basalt::log::info("basalt", "system: %s, CUDA driver %d.%d / runtime %d.%d",
                      basalt::platform::host_os_name().c_str(),
                      drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
    basalt::log::info("basalt", "%s", basalt::model::gpu_start_line(gc).c_str());
    note_integrated(o, gc);
    // a split hands a window's activations from one card to the next and a peer reads its experts device to device: both
    // want peer access, which every pair whose link returns the right data opts into once per process
    if (gc.cards.size() > 1) {
        int tried = 0;
        const int pairs = basalt::core::enable_peer_access((int) gc.cards.size(), tried);
        if (tried > 0) basalt::log::info("basalt", "peer access: %d of %d ordered pairs enabled", pairs, tried);
    }
    prepare_cards(gc, adapter);
    return std::nullopt;
}

std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter) {
    GpuStart st;
    if (const auto code = select_gpu_cards(o, adapter, st)) return code;
    return select_gpu_cuda(o, chosen_cards, adapter, st);
}

}  // namespace basalt::program::cli
