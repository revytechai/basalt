// include/basalt/models/qwen4a3b/auto_size.hpp - the placement the program chooses when the user sets none: how many experts of each layer sit on the card, how many
// layers are resident (the rest through the ring) and how many positions the cache holds, from what the device and the host can give.
//
// It is the Vulkan counterpart of the expert-cache auto-size of the CUDA engine (src/models/qwen4exp/load/cache_size.cpp). The same where the rule makes sense: what is free on
// the card (the driver's own figure) less the model's reserve (kQwen4A3bReserve, 544 MiB), the context taken first, the dense layers next, the experts the rest, and never more
// experts than the pack has; a card with no room for the smallest plan is refused with the numbers and what makes room. The differences:
//   * CUDA sizes one thing, the expert cache; here there are four (positions, resident layers, ring slots, experts), because a Vulkan card may also stream the dense layers;
//   * CUDA reads cudaMemGetInfo; here VK_EXT_memory_budget where the device has it, else the heap size less this process's own allocations less a margin of a tenth of the heap;
//   * CUDA counts the late allocations (graphs, drafter, prompt chunks) from the model; here plan_memory counts scratch and the reserve covers the rest;
//   * CUDA's host side is the arena; here every expert is in RAM whatever sits on the card, so RAM must hold them all and is refused by name when it cannot;
//   * on a device that shares the host's memory (unified) the card's plan and the experts' RAM are drawn from one pool, which CUDA's integrated path also does;
//   * no draft head, no tensor parallel: the model has neither on this backend. Several requests at once (VulkanOptions::sequences) are in the plan: each has its whole cache.
// A setting the user gives (--expert-cache, --max-context) is never changed: if it does not fit it is refused, with what would.
//
// Pure: it asks a probe (plan_memory over the pack) what a set of options costs, so a test can stand in for the pack and for the device.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::models::qwen4a3b {

/// What a set of options asks of the device and the host (plan_memory over the pack in the program; a test may give its own).
using SizeProbe = std::function<bool(const VulkanOptions&, MemoryReport&, std::string&)>;

/// What the device and the host can give the model.
struct SizingBudget {
    bool known = false;          ///< false: the device reports neither a free figure nor a heap size, so nothing is sized and the asked options stand
    uint64_t device_bytes = 0;   ///< what the model may take of the device, after the reserve (and the margin where there is no memory budget)
    uint64_t host_bytes = 0;     ///< RAM available now; 0: unknown, and no RAM check is made
    uint64_t host_margin = 0;    ///< RAM left to the system (--ram-reserve-mib)
    uint64_t reserve_bytes = 0;  ///< what the card keeps free (--vram-reserve-mib, or the model's own)
    uint64_t binding_bytes = 0;  ///< the most one buffer may take (one binding, one allocation); 0: the device names no limit
    bool unified = false;        ///< the device shares the host's memory: the card's plan and the experts' RAM are drawn from one pool
    std::string basis;           ///< where the figures come from, in words
};

/// The reserve the card keeps free while the model runs, in MiB: the CUDA engine's for this model (vram_reserve.hpp, kQwen4A3bReserve).
uint64_t sizing_reserve_bytes();
/// The RAM left to the system.
inline constexpr uint64_t kSizingHostMargin = 2ull << 30;
/// Without VK_EXT_memory_budget the free figure is the heap size less what this process allocated, and a tenth of the heap is kept as the margin for what other programs hold.
inline constexpr uint64_t kSizingNoBudgetMarginPercent = 10;
/// The server's caches in host RAM (src/program/serve/session_runtime.cpp): twelve checkpoint blocks (nine and one for a save, the staging block, one for the conversation) and the
/// conversation's cells a position (about 21 KiB in fp16, 12 KiB in int8). About 1 GB at 8192 positions; they give way when RAM is short, so they are counted as RAM, not as the card.
inline constexpr uint64_t kSizingCacheBlocks = 12, kSizingKvBytesFp16 = 21 * 1024, kSizingKvBytesInt8 = 12 * 1024;
/// The rows a prompt chunk is sized from: this many, doubled while there is room, to what was asked. It comes last, out of what the context, the layers and the experts leave.
inline constexpr int kSizingMinChunk = 16;

/// The reserve a card too small for the smallest plan lowers to, as the CUDA engine does (kQwen4expSmallCardReserveMib): only when --vram-reserve-mib was not given.
inline constexpr uint64_t kSizingSmallCardReserveBytes = 300ull << 20;

/// `ram_reserve_bytes`: the RAM left to the system (--ram-reserve-mib; its default is the program's, 2048 MiB).
SizingBudget sizing_budget(const backend::Capabilities& caps, uint64_t host_available, uint64_t reserve_bytes, uint64_t ram_reserve_bytes = kSizingHostMargin);

struct Sizing {
    bool ok = false;
    std::string err;       ///< not ok: the refusal, with the numbers
    VulkanOptions opt;     ///< ok: the options to open the model with
    MemoryReport mem;      ///< ok: what they cost
    std::string line;      ///< the one startup line that says the choice
    bool smallest_plan = false;   ///< not ok: the card cannot hold even the smallest plan (a smaller reserve may let it)
    bool narrowed = false; ///< ok: the plan is below what was asked for (fewer experts on the card, layers through the ring, or a shorter context)
};

/// `n_expert` is the pack's experts a layer (what "every expert on the card" means). `asked` holds what an unsized start would run with (every expert on the card, the default context); `experts_given` and `context_given` say which of its fields the user set,
/// and those are kept as they are or refused. The others are lowered, in the order: positions (to the fewest the profile runs with), resident layers, experts, until the plan fits `budget`. `profile` is the model's own: the fewest positions
/// its indexer can select with are read from it (offload_profile.hpp: min_context_cells).
Sizing choose_sizing(const SizeProbe& probe, const SizingBudget& budget, const VulkanOptions& asked, int n_expert, bool experts_given, bool context_given, const offload::PackProfile& profile);

}  // namespace basalt::models::qwen4a3b
