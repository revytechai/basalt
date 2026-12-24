// src/moe/block_cache_test.cpp - the shared MoE expert cache on a synthetic non-ergo layout: a qwen-style model
// (48 layers of 128 routed experts, its own block size) and a deepseek-style layout whose shared expert is pinned.
// It covers the block-level LFU with aging, the three precision tiers and the block-level counts.
#include "moe/block_cache.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace moe = basalt::moe;
using moe::Tier;

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// A qwen-style model: 48 layers of 128 routed experts, a 1 MiB block (a fixed block size of its own, not any
// model's), so 8 blocks per expert blob.
constexpr uint64_t kQwenBlockBytes = 1ull << 20;
constexpr uint64_t kQwenBlobBytes = 8ull << 20;
const moe::ExpertLayout kQwen{48, 128, 8, kQwenBlockBytes};

// A deepseek-style model: 61 layers, 256 routed experts and one shared expert (the last index), which every token
// runs, so the cache keeps it resident.
constexpr int kSharedExpert = 256;
const moe::ExpertLayout kSharedLayout{61, 257, 4, kQwenBlockBytes};

/// The layout's geometry: the blocks an expert blob is cut into, and the keys it hands out.
void test_layout() {
    expect(kQwen.blocks_for(kQwenBlobBytes) == 8, "a qwen-style expert blob is 8 blocks");
    expect(kQwen.blocks_for(kQwenBlobBytes + 1) == 9, "a short last block still costs a whole block");
    expect(moe::blocks_per_expert(kQwenBlobBytes, kQwenBlockBytes) == 8, "blocks_per_expert takes the block size");
    expect(moe::blocks_per_expert(kQwenBlobBytes, 0) == 0, "no block size gives no blocks");
    expect(kQwen.key(47, 127, 7) != moe::kNoBlockKey, "the last layer, expert and block are inside the layout");
    expect(kQwen.key(48, 127, 7) == moe::kNoBlockKey, "a layer past the layout has no key");
    expect(kQwen.key(47, 128, 7) == moe::kNoBlockKey, "an expert past the layout has no key");
    expect(kQwen.key(47, 127, 8) == moe::kNoBlockKey, "a block past the layout has no key");
    expect(kQwen.key(-1, 0, 0) == moe::kNoBlockKey, "a negative field has no key");
    expect(kQwen.key(47, 127, 7) != kQwen.key(47, 127, 6), "the layout's keys are distinct");
    expect(kSharedLayout.key(60, kSharedExpert, 0) != moe::kNoBlockKey, "the shared expert is inside the layout");
}

/// A hit outside the model's own layout is refused: the cache tracks the blocks the model says it has.
void test_layout_bounds() {
    moe::BlockLfu lfu({2, 2, 0, kQwen});
    expect(lfu.hit_expert(47, 127, 4, 1.0), "a hit inside the layout counts");
    expect(!lfu.hit_expert(48, 127, 4, 1.0), "a layer past the layout is refused");
    expect(!lfu.hit_expert(47, 128, 4, 1.0), "an expert past the layout is refused");
    expect(!lfu.hit_expert(47, 127, 9, 1.0), "more blocks than the layout's experts hold is refused");
    expect(lfu.tracked() == 4, "only the hit inside the layout counted");
    lfu.hit(moe::block_key(48, 0, 0), 1.0);
    lfu.hit(moe::block_key(0, 0, 8), 1.0);
    expect(!lfu.pin(moe::block_key(0, 200, 0)), "a pin outside the layout is refused, and the caller is told");
    expect(lfu.tracked() == 4, "a raw hit or pin outside the layout is not tracked either");
    expect(lfu.import_state({{moe::block_key(48, 0, 0), 9.0, 0, Tier::Full}, {kQwen.key(0, 0, 0), 1.0, 0, Tier::Low}}, 1) == 1,
           "import reports the one record outside the layout");
    expect(lfu.tracked() == 1, "a snapshot record outside the layout is dropped on import");
    moe::BlockLfu half({1, 1, 0, {48, 128, 0, kQwenBlockBytes}});
    half.hit(moe::block_key(999, 0, 0), 1.0);
    expect(!half.pin(kQwen.key(0, 0, 0)) && !half.hit_expert(0, 0, 1, 1.0) && half.tracked() == 0,
           "a half-stated layout bounds nothing, so it tracks nothing");
    expect(lfu.tier(kQwen.key(0, 0, 0)) == Tier::Low, "the snapshot record inside the layout is kept");
}

/// The block-level LFU: the blocks of one expert count separately, so the hot rows of a cold expert outrank the
/// cool rows of a hot one, and the tiers follow the counts (Full, Low, Disk).
void test_block_counts_and_tiers() {
    moe::BlockLfu lfu({2, 2, 0, kQwen});
    const double c_mass[4] = {0.5, 0.3, 0.1, 0.1};
    const double d_mass[4] = {0.25, 0.25, 0.25, 0.25};
    for (int i = 0; i < 3; ++i) {
        lfu.hit_expert(3, 7, 4, 1.0, c_mass);
        lfu.step();
        lfu.hit_expert(3, 8, 4, 1.0, d_mass);
        lfu.step();
    }
    lfu.rebalance();
    expect(lfu.tier(kQwen.key(3, 7, 0)) == Tier::Full && lfu.tier(kQwen.key(3, 7, 1)) == Tier::Full,
           "the two hot blocks of the cold expert are resident");
    expect(lfu.tier(kQwen.key(3, 8, 0)) == Tier::Low && lfu.tier(kQwen.key(3, 7, 2)) == Tier::Disk &&
               lfu.tier(kQwen.key(3, 7, 3)) == Tier::Disk,
           "the cool blocks take the low slots, the coldest stay on disk");
    expect(lfu.count(kQwen.key(3, 7, 0)) > lfu.count(kQwen.key(3, 8, 0)), "the counts are per block, not per expert");
    const std::vector<size_t> n = lfu.tier_counts();
    expect(n[(size_t) Tier::Full] == 2 && n[(size_t) Tier::Low] == 2 && n[(size_t) Tier::Disk] == 4,
           "two resident blocks, two low copies, the rest on disk");
    // A block that overtakes a resident one is promoted and the loser demoted; only those two moves are reported.
    lfu.hit(kQwen.key(3, 8, 0), 10.0);
    lfu.step();
    const auto changes = lfu.rebalance();
    expect(lfu.tier(kQwen.key(3, 8, 0)) == Tier::Full, "the overtaking block is promoted to Full");
    expect(lfu.tier(kQwen.key(3, 7, 1)) == Tier::Low, "the block it passed is demoted to Low");
    expect(changes.size() == 2, "only the promotion and the demotion are reported");
}

/// Aging: a block that was hot once and went quiet halves its count every decay period, so a steadily used block
/// takes its place.  The same three tiers, on the same layout.
void test_aging() {
    for (const uint32_t decay : {0u, 2u}) {
        moe::BlockLfu lfu({1, 0, decay});
        lfu.hit(kQwen.key(5, 11, 0), 8.0);
        lfu.step();
        for (int i = 0; i < 6; ++i) {
            lfu.hit(kQwen.key(5, 12, 0), 1.0);
            lfu.step();
        }
        lfu.rebalance();
        const uint64_t winner = decay ? kQwen.key(5, 12, 0) : kQwen.key(5, 11, 0);
        expect(lfu.tier(winner) == Tier::Full,
               "decay " + std::to_string(decay) + ": the expected block is resident");
        expect(lfu.tier(winner == kQwen.key(5, 11, 0) ? kQwen.key(5, 12, 0) : kQwen.key(5, 11, 0)) == Tier::Disk,
               "decay " + std::to_string(decay) + ": the other block is on disk");
    }
}

/// The shared expert of a deepseek-style model is pinned: it stays Full outside the slots, takes no slot of its
/// own and is never ranked, even with a zero count.
void test_shared_expert_pinned() {
    moe::BlockLfu lfu({1, 1, 1, kSharedLayout});
    const uint64_t shared = kSharedLayout.key(60, kSharedExpert, 0);
    lfu.pin(shared);
    lfu.hit(kSharedLayout.key(60, 3, 0), 5.0);
    lfu.hit(kSharedLayout.key(60, 4, 0), 1.0);
    const auto changes = lfu.rebalance();
    expect(lfu.tier(shared) == Tier::Full, "the pinned shared expert is Full");
    expect(lfu.tier(kSharedLayout.key(60, 3, 0)) == Tier::Full, "the hottest routed expert takes the slot");
    expect(lfu.tier(kSharedLayout.key(60, 4, 0)) == Tier::Low, "the next routed block takes the low slot");
    expect(lfu.tier_counts()[(size_t) Tier::Full] == 2, "the pin takes no slot: 2 Full");
    expect(std::any_of(changes.begin(), changes.end(),
                       [&](const moe::TierChange& c) { return c.key == shared && c.to == Tier::Full; }),
           "the pin's move to Full is reported");
}

}  // namespace

int main() {
    test_layout();
    test_layout_bounds();
    test_block_counts_and_tiers();
    test_aging();
    test_shared_expert_pinned();
    if (g_fail) {
        std::printf("moe_block_cache_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("moe_block_cache_test: all ok\n");
    return 0;
}
