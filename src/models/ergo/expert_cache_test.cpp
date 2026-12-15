// src/models/ergo/expert_cache_test.cpp - Amazon Ergo (2823): the expert cache's block-level LFU with aging and tiers,
// held against a whole-expert LRU on the cases where the two must choose differently.
#include "models/ergo/expert_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <list>
#include <set>
#include <string>
#include <vector>

namespace {

namespace ergo = basalt::models::ergo;
using ergo::Tier;

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

/// The design this cache replaces: whole experts, least recently used evicted, capacity in experts.
class ExpertLru {
public:
    explicit ExpertLru(size_t cap) : cap_(cap) {}
    void touch(int expert) {
        order_.remove(expert);
        order_.push_front(expert);
        if (order_.size() > cap_) order_.pop_back();
    }
    bool resident(int expert) const { return std::find(order_.begin(), order_.end(), expert) != order_.end(); }

private:
    size_t cap_;
    std::list<int> order_;
};

/// LRU at block grain (capacity in blocks): the most recently touched blocks stay.
class BlockLru {
public:
    explicit BlockLru(size_t cap) : cap_(cap) {}
    void touch(uint64_t key) {
        order_.remove(key);
        order_.push_front(key);
        if (order_.size() > cap_) order_.pop_back();
    }
    bool resident(uint64_t key) const { return std::find(order_.begin(), order_.end(), key) != order_.end(); }

private:
    size_t cap_;
    std::list<uint64_t> order_;
};

constexpr int kLayer = 1, kBlocks = 4;
constexpr int kA = 10, kB = 20, kC = 30, kD = 40;

bool all_blocks(const ergo::BlockLfu& c, int expert, int n, Tier t) {
    for (int b = 0; b < n; ++b)
        if (c.tier(ergo::block_key(kLayer, expert, b)) != t) return false;
    return true;
}

/// The block unit is 17 x 4 KiB, one contiguous read of 16 up rows or 32 down rows, and divides Ergo's expert blob.
void test_block_geometry() {
    constexpr uint64_t kRow8192 = 8192 / 32 * 17, kRow4096 = 4096 / 32 * 17;   // MXFP4 row bytes: 32 values per 17 B
    expect(ergo::kCacheBlockUnitBytes % 4096 == 0, "block unit is 4 KiB aligned");
    expect(ergo::kCacheBlockUnitBytes == 16 * kRow8192 && ergo::kCacheBlockUnitBytes == 32 * kRow4096, "block unit = 16 up rows = 32 down rows");
    expect(ergo::kCacheBlockBytes % ergo::kCacheBlockUnitBytes == 0, "block size is whole units");
    constexpr uint64_t kErgoBlob = 4096 * kRow8192 + 8192 * kRow4096;   // up [4096 x 8192] then down [8192 x 4096]
    expect(kErgoBlob == 35651584, "Ergo expert blob is 35,651,584 bytes");
    expect(kErgoBlob % ergo::kCacheBlockBytes == 0, "the blob is whole blocks");
    expect(ergo::blocks_per_expert(kErgoBlob) == (int) (kErgoBlob / ergo::kCacheBlockBytes), "blocks_per_expert");
    expect(ergo::blocks_per_expert(ergo::kCacheBlockBytes + 1) == 2, "a short last block still costs a block");
    std::set<uint64_t> keys;
    for (int l : {0, 63}) for (int e : {0, 255}) for (int b : {0, 511}) keys.insert(ergo::block_key(l, e, b));
    expect(keys.size() == 8, "block keys are distinct");
}

/// Expert A was used often a while ago, expert B once just now.  Whole-expert LRU keeps B; block LFU keeps A.
void test_frequent_beats_recent() {
    ExpertLru lru(1);
    ergo::BlockLfu lfu({kBlocks, 0, 0});
    for (int i = 0; i < 5; ++i) {
        lru.touch(kA);
        lfu.hit_expert(kLayer, kA, kBlocks, 1.0);
        lfu.step();
    }
    lru.touch(kB);
    lfu.hit_expert(kLayer, kB, kBlocks, 1.0);
    lfu.step();
    lfu.rebalance();
    expect(lru.resident(kB) && !lru.resident(kA), "whole-expert LRU keeps the recent expert");
    expect(all_blocks(lfu, kA, kBlocks, Tier::Full), "block LFU keeps the frequent expert's blocks");
    expect(all_blocks(lfu, kB, kBlocks, Tier::Disk), "block LFU leaves the once-used expert on disk");
}

/// A was hot once (count 8), then went quiet while B was used every step for 6 steps (count 6 without aging).
/// Without decay A still wins; with counts halved every 2 steps A ages out and B takes the slots.
void test_aging() {
    for (const uint32_t decay : {0u, 2u}) {
        ergo::BlockLfu lfu({kBlocks, 0, decay});
        lfu.hit_expert(kLayer, kA, kBlocks, 8.0);
        lfu.step();
        for (int i = 0; i < 6; ++i) {
            lfu.hit_expert(kLayer, kB, kBlocks, 1.0);
            lfu.step();
        }
        lfu.rebalance();
        const int winner = decay ? kB : kA;
        expect(all_blocks(lfu, winner, kBlocks, Tier::Full), "decay " + std::to_string(decay) + ": the expected expert is resident");
        expect(all_blocks(lfu, winner == kA ? kB : kA, kBlocks, Tier::Disk), "decay " + std::to_string(decay) + ": the other is on disk");
    }
}

/// C's routing mass sits on its first two blocks; D spreads evenly.  Two slots of 8-block experts: a whole-expert
/// cache can't hold either, block LFU holds exactly C's two hot blocks.
void test_hot_rows_of_cold_expert() {
    constexpr int kN = 8;
    const double c_mass[kN] = {0.45, 0.45, 0.1 / 6, 0.1 / 6, 0.1 / 6, 0.1 / 6, 0.1 / 6, 0.1 / 6};
    ergo::BlockLfu fair({2, 0, 0});
    const double d_mass[kN] = {0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125};
    for (int i = 0; i < 3; ++i) {
        fair.hit_expert(kLayer, kC, kN, 1.0, c_mass);
        fair.step();
        fair.hit_expert(kLayer, kD, kN, 1.0, d_mass);   // D is always the more recent: LRU would keep D's blocks
        fair.step();
    }
    fair.rebalance();
    // LRU at the same budget of 2 blocks, even at block grain: the last two blocks touched are D's 6 and 7
    BlockLru lru(2);
    for (int i = 0; i < 3; ++i)
        for (int e : {kC, kD})
            for (int b = 0; b < kN; ++b) lru.touch(ergo::block_key(kLayer, e, b));
    expect(lru.resident(ergo::block_key(kLayer, kD, 6)) && lru.resident(ergo::block_key(kLayer, kD, 7)) &&
               !lru.resident(ergo::block_key(kLayer, kC, 0)),
           "block LRU of 2 blocks keeps D's last two blocks, not C's hot ones");
    expect(fair.tier(ergo::block_key(kLayer, kC, 0)) == Tier::Full && fair.tier(ergo::block_key(kLayer, kC, 1)) == Tier::Full,
           "block LFU holds C's two hot blocks");
    expect(fair.tier(ergo::block_key(kLayer, kC, 2)) == Tier::Disk && all_blocks(fair, kD, kN, Tier::Disk),
           "and nothing else");
}

/// Out-of-range keys never alias, bad amounts are ignored, a short block_mass is refused, aged-out blocks are forgotten.
void test_guards() {
    expect(ergo::block_key(0, 0, ergo::kKeyBlocks - 1) != ergo::block_key(0, 1, 0), "the last block is its own key");
    expect(ergo::block_key(0, 0, ergo::kKeyBlocks) == ergo::kNoBlockKey && ergo::block_key(0, 0, -1) == ergo::kNoBlockKey &&
               ergo::block_key(0, ergo::kKeyExperts, 0) == ergo::kNoBlockKey && ergo::block_key(ergo::kKeyLayers, 0, 0) == ergo::kNoBlockKey,
           "out-of-range fields give kNoBlockKey");
    ergo::BlockLfu lfu({1, 0, 1});
    lfu.hit(ergo::kNoBlockKey, 1.0);
    lfu.pin(ergo::kNoBlockKey);
    const uint64_t k = ergo::block_key(kLayer, kA, 0);
    lfu.hit(k, 1.0);
    lfu.hit(k, std::nan(""));
    lfu.hit(k, -5.0);
    lfu.hit(k, HUGE_VAL);
    expect(lfu.count(k) == 1.0 && lfu.tracked() == 1, "NaN, negative, infinite and kNoBlockKey hits ignored");
    const double short_mass[4] = {0.25, 0.25, 0.25, 0.25};
    expect(!lfu.hit_expert(kLayer, kB, 8, 1.0, short_mass) && lfu.tracked() == 1, "a block_mass shorter than n_blocks is refused");
    expect(!lfu.hit_expert(kLayer, kB, -1, 1.0) && !lfu.hit_expert(kLayer, kB, ergo::kKeyBlocks + 1, 1.0) &&
               !lfu.hit_expert(-1, kB, 2, 1.0) && !lfu.hit_expert(kLayer, kB, 2, std::nan("")),
           "hit_expert refuses bad n_blocks, layer and weight");
    const double huge_mass[2] = {1e300, 0.5};   // each finite, but 1e300 x 1e300 is infinite
    expect(!lfu.hit_expert(kLayer, kB, 2, 1e300, huge_mass) && lfu.tracked() == 1,
           "an infinite weight x block_mass product refuses the whole call");
    const double bad_mass[2] = {0.5, -0.5};
    expect(!lfu.hit_expert(kLayer, kB, 2, 1.0, bad_mass) && lfu.tracked() == 1, "a negative block_mass entry refuses the whole call");
    const uint64_t top = ergo::block_key(ergo::kKeyLayers - 1, ergo::kKeyExperts - 1, ergo::kKeyBlocks - 1);
    expect(top != ergo::kNoBlockKey && top != ergo::block_key(ergo::kKeyLayers - 1, ergo::kKeyExperts - 1, ergo::kKeyBlocks - 2) &&
               ergo::block_key(1, 0, 0) != ergo::block_key(0, ergo::kKeyExperts - 1, ergo::kKeyBlocks - 1),
           "the largest key is a real key, and fields at their maximum don't collide");
    lfu.rebalance();   // k takes the slot
    lfu.hit(ergo::block_key(kLayer, kB, 0), 0.5);
    for (int i = 0; i < 40; ++i) lfu.step();
    expect(lfu.tracked() == 1 && lfu.tier(k) == Tier::Full, "the aged-out disk block is forgotten, the resident one kept");
}

/// Equal counts: the more recent use wins the slot; equal counts and recency: the lower key wins.
void test_ties() {
    ergo::BlockLfu by_recency({1, 0, 0});
    by_recency.hit(ergo::block_key(kLayer, kA, 0), 1.0);
    by_recency.step();
    by_recency.hit(ergo::block_key(kLayer, kB, 0), 1.0);
    by_recency.rebalance();
    expect(by_recency.tier(ergo::block_key(kLayer, kB, 0)) == Tier::Full, "a count tie goes to the more recent block");
    ergo::BlockLfu by_key({1, 0, 0});
    by_key.hit(ergo::block_key(kLayer, kB, 0), 1.0);
    by_key.hit(ergo::block_key(kLayer, kA, 0), 1.0);
    by_key.rebalance();
    expect(by_key.tier(ergo::block_key(kLayer, kA, 0)) == Tier::Full, "a full tie goes to the lower key");
}

/// Ten blocks of distinct counts: the top 2 Full, the next 3 Low, the rest Disk; a Low block that overtakes a Full one
/// is promoted and the lowest Full one demoted, and only those two changes are reported.
void test_tiers() {
    ergo::BlockLfu lfu({2, 3, 0});
    for (int b = 0; b < 10; ++b) lfu.hit(ergo::block_key(kLayer, kA, b), 10.0 - b);
    lfu.step();
    const auto first = lfu.rebalance();
    for (int b = 0; b < 10; ++b) {
        const Tier want = b < 2 ? Tier::Full : b < 5 ? Tier::Low : Tier::Disk;
        expect(lfu.tier(ergo::block_key(kLayer, kA, b)) == want, "tier of block " + std::to_string(b));
    }
    expect(first.size() == 5, "the first rebalance reports the 5 blocks that left Disk");
    const std::vector<size_t> n = lfu.tier_counts();
    expect(n[(size_t) Tier::Full] == 2 && n[(size_t) Tier::Low] == 3 && n[(size_t) Tier::Disk] == 5, "tier counts");
    lfu.hit(ergo::block_key(kLayer, kA, 4), 5.0);   // block 4: 6 -> 11, past block 0's 10
    lfu.step();
    const auto second = lfu.rebalance();
    expect(lfu.tier(ergo::block_key(kLayer, kA, 4)) == Tier::Full, "block 4 promoted to Full");
    expect(lfu.tier(ergo::block_key(kLayer, kA, 1)) == Tier::Low, "block 1 demoted to Low");
    expect(lfu.tier(ergo::block_key(kLayer, kA, 3)) == Tier::Low && lfu.tier(ergo::block_key(kLayer, kA, 5)) == Tier::Disk,
           "the rest keep their tiers");
    expect(second.size() == 2, "two changes reported (block 4 up, block 1 down)");
}

/// A pinned block stays Full, takes no slot and is never ranked, even with a zero count.
void test_pin() {
    ergo::BlockLfu lfu({1, 0, 1});
    const uint64_t core = ergo::block_key(0, 0, 0);
    lfu.hit(core, 100.0);   // the hottest block: if pins were ranked it would take the one slot
    lfu.pin(core);
    lfu.hit(ergo::block_key(kLayer, kA, 0), 3.0);
    lfu.hit(ergo::block_key(kLayer, kA, 1), 2.0);
    for (int i = 0; i < 5; ++i) lfu.step();
    const auto changes = lfu.rebalance();
    expect(lfu.tier(core) == Tier::Full, "pinned block is Full");
    expect(std::any_of(changes.begin(), changes.end(),
                       [&](const ergo::TierChange& c) { return c.key == core && c.from == Tier::Disk && c.to == Tier::Full; }),
           "the pin's Disk to Full move is reported");
    expect(lfu.tier_counts()[(size_t) Tier::Full] == 2, "the pin takes no slot: 2 Full");
    lfu.pin(core);
    expect(lfu.rebalance().empty(), "a repeat pin and rebalance change nothing");
    expect(lfu.tier(ergo::block_key(kLayer, kA, 0)) == Tier::Full, "the one slot still goes to the top block");
    expect(lfu.tier(ergo::block_key(kLayer, kA, 1)) == Tier::Disk, "the next block is on disk");
    expect(lfu.tier(ergo::block_key(kLayer, kB, 0)) == Tier::Disk, "an unseen block is on disk");
}

}  // namespace

int main() {
    test_block_geometry();
    test_frequent_beats_recent();
    test_aging();
    test_hot_rows_of_cold_expert();
    test_tiers();
    test_pin();
    test_guards();
    test_ties();
    if (g_fail) {
        std::printf("ergo_expert_cache_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_expert_cache_test: all ok\n");
    return 0;
}
