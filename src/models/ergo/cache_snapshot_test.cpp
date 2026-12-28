// src/models/ergo/cache_snapshot_test.cpp - Amazon Ergo: warm restart: the snapshot round trip, the
// refusals that send the cache cold (another pack, another block size, damage, truncation, bad magic, no file), the
// atomic write, and the preload order hottest first.
#include "models/ergo/cache_snapshot.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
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

/// Two source-pack identities (any 32 non-zero bytes): the pack the snapshots are taken on, and other model files.
const basalt::moe::PackIdentity kPack = basalt::moe::sha256(reinterpret_cast<const uint8_t*>("ergo pack"), 9);
const basalt::moe::PackIdentity kOtherPack = basalt::moe::sha256(reinterpret_cast<const uint8_t*>("ergo other"), 10);

/// A name of this run's own (two runs sharing a temp dir don't race on one file).
std::string snap_path() {
    static const std::string name = "ergo_cache_test." + std::to_string(std::random_device{}()) + ".snap";
    return (std::filesystem::path(basalt::platform::temp_dir()) / name).string();
}

/// True when a temp file of the writer (snap_path() + ".tmp.*") is still beside the snapshot.
bool temp_left() {
    const std::filesystem::path p(snap_path());
    const std::string stem = p.filename().string() + ".tmp.";
    for (const auto& e : std::filesystem::directory_iterator(p.parent_path()))
        if (e.path().filename().string().rfind(stem, 0) == 0) return true;
    return false;
}

/// A cache with a history: hits over several steps with decay every 3, a rebalance into 2 Full and 2 Low, a pin.
ergo::BlockLfu warmed() {
    ergo::BlockLfu c({2, 2, 3});
    const uint64_t pin = ergo::block_key(0, 0, 0);
    c.pin(pin);
    for (int s = 0; s < 7; ++s) {
        for (int b = 0; b < 6; ++b) c.hit(ergo::block_key(1, 10, b), 1.0 + b * (s % 3));
        c.step();
    }
    c.rebalance();
    return c;
}

ergo::CacheSnapshot take(const ergo::BlockLfu& c) { return ergo::take_snapshot(c, kPack); }

bool same(const ergo::SnapshotBlock& a, const ergo::SnapshotBlock& b) {
    return a.key == b.key && a.count == b.count && a.last == b.last && a.tier == b.tier;
}
bool same(const ergo::BlockState& a, const ergo::BlockState& b) {
    return same(static_cast<const ergo::SnapshotBlock&>(a), static_cast<const ergo::SnapshotBlock&>(b)) && a.pinned == b.pinned;
}

/// Equal blocks, every field of the type compared (a snapshot's SnapshotBlock has no pin: pins come from code).
template <class B>
bool same_blocks(const std::vector<B>& a, const std::vector<B>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const B& x, const B& y) { return same(x, y); });
}

/// Write, read back, restore into a fresh cache that pins its core block first (pins come from code, not the file):
/// the same blocks, counts, tiers and clock, no temp file left, and the restored cache ages and ranks exactly as the
/// original from there on.
void test_round_trip() {
    ergo::BlockLfu a = warmed();
    const ergo::CacheSnapshot s = take(a);
    std::string err;
    expect(ergo::write_cache_snapshot(snap_path(), s, err), "snapshot writes: " + err);
    expect(!temp_left(), "no temp file left behind");
    ergo::CacheSnapshot r;
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3}, r, err), "snapshot reads back: " + err);
    expect(r.identity == kPack && r.block_bytes == ergo::kCacheBlockBytes && r.clock == s.clock && r.decay_every == 3 &&
               same_blocks(r.blocks, s.blocks) && !r.blocks.empty(),
           "the snapshot round-trips every field");
    ergo::BlockLfu b({2, 2, 3});
    b.pin(ergo::block_key(0, 0, 0));   // pins come from code: the restarted cache pins its core block first
    b.import_state(r.blocks, r.clock);
    expect(same_blocks(b.export_state(), a.export_state()) && b.clock() == a.clock(), "the restored cache equals the original");
    for (int s2 = 0; s2 < 4; ++s2) {   // crosses a decay boundary: the aging state came back too
        a.hit(ergo::block_key(1, 10, 5), 2.0);
        b.hit(ergo::block_key(1, 10, 5), 2.0);
        a.step();
        b.step();
    }
    const auto ca = a.rebalance(), cb = b.rebalance();
    expect(same_blocks(b.export_state(), a.export_state()) && ca.size() == cb.size(), "and keeps aging and ranking the same");
    ergo::CacheSnapshot s3 = s;   // a second write replaces the first whole
    s3.clock += 100;
    expect(ergo::write_cache_snapshot(snap_path(), s3, err) && ergo::read_cache_snapshot(snap_path(), {kPack, 3}, r, err) &&
               r.clock == s.clock + 100,
           "a rewrite replaces the snapshot");
}

std::vector<uint8_t> file_bytes(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return {(std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()};
}

void put_bytes(const std::string& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}

/// A snapshot built by hand (block size left unset) still round-trips through Ergo's wrappers: the writer fills in
/// Ergo's fixed block size, as the reader does for the wanted one.
void test_default_block_size_round_trip() {
    ergo::CacheSnapshot s;
    s.identity = kPack;
    s.decay_every = 3;
    std::string err;
    expect(ergo::write_cache_snapshot(snap_path(), s, err), "a hand-built snapshot writes: " + err);
    ergo::CacheSnapshot r;
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3}, r, err) && r.block_bytes == ergo::kCacheBlockBytes,
           "a hand-built snapshot reads back with Ergo's block size: " + err);    // the encoder (what the tests forge files with) follows the same rule
    const std::vector<uint8_t> bytes = ergo::detail::encode(s);
    {
        std::ofstream f(snap_path(), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
    }
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3}, r, err) && r.block_bytes == ergo::kCacheBlockBytes,
           "a hand-built snapshot encoded by detail::encode reads back with Ergo's block size: " + err);
    // and restore takes 0 as Ergo's own, as read does
    ergo::BlockLfu c({2, 2, 3});
    std::vector<uint64_t> reload;
    expect(ergo::restore_cache_snapshot(snap_path(), kPack, c, reload, err, 0),
           "restore with a block size of 0 means Ergo's own: " + err);

}

/// The block size is part of the match: a snapshot cut for another size is refused, a cache cut for another size
/// refuses a good snapshot, and a matching non-default size is accepted.
void test_block_size_match() {
    const ergo::CacheSnapshot good = take(warmed());
    std::string err;
    ergo::CacheSnapshot out;
    out.clock = 4242;
    const auto refused = [&](const std::string& needle, const std::string& what) {
        const bool ok = ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err);
        expect(!ok && err.find(needle) != std::string::npos && out.clock == 4242, what + " (err '" + err + "')");
    };
    ergo::CacheSnapshot other = good;
    other.block_bytes = 2 * ergo::kCacheBlockBytes;
    ergo::write_cache_snapshot(snap_path(), other, err);
    refused("block size", "a snapshot with another block size is refused");
    ergo::write_cache_snapshot(snap_path(), good, err);
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3, 2 * ergo::kCacheBlockBytes}, out, err) &&
               err.find("block size") != std::string::npos && out.clock == 4242,
           "the block size is part of the match: a cache cut for another size refuses a good snapshot (err '" + err + "')");
    ergo::write_cache_snapshot(snap_path(), other, err);   // and a matching non-default size is accepted
    ergo::CacheSnapshot wide;
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3, 2 * ergo::kCacheBlockBytes}, wide, err) &&
               wide.block_bytes == 2 * ergo::kCacheBlockBytes && same_blocks(wide.blocks, other.blocks),
           "a snapshot read with its own non-default block size is accepted: " + err);
}

/// Each damaged or foreign snapshot is refused with its reason and leaves the caller's snapshot untouched.
void test_refusals() {
    const ergo::CacheSnapshot good = take(warmed());
    std::string err;
    ergo::write_cache_snapshot(snap_path(), good, err);
    const std::vector<uint8_t> bytes = file_bytes(snap_path());
    expect(bytes.size() > 64, "the good snapshot is on disk to damage");
    if (bytes.size() <= 64) return;
    ergo::CacheSnapshot out;
    out.clock = 4242;
    const auto refused = [&](const std::string& needle, const std::string& what) {
        const bool ok = ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err);
        expect(!ok && err.find(needle) != std::string::npos && out.clock == 4242, what + " (err '" + err + "')");
    };
    expect(!ergo::read_cache_snapshot(snap_path(), {kOtherPack, 3}, out, err) && err.find("another source identity") != std::string::npos &&
               out.clock == 4242,
           "a snapshot of another pack is refused");
    ergo::write_cache_snapshot(snap_path(), good, err);   // the block-size cases are test_block_size_match
    std::vector<uint8_t> b = bytes;
    b[b.size() / 2] ^= 0x40;
    put_bytes(snap_path(), b);
    refused("checksum", "a flipped byte is refused");
    b = bytes;
    b.resize(b.size() - 13);
    put_bytes(snap_path(), b);
    refused("checksum", "a truncated snapshot is refused");
    b = bytes;
    b.resize(20);
    put_bytes(snap_path(), b);
    refused("truncated", "a snapshot shorter than its header is refused");
    b = bytes;
    b[0] = 'X';
    put_bytes(snap_path(), b);
    refused("magic", "bad magic is refused");
    std::filesystem::remove(snap_path());
    refused("no file", "a missing snapshot is refused");
    ergo::write_cache_snapshot(snap_path(), good, err);
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 5}, out, err) && err.find("decay setting") != std::string::npos &&
               out.clock == 4242,
           "a snapshot aged under another decay setting is refused (err '" + err + "')");
    // checksum-valid forgeries: the record and version checks stand on their own
    const auto forged = [&](size_t at, const void* v, size_t n) {
        std::vector<uint8_t> f = bytes;
        std::memcpy(f.data() + at, v, n);
        const uint64_t sum = ergo::detail::fnv1a64(f.data(), f.size() - 8);
        std::memcpy(f.data() + f.size() - 8, &sum, 8);
        put_bytes(snap_path(), f);
    };
    const size_t rec = ergo::detail::kSnapHeaderBytes, rsz = ergo::detail::kSnapBlockBytes;
    const uint32_t v2 = ergo::kSnapshotVersion + 1;   // a version this reader does not know
    forged(ergo::detail::kSnapVersionAt, &v2, sizeof v2);
    refused("version " + std::to_string(v2), "another version is refused");
    uint64_t key0 = 0;
    std::memcpy(&key0, bytes.data() + rec, 8);
    forged(rec + rsz, &key0, 8);
    refused("bad block record", "a duplicate key is refused");
    const uint64_t future = good.clock + 1;
    forged(rec + ergo::detail::kSnapLastAt, &future, sizeof future);
    refused("bad block record", "a block used after the snapshot's clock is refused");
    const uint64_t at_clock = good.clock;   // the boundary: last == clock is a use this step, accepted
    forged(rec + ergo::detail::kSnapLastAt, &at_clock, sizeof at_clock);
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err), "a block used at the snapshot's clock reads: " + err);
    out.clock = 4242;
    uint64_t key1 = 0;   // record 0 given a key above record 1's: descending, not a duplicate, never the sentinel
    std::memcpy(&key1, bytes.data() + rec + rsz, sizeof key1);
    const uint64_t above = key1 + 1;
    forged(rec, &above, sizeof above);
    refused("bad block record", "descending keys are refused");
    const uint8_t tier3 = 3;
    forged(rec + ergo::detail::kSnapTierAt, &tier3, sizeof tier3);
    refused("bad block record", "a tier past Full is refused");
    const double nan = std::nan("");
    forged(rec + ergo::detail::kSnapCountAt, &nan, sizeof nan);
    refused("bad block record", "a NaN count is refused");
    const uint64_t big_n = 1000;
    forged(ergo::detail::kSnapNAt, &big_n, sizeof big_n);
    refused("block count", "a block count the file does not hold is refused");
    {   // a temp file a killed writer left is swept by the next write
        std::ofstream dead(snap_path() + ".tmp.dead", std::ios::binary);
        dead << "x";
        std::ofstream live(snap_path() + ".tmp.live", std::ios::binary);   // a live writer's, fresh: kept
        live << "y";
    }
    std::filesystem::last_write_time(snap_path() + ".tmp.dead",
                                     std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    expect(ergo::write_cache_snapshot(snap_path(), good, err) && !std::filesystem::exists(snap_path() + ".tmp.dead") &&
               std::filesystem::exists(snap_path() + ".tmp.live"),
           "a dead writer's temp file is swept, a live one's kept");
    std::filesystem::remove(snap_path() + ".tmp.live");
    std::filesystem::remove(snap_path());
    { std::ofstream big(snap_path(), std::ios::binary); }
    std::filesystem::resize_file(snap_path(), ergo::kMaxSnapshotBytes + 1);   // sparse
    refused("at most", "a snapshot past the size cap is refused before it is read");
}

/// A {4,4,3} cache with 10 blocks of rising heat (block 9 hottest), rebalanced: 4 Full, 4 Low, 2 Disk.
ergo::BlockLfu big_cache() {
    ergo::BlockLfu big({4, 4, 3});
    for (int s = 0; s < 3; ++s) {
        for (int b = 0; b < 10; ++b) big.hit(ergo::block_key(2, 3, b), 1.0 + b);
        big.step();
    }
    big.rebalance();
    return big;
}

/// A snapshot from a bigger cache restored into a smaller one is clamped to the smaller one's slots, hottest kept.
void test_import_clamps() {
    const ergo::BlockLfu big = big_cache();
    ergo::BlockLfu small({1, 2, 3});
    small.import_state(big.snapshot_blocks(), big.clock());
    int full = 0, low = 0;
    uint64_t hottest_full = ergo::kNoBlockKey;
    for (const ergo::BlockState& b : small.export_state()) {
        full += b.tier == ergo::Tier::Full;
        low += b.tier == ergo::Tier::Low;
        if (b.tier == ergo::Tier::Full) hottest_full = b.key;
    }
    expect(full == 1 && low == 2 && hottest_full == ergo::block_key(2, 3, 9),
           "a bigger cache's snapshot is clamped to 1 Full and 2 Low, the hottest block kept Full");
}

/// A snapshot holds no pins (SnapshotBlock has no pin field): only a block this cache pinned with pin() before the
/// import stays pinned; the snapshot's other blocks are ranked and clamped like any block.
void test_snapshot_pins() {
    std::vector<ergo::SnapshotBlock> blocks;
    for (int b = 0; b < 6; ++b) blocks.push_back({ergo::block_key(4, 1, b), 1.0 + b, 1, ergo::Tier::Full});
    ergo::BlockLfu c({1, 1, 3});
    const uint64_t core = ergo::block_key(4, 1, 0);
    c.pin(core);
    c.import_state(blocks, 2);
    int pinned = 0, full = 0, low = 0;
    bool core_pinned = false;
    for (const ergo::BlockState& b : c.export_state()) {
        pinned += b.pinned;
        if (b.pinned) core_pinned = b.key == core;
        full += !b.pinned && b.tier == ergo::Tier::Full;
        low += !b.pinned && b.tier == ergo::Tier::Low;
    }
    expect(pinned == 1 && core_pinned && full == 1 && low == 1,
           "a snapshot's pins are dropped except the cache's own, and the rest are clamped to 1 Full and 1 Low");
}

/// The clamp and the reload order rank by the same hotter(): with ties on count and on recency, the Full blocks the
/// clamp keeps are exactly preload_order's first full_slots.
void test_shared_ranking() {
    ergo::CacheSnapshot s;
    const double counts[5] = {3, 3, 5, 1, 3};
    const uint64_t lasts[5] = {1, 4, 2, 9, 4};
    for (int b = 0; b < 5; ++b) s.blocks.push_back({ergo::block_key(5, 0, b), counts[b], lasts[b], ergo::Tier::Full});
    s.clock = 10;
    ergo::BlockLfu c({2, 0, 3});
    c.import_state(s.blocks, s.clock);
    std::vector<uint64_t> kept;   // {2,0} slots: the clamp keeps 2 Full and moves the rest to Disk (no Low slot)
    size_t resident = 0;
    for (const ergo::BlockState& b : c.export_state()) {
        if (b.tier == ergo::Tier::Full) kept.push_back(b.key);
        resident += b.tier != ergo::Tier::Disk;
    }
    std::vector<uint64_t> top = ergo::preload_order(c);
    expect(resident == 2 && top.size() == resident, "the reload list holds exactly the resident blocks (2 Full, 0 Low)");
    std::sort(top.begin(), top.end());
    const std::vector<uint64_t> want = {ergo::block_key(5, 0, 1), ergo::block_key(5, 0, 2)};
    expect(kept == top && top == want, "the clamp keeps preload_order's top blocks (count, then recency, then key)");
}

/// The reload order: Full blocks first, by count then recency, then Low the same way; Disk blocks not at all.
void test_preload_order() {
    const std::vector<ergo::SnapshotBlock> blocks = {
        {1, 5.0, 9, Tier::Low},  {2, 9.0, 1, Tier::Full}, {3, 7.0, 4, Tier::Full},
        {4, 50.0, 9, Tier::Disk}, {5, 7.0, 6, Tier::Full}, {6, 6.0, 2, Tier::Low}};
    ergo::BlockLfu c({10, 10, 3});   // room for all: no clamp
    c.import_state(blocks, 10);
    const std::vector<uint64_t> want = {2, 5, 3, 6, 1};
    expect(ergo::preload_order(c) == want, "preload order: Full by count then recency, then Low, no Disk");
}

/// The reload list comes from the cache after the restore: a {4,4} snapshot restored into a {1,2} cache lists
/// exactly the 3 blocks the cache kept (hottest first), none of those the clamp moved to disk.
void test_preload_after_clamp() {
    const ergo::BlockLfu big = big_cache();
    ergo::BlockLfu small({1, 2, 3});
    small.import_state(big.snapshot_blocks(), big.clock());
    const std::vector<uint64_t> got = ergo::preload_order(small);
    const std::vector<uint64_t> want = {ergo::block_key(2, 3, 9), ergo::block_key(2, 3, 8), ergo::block_key(2, 3, 7)};
    expect(got == want, "the reload list is the restored cache's 3 resident blocks, hottest first (got " +
                            std::to_string(got.size()) + ")");
}

/// A code-pinned block is on the reload list, first, beside the unpinned resident one, and the pin survives the
/// import (nothing resident is left off the list).
void test_preload_lists_pinned() {
    const uint64_t pinned = ergo::block_key(7, 0, 0), plain = ergo::block_key(7, 0, 1);
    ergo::BlockLfu c({4, 4, 3});
    c.pin(pinned);
    c.import_state({{pinned, 5.0, 1, Tier::Full}, {plain, 1.0, 1, Tier::Full}}, 2);
    const std::vector<ergo::BlockState> st = c.export_state();
    const std::vector<uint64_t> want = {pinned, plain};
    expect(st.size() == 2 && st[0].key == pinned && st[0].pinned && ergo::preload_order(c) == want,
           "the reload list holds the code-pinned block first, then the unpinned one");
}

/// The tier rule outranks heat: an unpinned Low block 100 times hotter than an unpinned Full one is listed after it.
void test_preload_tier_before_heat() {
    ergo::BlockLfu c({4, 4, 3});
    c.import_state({{1, 100.0, 5, Tier::Low}, {2, 1.0, 5, Tier::Full}}, 6);
    const std::vector<uint64_t> want = {2, 1};
    expect(ergo::preload_order(c) == want, "a cold Full block is listed before a hot Low block");
}

/// The pin rule outranks tier and heat: a code-pinned block the snapshot had cold and Low is listed before an
/// unpinned hot Full block.
void test_preload_pin_before_heat() {
    ergo::BlockLfu c({4, 4, 3});
    c.pin(1);
    c.import_state({{1, 1.0, 1, Tier::Low}, {2, 100.0, 5, Tier::Full}}, 6);
    const std::vector<uint64_t> want = {1, 2};
    expect(ergo::preload_order(c) == want, "a pinned cold block is listed before an unpinned hot Full block");
}

/// A code-pinned block the snapshot recorded on Disk stays resident (Full, as rebalance places every pinned block),
/// so the reload list is exactly the resident set and lists it.
void test_pinned_never_disk() {
    const uint64_t core = ergo::block_key(8, 0, 0), plain = ergo::block_key(8, 0, 1);
    ergo::BlockLfu c({4, 4, 3});
    c.pin(core);
    c.import_state({{core, 1.0, 1, Tier::Disk}, {plain, 2.0, 1, Tier::Low}}, 2);
    size_t resident = 0;
    for (const ergo::BlockState& b : c.export_state()) resident += b.tier != Tier::Disk;
    const std::vector<uint64_t> want = {core, plain};
    expect(c.tier(core) == ergo::BlockLfu::kPinnedTier && resident == 2 && ergo::preload_order(c) == want,
           "a pinned block recorded on Disk is restored to the pinned tier and listed first");
    c.rebalance();   // the same rule: a rebalance after the restore leaves the pinned block where the import put it
    expect(c.tier(core) == ergo::BlockLfu::kPinnedTier, "rebalance agrees with import_state on the pinned tier");
}

/// The snapshot's decay setting and the restore's match come from the cache itself (no hand-copied value that could
/// disagree): a snapshot of a decay-3 cache records 3, and a decay-5 cache refuses it.
void test_decay_from_cache() {
    std::string err;
    const ergo::CacheSnapshot s = ergo::take_snapshot(warmed(), kPack);
    expect(s.decay_every == 3 && ergo::write_cache_snapshot(snap_path(), s, err), "the snapshot records the cache's decay 3");
    ergo::BlockLfu five({2, 2, 5});
    std::vector<uint64_t> reload;
    expect(!ergo::restore_cache_snapshot(snap_path(), kPack, five, reload, err) &&
               err.find("decay setting") != std::string::npos && five.decay_every() == 5,
           "a decay-5 cache refuses a decay-3 snapshot (err '" + err + "')");
}

/// A non-default block size goes through both wrappers: taken and restored with 2x blocks it restores; a restore with
/// the default size refuses it (the cache cold).
void test_wrappers_block_size() {
    std::string err;
    const uint64_t wide = 2 * ergo::kCacheBlockBytes;
    expect(ergo::write_cache_snapshot(snap_path(), ergo::take_snapshot(big_cache(), kPack, wide), err), "writes: " + err);
    ergo::BlockLfu a({1, 2, 3}), b({1, 2, 3});
    std::vector<uint64_t> reload;
    expect(ergo::restore_cache_snapshot(snap_path(), kPack, a, reload, err, wide) && reload.size() == 3,
           "a 2x-block snapshot restores with a 2x-block restore: " + err);
    expect(!ergo::restore_cache_snapshot(snap_path(), kPack, b, reload, err) && err.find("block size") != std::string::npos &&
               b.tracked() == 0 && reload.empty(),
           "and a default-size restore refuses it (err '" + err + "')");
}

/// snapshot_blocks() is export_state() without the pins: a warmed cache (distinct counts, last uses and tiers) gives
/// the same blocks, field for field, in the same order.
void test_snapshot_blocks_match_state() {
    const ergo::BlockLfu c = warmed();
    const std::vector<ergo::SnapshotBlock> recs = c.snapshot_blocks();
    const std::vector<ergo::BlockState> st = c.export_state();
    bool ok = recs.size() == st.size() && recs.size() > 3;
    for (size_t i = 0; ok && i < recs.size(); ++i) ok = same(recs[i], static_cast<const ergo::SnapshotBlock&>(st[i]));
    expect(ok, "snapshot_blocks() holds export_state()'s blocks, every persisted field, in key order");
}

/// A code-pinned block the snapshot does not hold at all stays pinned and is made Full (resident), first on the list.
void test_pinned_absent_from_snapshot() {
    const uint64_t core = ergo::block_key(9, 0, 0), plain = ergo::block_key(9, 0, 1);
    ergo::BlockLfu c({1, 1, 3});
    c.pin(core);   // tracked, never rebalanced: Disk until now
    c.import_state({{plain, 3.0, 1, Tier::Full}}, 2);
    const std::vector<uint64_t> want = {core, plain};
    expect(c.tier(core) == Tier::Full && ergo::preload_order(c) == want,
           "a pinned block the snapshot does not hold is restored Full and listed first");
}

/// The restart entry point: a saved snapshot of a {4,4} cache restored into a {1,2} cache yields its 3 resident blocks
/// hottest first; a missing snapshot is false with the reason, the cache left cold and the list empty.
void test_restore() {
    const ergo::BlockLfu big = big_cache();
    std::string err;
    expect(ergo::write_cache_snapshot(snap_path(), ergo::take_snapshot(big, kPack), err), "snapshot writes: " + err);
    ergo::BlockLfu small({1, 2, 3});
    std::vector<uint64_t> reload;
    const std::vector<uint64_t> want = {ergo::block_key(2, 3, 9), ergo::block_key(2, 3, 8), ergo::block_key(2, 3, 7)};
    expect(ergo::restore_cache_snapshot(snap_path(), kPack, small, reload, err) && reload == want &&
               small.clock() == big.clock(),
           "restore imports the snapshot and returns the 3 resident blocks hottest first: " + err);
    std::filesystem::remove(snap_path());
    ergo::BlockLfu cold({1, 2, 3});
    reload = {42};
    expect(!ergo::restore_cache_snapshot(snap_path(), kPack, cold, reload, err) && reload.empty() &&
               cold.tracked() == 0 && err.find("no file") != std::string::npos,
           "a missing snapshot restores nothing: false, the cache cold, the list empty (err '" + err + "')");
    ergo::BlockLfu warm = warmed();   // pinned and warm: a refused snapshot (another pack) must leave it exactly as it was
    expect(ergo::write_cache_snapshot(snap_path(), ergo::take_snapshot(big, kPack), err), "snapshot writes: " + err);
    const std::vector<ergo::BlockState> before = warm.export_state();
    reload = {42};
    expect(!ergo::restore_cache_snapshot(snap_path(), kOtherPack, warm, reload, err) && reload.empty() &&
               same_blocks(warm.export_state(), before) && err.find("another source identity") != std::string::npos,
           "a refused snapshot leaves a warm, pinned cache untouched and the list empty (err '" + err + "')");
}

/// A block pinned after the import (still on Disk until the next rebalance) is on the reload list: pinned blocks are
/// always loaded, since a missing one would not fail safe.
void test_pin_after_import() {
    ergo::BlockLfu c({4, 4, 3});
    c.import_state({{1, 1.0, 1, Tier::Disk}, {2, 5.0, 1, Tier::Full}}, 2);
    c.pin(1);
    const std::vector<uint64_t> want = {1, 2};
    expect(ergo::preload_order(c) == want, "a block pinned after the import is listed, first");
}

/// Duplicate keys in an import neither add nor drop a pin: pins are read from the table before the import.  A
/// pinned key k given twice stays pinned and Full; an unpinned key j given twice stays unpinned.
void test_import_duplicate_no_pin() {
    const uint64_t k = ergo::block_key(6, 2, 1), j = ergo::block_key(6, 2, 2);
    ergo::BlockLfu c({2, 2, 3});
    c.pin(k);
    c.import_state({{j, 2.0, 1, Tier::Full}, {j, 3.0, 2, Tier::Full}, {k, 2.0, 1, Tier::Low}, {k, 3.0, 2, Tier::Low}}, 5);
    const std::vector<ergo::BlockState> st = c.export_state();
    const auto find = [&](uint64_t key) { return std::find_if(st.begin(), st.end(), [&](const ergo::BlockState& b) { return b.key == key; }); };
    expect(st.size() == 2 && find(k)->pinned && find(k)->tier == Tier::Full && !find(j)->pinned,
           "a duplicated pinned key stays pinned and Full, a duplicated unpinned key stays unpinned");
}

/// The snapshot write's failure paths: an output in a missing directory (the open fails) and an output that is a
/// non-empty directory (the rename fails).  Each is false with its step named and leaves no temp file.
void test_write_failures() {
    const ergo::CacheSnapshot s = take(warmed());
    std::string err;
    const std::string missing = snap_path() + ".no-such-dir/x.snap";
    expect(!ergo::write_cache_snapshot(missing, s, err) && err.find("open") != std::string::npos,
           "a snapshot into a missing directory is refused naming the open (err '" + err + "')");
    const std::string dir = snap_path() + ".dir";   // snap_path is unique per run, and the test must create it
    const bool made = std::filesystem::create_directory(dir);
    expect(made, "the test's own directory is new (nothing of another run's is touched)");
    if (!made) return;
    { std::ofstream keep(dir + "/keep", std::ios::binary); keep << "k"; }
    expect(!ergo::write_cache_snapshot(dir, s, err) && err.find("rename") != std::string::npos &&
               std::filesystem::exists(dir + "/keep"),
           "a snapshot over a non-empty directory is refused naming the rename, the directory intact (err '" + err + "')");
    bool left = false;
    const std::string stem = std::filesystem::path(dir).filename().string() + ".";   // any name the writer derives
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(dir).parent_path()))
        left = left || e.path().filename().string().rfind(stem, 0) == 0;
    expect(!left, "a failed rename leaves no temp file");
    std::filesystem::remove_all(dir);
}

/// The encoded size agrees with the header constants: an empty snapshot is the header and the checksum, and each
/// block adds one record.
void test_encode_size() {
    ergo::CacheSnapshot s;
    const size_t empty = ergo::detail::encode(s).size();
    s.blocks.push_back({ergo::block_key(1, 1, 1), 1.0, 0, Tier::Low});
    const size_t one = ergo::detail::encode(s).size();
    expect(empty == ergo::detail::kSnapHeaderBytes + ergo::detail::kSnapSumBytes &&
               one == empty + ergo::detail::kSnapBlockBytes,
           "encode's sizes match kSnapHeaderBytes, kSnapBlockBytes and kSnapSumBytes");
    const std::vector<uint8_t> b = ergo::detail::encode(s);
    uint32_t version = 0;
    std::memcpy(&version, b.data() + ergo::detail::kSnapVersionAt, sizeof version);
    expect(std::memcmp(b.data(), "ERGOSNP3", 8) == 0 && version == 3 && ergo::kSnapshotVersion == 3,
           "the magic and the version field name the same format (ERGOSNP3, version 3: with the source-pack identity)");
}

/// The source-pack identity: an old ERGOSNP2 snapshot (no identity), a snapshot whose identity is unset and a pack
/// with no identity all start cold, as does a snapshot taken on other model files.
void test_snapshot_identity() {
    std::string err;
    ergo::CacheSnapshot out;
    out.clock = 77;
    expect(ergo::write_cache_snapshot(snap_path(), take(warmed()), err), "identity: writes: " + err);
    std::vector<uint8_t> b;
    {
        std::ifstream f(snap_path(), std::ios::binary);
        b.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::vector<uint8_t> old = b;   // what an ERGOSNP2 file starts with
    old[7] = '2';
    {
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(old.data()), (std::streamsize) old.size());
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("older snapshot") != std::string::npos &&
               out.clock == 77,
           "identity: an old ERGOSNP2 snapshot is refused, starting cold (err '" + err + "')");
    {
        // a real ERGOSNP2 shape: its header (this one's without the 32-byte identity, 8-byte pack id instead), no records, checksum
        std::vector<uint8_t> v2(basalt::moe::detail::kSnapHeaderBytes - sizeof(basalt::moe::PackIdentity) + sizeof(uint64_t) +
                                    basalt::moe::detail::kSnapSumBytes,
                                0);
        std::memcpy(v2.data(), "ERGOSNP2", 8);
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(v2.data()), (std::streamsize) v2.size());
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("older snapshot") != std::string::npos,
           "identity: a 56-byte ERGOSNP2 file is refused as an older snapshot, not as truncated (err '" + err + "')");
    {
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o << std::string(200, 'z');
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("older") == std::string::npos &&
               err.find("not this model's snapshot") != std::string::npos,
           "identity: an unrelated file is not called an older snapshot (err '" + err + "')");
    for (const char* v : {"ERGOSNP4", "ERGOSNP9"}) {
        std::vector<uint8_t> nw = b;
        std::memcpy(nw.data(), v, 8);
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(nw.data()), (std::streamsize) nw.size());
        o.close();
        expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("newer build") != std::string::npos &&
                   err.find("older") == std::string::npos,
               std::string("identity: ") + v + " is called newer, not older (err '" + err + "')");
    }
    {
        std::vector<uint8_t> v9 = b;   // the right magic, version field 9, checksum made good
        const uint32_t nine = 9;
        std::memcpy(v9.data() + basalt::moe::detail::kSnapVersionAt, &nine, sizeof nine);
        const uint64_t sum = basalt::moe::detail::fnv1a64(v9.data(), v9.size() - basalt::moe::detail::kSnapSumBytes);
        std::memcpy(v9.data() + v9.size() - basalt::moe::detail::kSnapSumBytes, &sum, sizeof sum);
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(v9.data()), (std::streamsize) v9.size());
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("newer build") != std::string::npos &&
               err.find("starting cold") != std::string::npos,
           "identity: a version field of 9 says newer build, starting cold (err '" + err + "')");
    {
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o << "ERG";
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("truncated") != std::string::npos,
           "identity: a 3-byte file is truncated (err '" + err + "')");
    ergo::CacheSnapshot unset = take(warmed());
    unset.identity.fill(0);
    expect(!ergo::write_cache_snapshot(snap_path(), unset, err) && err.find("no recorded section digests") != std::string::npos &&
               err.find("re-convert") != std::string::npos,
           "identity: an unset-identity snapshot is never written (err '" + err + "')");
    {
        std::vector<uint8_t> z = b;   // a file with a zeroed identity (bytes 12..43), its checksum made good again
        const size_t at = basalt::moe::detail::kSnapVersionAt + sizeof(uint32_t);
        std::fill(z.begin() + (std::ptrdiff_t) at, z.begin() + (std::ptrdiff_t) (at + sizeof(basalt::moe::PackIdentity)), uint8_t(0));
        const uint64_t sum = basalt::moe::detail::fnv1a64(z.data(), z.size() - 8);
        std::memcpy(z.data() + z.size() - 8, &sum, 8);
        std::ofstream o(snap_path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(z.data()), (std::streamsize) z.size());
    }
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack, 3}, out, err) && err.find("no source-pack identity") != std::string::npos,
           "identity: a snapshot with no identity is refused (err '" + err + "')");
    expect(ergo::write_cache_snapshot(snap_path(), take(warmed()), err), "identity: rewrites: " + err);
    expect(!ergo::read_cache_snapshot(snap_path(), {basalt::moe::PackIdentity{}, 3}, out, err) &&
               err.find("this pack has no source identity") != std::string::npos &&
               err.find("re-convert") != std::string::npos,
           "identity: a pack with no identity never restores a snapshot (err '" + err + "')");
    expect(!ergo::read_cache_snapshot(snap_path(), {kOtherPack, 3}, out, err) && err.find("pack files, block size or warm format changed") != std::string::npos &&
               err.find("next clean shutdown") != std::string::npos,
           "identity: a snapshot from other model files starts cold (err '" + err + "')");
}

}  // namespace

int main() {
    test_snapshot_identity();
    test_default_block_size_round_trip();
    test_round_trip();
    test_refusals();
    test_block_size_match();
    test_preload_order();
    test_import_clamps();
    test_snapshot_pins();
    test_shared_ranking();
    test_preload_after_clamp();
    test_import_duplicate_no_pin();
    test_preload_lists_pinned();
    test_write_failures();
    test_encode_size();
    test_preload_tier_before_heat();
    test_preload_pin_before_heat();
    test_pinned_never_disk();
    test_restore();
    test_pin_after_import();
    test_pinned_absent_from_snapshot();
    test_decay_from_cache();
    test_snapshot_blocks_match_state();
    test_wrappers_block_size();
    std::error_code ec;
    std::filesystem::remove(snap_path(), ec);
    if (g_fail) {
        std::printf("ergo_cache_snapshot_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_cache_snapshot_test: all ok\n");
    return 0;
}
