// src/models/ergo/cache_snapshot_test.cpp - Amazon Ergo (2823): warm restart: the snapshot round trip, the
// refusals that send the cache cold (another pack, another block size, damage, truncation, bad magic, no file), the
// atomic write, and the preload order hottest first.
#include "models/ergo/cache_snapshot.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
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

constexpr uint64_t kPack = 0x5eedf00dull;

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

ergo::CacheSnapshot take(const ergo::BlockLfu& c) {
    ergo::CacheSnapshot s;
    s.pack_id = kPack;
    s.clock = c.clock();
    s.decay_every = 3;
    s.blocks = c.export_state();
    return s;
}

bool same_blocks(const std::vector<ergo::BlockState>& a, const std::vector<ergo::BlockState>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].key != b[i].key || a[i].count != b[i].count || a[i].last != b[i].last || a[i].tier != b[i].tier ||
            a[i].pinned != b[i].pinned)
            return false;
    return true;
}

/// Write, read back, restore into a fresh cache: the same blocks, counts, tiers, pins and clock, no temp file left,
/// and the restored cache ages and ranks exactly as the original from there on.
void test_round_trip() {
    ergo::BlockLfu a = warmed();
    const ergo::CacheSnapshot s = take(a);
    std::string err;
    expect(ergo::write_cache_snapshot(snap_path(), s, err), "snapshot writes: " + err);
    expect(!temp_left(), "no temp file left behind");
    ergo::CacheSnapshot r;
    expect(ergo::read_cache_snapshot(snap_path(), {kPack, 3}, r, err), "snapshot reads back: " + err);
    expect(r.pack_id == kPack && r.block_bytes == ergo::kCacheBlockBytes && r.clock == s.clock && r.decay_every == 3 &&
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
    expect(!ergo::read_cache_snapshot(snap_path(), {kPack + 1, 3}, out, err) && err.find("another pack") != std::string::npos &&
               out.clock == 4242,
           "a snapshot of another pack is refused");
    ergo::CacheSnapshot other = good;
    other.block_bytes = 2 * ergo::kCacheBlockBytes;
    ergo::write_cache_snapshot(snap_path(), other, err);
    refused("block size", "a snapshot with another block size is refused");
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
    const uint32_t v2 = 2;
    forged(ergo::detail::kSnapVersionAt, &v2, sizeof v2);
    refused("version 2", "another version is refused");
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
    uint64_t key1 = 0;   // keys out of order (record 0 given record 1's larger key)
    std::memcpy(&key1, bytes.data() + rec + rsz, 8);
    forged(rec, &key1, 8);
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

/// A snapshot from a bigger cache restored into a smaller one is clamped to the smaller one's slots, hottest kept.
void test_import_clamps() {
    ergo::BlockLfu big({4, 4, 3});
    for (int s = 0; s < 3; ++s) {
        for (int b = 0; b < 10; ++b) big.hit(ergo::block_key(2, 3, b), 1.0 + b);
        big.step();
    }
    big.rebalance();
    ergo::BlockLfu small({1, 2, 3});
    small.import_state(big.export_state(), big.clock());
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

/// Pins in a snapshot are not trusted: only a block this cache pinned with pin() before the import stays pinned;
/// the snapshot's other pinned blocks are ranked and clamped like any block.
void test_snapshot_pins() {
    std::vector<ergo::BlockState> blocks;
    for (int b = 0; b < 6; ++b) blocks.push_back({ergo::block_key(4, 1, b), 1.0 + b, 1, ergo::Tier::Full, true});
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
    for (int b = 0; b < 5; ++b) s.blocks.push_back({ergo::block_key(5, 0, b), counts[b], lasts[b], ergo::Tier::Full, false});
    s.clock = 10;
    ergo::BlockLfu c({2, 0, 3});
    c.import_state(s.blocks, s.clock);
    std::vector<uint64_t> kept;
    for (const ergo::BlockState& b : c.export_state())
        if (b.tier == ergo::Tier::Full) kept.push_back(b.key);
    std::vector<uint64_t> top = ergo::preload_order(s);
    top.resize(2);
    std::sort(top.begin(), top.end());
    const std::vector<uint64_t> want = {ergo::block_key(5, 0, 1), ergo::block_key(5, 0, 2)};
    expect(kept == top && top == want, "the clamp keeps preload_order's top blocks (count, then recency, then key)");
}

/// The reload order: Full blocks first, by count then recency, then Low the same way; Disk blocks not at all.
void test_preload_order() {
    ergo::CacheSnapshot s;
    s.blocks = {{1, 5.0, 9, Tier::Low, false},  {2, 9.0, 1, Tier::Full, false}, {3, 7.0, 4, Tier::Full, false},
                {4, 50.0, 9, Tier::Disk, false}, {5, 7.0, 6, Tier::Full, false}, {6, 6.0, 2, Tier::Low, false}};
    const std::vector<uint64_t> want = {2, 5, 3, 6, 1};
    expect(ergo::preload_order(s) == want, "preload order: Full by count then recency, then Low, no Disk");
}

}  // namespace

int main() {
    test_round_trip();
    test_refusals();
    test_preload_order();
    test_import_clamps();
    test_snapshot_pins();
    test_shared_ranking();
    std::error_code ec;
    std::filesystem::remove(snap_path(), ec);
    if (g_fail) {
        std::printf("ergo_cache_snapshot_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_cache_snapshot_test: all ok\n");
    return 0;
}
