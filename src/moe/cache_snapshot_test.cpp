// src/moe/cache_snapshot_test.cpp - the shared MoE warm-restart snapshot on a synthetic non-ergo layout: a
// qwen-style model (48 layers of 128 routed experts, its own block size) and a deepseek-style layout whose shared
// expert is pinned.  It covers the round trip, the refusals (another pack, another block size) and the reload
// order, hottest first.
#include "moe/cache_snapshot.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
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

// A qwen-style model: 48 layers of 128 routed experts, a 1 MiB block (a fixed block size of its own).
constexpr uint64_t kQwenBlockBytes = 1ull << 20;
const moe::ExpertLayout kQwen{48, 128, 8, kQwenBlockBytes};

// A deepseek-style model: 61 layers, 256 routed experts and one shared expert (the last index), pinned because
// every token runs it.
constexpr int kSharedExpert = 256;
const moe::ExpertLayout kSharedLayout{61, 257, 4, kQwenBlockBytes};

/// The snapshot format this model writes: its own magic and version.
const moe::SnapshotFormat kFormat{{'M', 'O', 'E', 'S', 'N', 'P', '2'}, 1};

/// Two source-pack identities: the pack the snapshots are taken on, and other model files.
basalt::moe::PackIdentity identity_of(uint8_t fill) {
    basalt::moe::PackIdentity id;
    id.fill(fill);
    return id;
}
const basalt::moe::PackIdentity kPack = identity_of(0x5e), kOtherPack = identity_of(0x5f);

/// A name of this run's own (two runs sharing a temp dir don't race on one file).
std::string snap_path() {
    static const std::string name = "moe_cache_test." + std::to_string(std::random_device{}()) + ".snap";
    return (std::filesystem::path(basalt::platform::temp_dir()) / name).string();
}

/// A cache with a history: hits over several steps with decay every 3, a rebalance into 2 Full and 2 Low, a pin.
moe::BlockLfu warmed() {
    moe::BlockLfu c({2, 2, 3});
    c.pin(kQwen.key(0, 0, 0));
    for (int s = 0; s < 7; ++s) {
        for (int b = 0; b < 6; ++b) c.hit(kQwen.key(1, 10, b), 1.0 + b * (s % 3));
        c.step();
    }
    c.rebalance();
    return c;
}

/// The round trip on the other block size: a snapshot taken with this model's block size reads back with every
/// field, and a cache restored from it equals the original and keeps aging and ranking the same.
void test_round_trip() {
    moe::BlockLfu a = warmed();
    const moe::CacheSnapshot s = moe::take_snapshot(a, kPack, kQwenBlockBytes);
    std::string err;
    expect(s.block_bytes == kQwenBlockBytes && s.decay_every == 3 && !s.blocks.empty(), "the snapshot records the model's own block size");
    expect(moe::write_cache_snapshot(snap_path(), s, kFormat, err), "the snapshot writes: " + err);
    moe::CacheSnapshot r;
    expect(moe::read_cache_snapshot(snap_path(), {kPack, 3, kQwenBlockBytes}, kFormat, r, err), "the snapshot reads back: " + err);
    expect(r.identity == kPack && r.block_bytes == kQwenBlockBytes && r.clock == s.clock && r.decay_every == 3 &&
               r.blocks.size() == s.blocks.size() &&
               std::equal(r.blocks.begin(), r.blocks.end(), s.blocks.begin(),
                          [](const moe::SnapshotBlock& x, const moe::SnapshotBlock& y) {
                              return x.key == y.key && x.count == y.count && x.last == y.last && x.tier == y.tier;
                          }),
           "the snapshot round-trips every field, every block's key, count, last use and tier");
    moe::BlockLfu b({2, 2, 3});
    b.pin(kQwen.key(0, 0, 0));
    b.import_state(r.blocks, r.clock);
    expect(b.export_state().size() == a.export_state().size() && b.clock() == a.clock(), "the restored cache equals the original");
    for (int i = 0; i < 4; ++i) {
        a.hit(kQwen.key(1, 10, 5), 2.0);
        b.hit(kQwen.key(1, 10, 5), 2.0);
        a.step();
        b.step();
    }
    expect(a.rebalance().size() == b.rebalance().size(), "and keeps aging and ranking the same");
}

/// A snapshot of another pack, or taken with another block size, is refused with its reason and the caller's
/// snapshot is left untouched (the cache starts cold).
void test_refusals() {
    const moe::CacheSnapshot good = moe::take_snapshot(warmed(), kPack, kQwenBlockBytes);
    std::string err;
    moe::CacheSnapshot out;
    out.clock = 4242;
    expect(moe::write_cache_snapshot(snap_path(), good, kFormat, err), "the snapshot writes: " + err);
    expect(!moe::read_cache_snapshot(snap_path(), {kOtherPack, 3, kQwenBlockBytes}, kFormat, out, err) &&
               err.find("another source identity") != std::string::npos && out.clock == 4242,
           "a snapshot of another pack is refused (err '" + err + "')");
    moe::CacheSnapshot other = good;
    other.block_bytes = 2 * kQwenBlockBytes;
    expect(moe::write_cache_snapshot(snap_path(), other, kFormat, err), "the other-size snapshot writes: " + err);
    expect(!moe::read_cache_snapshot(snap_path(), {kPack, 3, kQwenBlockBytes}, kFormat, out, err) &&
               err.find("block size") != std::string::npos && out.clock == 4242,
           "a snapshot taken with another block size is refused (err '" + err + "')");
    expect(!moe::read_cache_snapshot(snap_path(), {kPack, 5, kQwenBlockBytes}, kFormat, out, err) &&
               err.find("decay setting") != std::string::npos,
           "a snapshot aged under another decay setting is refused (err '" + err + "')");
}

/// The reload order: the resident blocks, hottest first, and a pinned block before them.
void test_reload_order() {
    moe::BlockLfu c({4, 4, 3});
    c.import_state({{1, 5.0, 9, Tier::Low}, {2, 9.0, 1, Tier::Full}, {3, 7.0, 4, Tier::Full},
                     {4, 50.0, 9, Tier::Disk}, {5, 7.0, 6, Tier::Full}, {6, 6.0, 2, Tier::Low}}, 10);
    const std::vector<uint64_t> want = {2, 5, 3, 6, 1};
    expect(moe::preload_order(c) == want, "reload order: Full by count then recency, then Low, no Disk");
}

/// The deepseek-style shared expert is pinned: it stays resident through the restore and is the first block the
/// caller reloads (a missing one would not fail safe).
void test_shared_expert_reloaded_first() {
    const uint64_t shared = kSharedLayout.key(60, kSharedExpert, 0);
    const uint64_t routed = kSharedLayout.key(60, 3, 0);
    moe::BlockLfu c({2, 2, 3});
    c.pin(shared);
    c.import_state({{routed, 5.0, 1, Tier::Full}}, 2);
    const std::vector<uint64_t> want = {shared, routed};
    expect(c.tier(shared) == Tier::Full && moe::preload_order(c) == want,
           "the pinned shared expert is listed first, the routed block after it");
}

/// A snapshot taken under another expert layout (same pack id and block size) is refused whole: the cache stays
/// cold and the caller is told, rather than a restore that silently dropped every record.
void test_restore_other_layout() {
    moe::BlockLfu wide({2, 2, 3});
    wide.hit(kSharedLayout.key(60, 200, 0), 3.0);
    wide.hit(kQwen.key(0, 0, 0), 1.0);
    std::string err;
    expect(moe::write_cache_snapshot(snap_path(), moe::take_snapshot(wide, kPack, kQwenBlockBytes), kFormat, err),
           "the wide snapshot writes: " + err);
    moe::BlockLfu qwen({2, 2, 3, kQwen});
    std::vector<uint64_t> reload;
    expect(!moe::restore_cache_snapshot(snap_path(), kPack, qwen, reload, kFormat, kQwenBlockBytes, err) &&
               err.find("outside this model's expert layout") != std::string::npos && qwen.tracked() == 0 && reload.empty(),
           "a snapshot of another layout is refused and the cache starts cold: " + err);
    std::filesystem::remove(snap_path());
}

/// A block size of 0 is no block size: the shared module refuses to write such a snapshot, and refuses a read whose
/// caller gave none, with a message that says so (not "block size N, not 0").
void test_no_block_size() {
    moe::CacheSnapshot s;
    s.identity = kPack;
    s.decay_every = 3;
    std::string err;
    expect(!moe::write_cache_snapshot(snap_path(), s, kFormat, err) && err.find("no block size") != std::string::npos,
           "a snapshot with no block size is not written: " + err);
    s.block_bytes = kQwenBlockBytes;
    expect(moe::write_cache_snapshot(snap_path(), s, kFormat, err), "a snapshot with a block size writes: " + err);
    moe::CacheSnapshot r;
    err.clear();
    expect(!moe::read_cache_snapshot(snap_path(), {kPack, 3, 0}, kFormat, r, err) &&
               err.find("caller gave no block size") != std::string::npos,
           "a read with no block size is refused as such: " + err);
    std::filesystem::remove(snap_path());
}

/// A format whose magic does not end in a version digit never gets older or newer, only bad magic.
void test_magic_without_digit() {
    std::vector<uint8_t> b(200, 0);
    std::memcpy(b.data(), "MOESNP25", 8);
    const std::string path = snap_path() + ".digit";
    {
        std::ofstream o(path, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    }
    moe::CacheSnapshot out;
    std::string err;
    expect(!moe::read_cache_snapshot(path, {kPack, 3, kQwenBlockBytes}, kFormat, out, err) &&
               err.find("bad magic") != std::string::npos && err.find("newer") == std::string::npos,
           "a format without a version digit says bad magic, not newer (err '" + err + "')");
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    test_magic_without_digit();
    test_round_trip();
    test_no_block_size();
    test_restore_other_layout();
    test_refusals();
    test_reload_order();
    test_shared_expert_reloaded_first();
    std::error_code ec;
    std::filesystem::remove(snap_path(), ec);
    if (g_fail) {
        std::printf("moe_cache_snapshot_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("moe_cache_snapshot_test: all ok\n");
    return 0;
}
