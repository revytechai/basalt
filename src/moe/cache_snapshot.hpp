// src/moe/cache_snapshot.hpp - the shared MoE warm restart: the expert cache's resident set saved beside the pack.
// Every tracked block's key, aged count, last use, tier and pin, the cache clock and decay setting, the pack's id and
// the fixed block size, ending in a checksum.  Written to a uniquely named temp file, synced and renamed over the old
// one, so a process crash mid-write leaves the previous snapshot whole; after a power loss a damaged file fails its
// checksum and the cache starts cold.  On start a snapshot that matches the pack restores the counts and gives the
// blocks to reload hottest first; one that doesn't match or is damaged is refused with a reason and the cache starts
// cold.  Little-endian fields, as on every target (aarch64, x86-64).  Header-only.
//
// The file format is the model's own (SnapshotFormat: the eight magic bytes and the version) and the block size is
// the model's too: both are parameters here, not constants.
#pragma once

#include "moe/block_cache.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace basalt::moe {

/// The snapshot file's format: the eight magic bytes it starts with and the format's version.  Each model states
/// its own, so one model's snapshot is never read as another's.
struct SnapshotFormat {
    static constexpr size_t kMagicBytes = 8;
    char magic[kMagicBytes] = {};
    uint32_t version = 0;
};

/// The largest snapshot read: about 10 million block records, far past any resident set, so a huge file or a link
/// to an endless one is refused before it is read.
inline constexpr uint64_t kMaxSnapshotBytes = 256ull << 20;

struct CacheSnapshot {
    uint64_t pack_id = 0;                    // the pack it was taken on (a hash of its metadata and experts section)
    uint64_t block_bytes = 0;                // the fixed block size it was taken with (the model's)
    uint64_t clock = 0;                      // the cache clock: the aging state
    uint32_t decay_every = 0;                // the decay setting it aged under (the clock only means something there)
    std::vector<SnapshotBlock> blocks;       // persisted state only: a snapshot has no pins (they come from code)
};

/// What a snapshot must have been taken under to be used: this pack, this cache's decay setting and the block size
/// it was taken with.  A block size of 0 is no block size: the model's own layer fills in its own.
struct SnapshotMatch {
    uint64_t pack_id = 0;
    uint32_t decay_every = 0;
    uint64_t block_bytes = 0;
};

namespace detail {

inline uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

template <class T>
void put(std::vector<uint8_t>& out, T v) {
    const size_t at = out.size();
    out.resize(at + sizeof v);
    std::memcpy(out.data() + at, &v, sizeof v);
}

template <class T>
bool take(const std::vector<uint8_t>& in, size_t& at, T& v) {
    if (in.size() - at < sizeof v) return false;
    std::memcpy(&v, in.data() + at, sizeof v);
    at += sizeof v;
    return true;
}

/// Bytes of the header (magic, version, pack id, block bytes, clock, decay, count) and of one block record, from the
/// field types the writer puts and the reader takes.
inline constexpr size_t kSnapHeaderBytes = SnapshotFormat::kMagicBytes + sizeof(uint32_t) + sizeof CacheSnapshot::pack_id +
                                           sizeof CacheSnapshot::block_bytes + sizeof CacheSnapshot::clock +
                                           sizeof CacheSnapshot::decay_every + sizeof(uint64_t);
inline constexpr size_t kSnapSumBytes = sizeof(uint64_t);   // the FNV-1a64 trailer
/// Named offsets (the tests forge at them): the version after the magic, the block count ending the header, and a
/// record's count, last use and tier.
inline constexpr size_t kSnapVersionAt = SnapshotFormat::kMagicBytes;
inline constexpr size_t kSnapCountAt = sizeof SnapshotBlock::key;                       // in a record
inline constexpr size_t kSnapLastAt = kSnapCountAt + sizeof SnapshotBlock::count;      // in a record
inline constexpr size_t kSnapTierAt = kSnapLastAt + sizeof SnapshotBlock::last;        // in a record
inline constexpr size_t kSnapNAt = kSnapHeaderBytes - sizeof(uint64_t);
inline constexpr size_t kSnapBlockBytes =
    sizeof SnapshotBlock::key + sizeof SnapshotBlock::count + sizeof SnapshotBlock::last + sizeof(uint8_t);
static_assert(kSnapBlockBytes == kSnapTierAt + 1, "a record ends with its tier byte");
/// Never called: compiling it is the check.  SnapshotBlock has exactly the four fields encode and take_records write
/// and read, so a fifth field fails the build here ("only 4 names provided for structured binding"): carry it in
/// the record, encode, take_records and the tests' same() (test_round_trip checks every field with distinct values).
inline void check_snapshot_block_arity() {
    [[maybe_unused]] const auto [key, count, last, tier] = SnapshotBlock{};
}

/// The snapshot's bytes, its checksum last.
inline std::vector<uint8_t> encode(const CacheSnapshot& snap, const SnapshotFormat& fmt) {
    std::vector<uint8_t> b(fmt.magic, fmt.magic + SnapshotFormat::kMagicBytes);
    put(b, fmt.version);
    put(b, snap.pack_id);
    put(b, snap.block_bytes);
    put(b, snap.clock);
    put(b, snap.decay_every);
    put(b, (uint64_t) snap.blocks.size());
    for (const SnapshotBlock& s : snap.blocks) {
        put(b, s.key);
        put(b, s.count);
        put(b, s.last);
        put(b, (uint8_t) s.tier);
    }
    put(b, fnv1a64(b.data(), b.size()));
    return b;
}

/// The whole file at path when it is a regular file of at most kMaxSnapshotBytes; false with err otherwise.  The
/// read itself stops at the cap too, so a file swapped or grown after the size check is still refused.
inline bool read_bounded(const std::string& path, std::vector<uint8_t>& b, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        err = "cache snapshot: no file " + path;
        return false;
    }
    const uint64_t size = std::filesystem::is_regular_file(path, ec) ? std::filesystem::file_size(path, ec) : UINT64_MAX;
    if (ec || size > kMaxSnapshotBytes) {
        err = "cache snapshot: not a regular file of at most " + std::to_string(kMaxSnapshotBytes) + " bytes";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        err = "cache snapshot: cannot open " + path;
        return false;
    }
    b.resize((size_t) size + 1);   // the file's size plus one byte that shows a file grown after the check
    f.read(reinterpret_cast<char*>(b.data()), (std::streamsize) b.size());
    b.resize((size_t) f.gcount());
    if (b.size() > size) {
        err = "cache snapshot: the file grew while read (at most " + std::to_string(kMaxSnapshotBytes) + " bytes)";
        return false;
    }
    return true;
}

/// True when a temp file is older than kStaleTempAge: a writer that old is gone, a live one is not swept.
inline constexpr auto kStaleTempAge = std::chrono::minutes(10);
inline bool stale(const std::filesystem::path& p) {
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(p, ec);
    return !ec && std::filesystem::file_time_type::clock::now() - t > kStaleTempAge;
}

/// Removes temp files a killed writer left beside path (path + ".tmp.*", older than kStaleTempAge).
inline void sweep_temps(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    const std::string stem = p.filename().string() + ".tmp.";
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator();
         it.increment(ec))
        if (it->path().filename().string().rfind(stem, 0) == 0 && stale(it->path())) std::filesystem::remove(it->path(), ec);
}

/// The records after the header: each well formed, keys strictly ascending (the writer's order, so no duplicate),
/// none used after the snapshot's clock.
inline bool take_records(const std::vector<uint8_t>& b, size_t at, CacheSnapshot& s, std::string& err) {
    uint64_t prev = 0;
    for (size_t i = 0; i < s.blocks.size(); ++i) {
        SnapshotBlock& r = s.blocks[i];
        uint8_t tier = 0;
        const bool read_all = take(b, at, r.key) && take(b, at, r.count) && take(b, at, r.last) && take(b, at, tier);
        if (!read_all) {
            err = "cache snapshot: a record runs past the file (" + std::to_string(i) + ")";
            return false;
        }
        const bool shape = tier <= (uint8_t) Tier::Full && std::isfinite(r.count) && r.count >= 0.0;
        const bool place = r.key != kNoBlockKey && (i == 0 || r.key > prev) && r.last <= s.clock;
        if (!shape || !place) {
            err = "cache snapshot: a bad block record (" + std::to_string(i) + ")";
            return false;
        }
        prev = r.key;
        r.tier = (Tier) tier;
    }
    return true;
}

}  // namespace detail

/// Writes snap to path through a uniquely named temp file beside it (path + ".tmp." + random hex; ones a killed
/// writer left are swept first), synced and renamed into place (platform::rename_replace); false with err, the temp file removed and the old snapshot left in
/// place, when the write, sync or rename fails.
inline bool write_cache_snapshot(const std::string& path, const CacheSnapshot& snap, const SnapshotFormat& fmt,
                                 std::string& err) {
    if (!snap.block_bytes) {
        err = "cache snapshot: internal error, the snapshot has no block size; not written, the old snapshot is kept";
        return false;
    }
    const std::vector<uint8_t> b = detail::encode(snap, fmt);
    detail::sweep_temps(path);
    std::random_device rd;
    char suffix[24];
    std::snprintf(suffix, sizeof suffix, ".tmp.%08x%08x", rd(), rd());
    const std::string tmp = path + suffix;
    const int fd = platform::open_write_utf8(tmp);
    if (fd < 0) {
        err = "cache snapshot: open " + tmp;
        return false;
    }
    const bool written = platform::pwrite_all(fd, b.data(), b.size(), 0) && platform::sync_fd(fd);
    platform::close_fd(fd);
    if (!written || !platform::rename_replace(tmp, path)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        err = std::string("cache snapshot: ") + (written ? "rename " : "write ") + tmp;
        return false;
    }
    return true;
}

/// Reads the snapshot at path for want (this pack, this decay setting, this block size); false with err naming the
/// reason (missing, too large or not a file, truncated, bad magic or version, checksum, another pack, another decay
/// setting, another block size, a count or record that does not add up), snap untouched, so the caller starts cold.
inline bool read_cache_snapshot(const std::string& path, const SnapshotMatch& want, const SnapshotFormat& fmt,
                                CacheSnapshot& snap, std::string& err) {
    if (!want.block_bytes) {
        err = "cache snapshot: internal error, caller gave no block size; starting cold";
        return false;
    }
    std::vector<uint8_t> b;
    if (!detail::read_bounded(path, b, err)) return false;
    if (b.size() < detail::kSnapHeaderBytes + detail::kSnapSumBytes) {
        err = "cache snapshot: truncated";
        return false;
    }
    if (std::memcmp(b.data(), fmt.magic, SnapshotFormat::kMagicBytes) != 0) {
        err = "cache snapshot: bad magic";
        return false;
    }
    uint64_t sum = 0;
    std::memcpy(&sum, b.data() + b.size() - detail::kSnapSumBytes, detail::kSnapSumBytes);
    if (sum != detail::fnv1a64(b.data(), b.size() - detail::kSnapSumBytes)) {
        err = "cache snapshot: checksum mismatch (damaged or truncated)";
        return false;
    }
    CacheSnapshot s;
    size_t at = SnapshotFormat::kMagicBytes;
    uint32_t version = 0;
    uint64_t n = 0;
    detail::take(b, at, version);
    detail::take(b, at, s.pack_id);
    detail::take(b, at, s.block_bytes);
    detail::take(b, at, s.clock);
    detail::take(b, at, s.decay_every);
    detail::take(b, at, n);
    if (version != fmt.version) {
        err = "cache snapshot: version " + std::to_string(version);
        return false;
    }
    if (s.pack_id != want.pack_id) {
        err = "cache snapshot: taken on another pack";
        return false;
    }
    if (s.decay_every != want.decay_every) {
        err = "cache snapshot: decay setting " + std::to_string(s.decay_every) + ", not " + std::to_string(want.decay_every);
        return false;
    }
    if (s.block_bytes != want.block_bytes) {
        err = "cache snapshot: block size " + std::to_string(s.block_bytes) + ", not " + std::to_string(want.block_bytes);
        return false;
    }
    if (n != (b.size() - detail::kSnapSumBytes - detail::kSnapHeaderBytes) / detail::kSnapBlockBytes ||
        (b.size() - detail::kSnapSumBytes - detail::kSnapHeaderBytes) % detail::kSnapBlockBytes != 0) {
        err = "cache snapshot: block count does not match the file";
        return false;
    }
    s.blocks.resize((size_t) n);
    if (!detail::take_records(b, at, s, err)) return false;
    snap = std::move(s);
    return true;
}

/// The blocks to reload after import_state, hottest first: taken from the restored cache, so only what it kept
/// resident under its own slots (never a block the clamp moved to disk; import_state makes every pinned block Full),
/// plus any block pinned since, still on Disk until the next rebalance; Full before Low, then by hotter().  Pinned
/// blocks are listed first (a caller that already holds one skips it: an extra load fails safe, a missing one would not).
inline std::vector<uint64_t> preload_order(const BlockLfu& cache) {
    std::vector<BlockState> r;
    for (const BlockState& b : cache.export_state())
        if (b.pinned || b.tier != Tier::Disk) r.push_back(b);   // pinned: always loaded; else resident only
    std::sort(r.begin(), r.end(), [](const BlockState& x, const BlockState& y) {
        if (x.pinned != y.pinned) return x.pinned;
        if (x.tier != y.tier) return x.tier > y.tier;
        return hotter(x, y);
    });
    std::vector<uint64_t> keys;
    keys.reserve(r.size());
    for (const BlockState& x : r) keys.push_back(x.key);
    return keys;
}

/// The snapshot of cache taken on pack pack_id with blocks of block_bytes: what a clean shutdown writes.  The clock
/// and the decay setting come from the cache itself, so they cannot disagree.
inline CacheSnapshot take_snapshot(const BlockLfu& cache, uint64_t pack_id, uint64_t block_bytes) {
    CacheSnapshot s;
    s.pack_id = pack_id;
    s.block_bytes = block_bytes;
    s.clock = cache.clock();
    s.decay_every = cache.decay_every();
    s.blocks = cache.snapshot_blocks();
    return s;
}

/// The warm-restart entry point a startup calls after pinning its core blocks: reads the snapshot at path taken on
/// pack pack_id under this cache's decay setting and block_bytes, imports it into cache and sets reload to the blocks
/// to load, hottest first (preload_order).  False with err when there is no usable snapshot: cache untouched (it
/// starts cold) and reload empty.
inline bool restore_cache_snapshot(const std::string& path, uint64_t pack_id, BlockLfu& cache,
                                   std::vector<uint64_t>& reload, const SnapshotFormat& fmt, uint64_t block_bytes,
                                   std::string& err) {
    reload.clear();
    CacheSnapshot snap;
    if (!read_cache_snapshot(path, {pack_id, cache.decay_every(), block_bytes}, fmt, snap, err)) return false;
    const auto outside = std::count_if(snap.blocks.begin(), snap.blocks.end(),
                                       [&cache](const SnapshotBlock& b) { return !cache.holds(b.key); });
    if (outside) {   // taken under another expert layout: none of it is trusted, the cache starts cold
        err = "cache snapshot: " + std::to_string(outside) + " record(s) lie outside this model's expert layout; starting cold";
        return false;
    }
    cache.import_state(snap.blocks, snap.clock);
    reload = preload_order(cache);
    return true;
}

}  // namespace basalt::moe
