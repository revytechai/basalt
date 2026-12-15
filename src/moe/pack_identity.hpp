// src/moe/pack_identity.hpp - the source-pack identity (2823), the same for every MoE model.
//
// A warm copy or a warm-restart snapshot is only good for the exact model files it was made from: a model update
// can keep every name and shape and change every weight.  So both carry an identity of the source pack:
//
//     SHA-256( "basalt-pack-identity v1\n"
//              for each section, sorted by name: u32 name length, name bytes, its 32-byte SHA-256 digest
//              u64 pack bytes (every part), u64 cache block bytes, u32 warm format name length, the name )
//
// The section digests are the ones the converter records in the pack's section table (model_format.hpp), so the
// identity costs no read of the weights.  A pack name or pack id alone is not enough.  Integers are little-endian.
// A pack with a section whose digest is not recorded (all zero) has no identity, and nothing is warmed from it.
// The identity is only as true as the section table: the converter writes each digest from the bytes it writes, and
// nothing here re-reads the weights (a pack edited in place without its table is not caught; re-convert instead).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::moe {

using PackIdentity = std::array<uint8_t, 32>;

/// True for the all-zero identity: no identity (a pack without recorded digests, or an old file).
inline bool is_unset(const PackIdentity& id) {
    return std::all_of(id.begin(), id.end(), [](uint8_t b) { return b == 0; });
}

/// SHA-256 (FIPS 180-4), streamed: update with any pieces, then finish once.
class Sha256 {
public:
    void update(const uint8_t* p, size_t n) {
        bytes_ += n;
        while (n) {
            const size_t take = std::min(n, sizeof buf_ - used_);
            std::memcpy(buf_ + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ == sizeof buf_) {
                block(buf_);
                used_ = 0;
            }
        }
    }
    PackIdentity finish() {
        const uint64_t bits = bytes_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        update(len, 8);
        PackIdentity out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[(size_t) (4 * i + j)] = (uint8_t) (h_[i] >> (24 - 8 * j));
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* b) {
        static constexpr uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t) b[4 * i] << 24 | (uint32_t) b[4 * i + 1] << 16 | (uint32_t) b[4 * i + 2] << 8 | b[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = bb;
            bb = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += bb;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf_[64] = {};
    size_t used_ = 0;
    uint64_t bytes_ = 0;
};

/// SHA-256 of n bytes at p.
inline PackIdentity sha256(const uint8_t* p, size_t n) {
    Sha256 h;
    h.update(p, n);
    return h.finish();
}

/// One section of a pack as its table records it: the name and the SHA-256 of its bytes.
struct SectionDigest {
    std::string name;
    std::array<uint8_t, 32> sha256{};
};

namespace detail {
inline void put_le(Sha256& h, uint64_t v, int bytes) {
    uint8_t b[8];
    for (int i = 0; i < bytes; ++i) b[i] = (uint8_t) (v >> (8 * i));
    h.update(b, (size_t) bytes);
}
}  // namespace detail

/// The identity of the pack whose sections are sections (any order), of pack_bytes bytes over all its parts, used
/// with cache blocks of block_bytes and the warm format named warm_format.  False, with out all zero and err naming
/// why, for no sections, a section named twice or a section with no recorded digest: such a pack has no identity.
inline bool pack_identity(std::vector<SectionDigest> sections, uint64_t pack_bytes, uint64_t block_bytes,
                          const std::string& warm_format, PackIdentity& out, std::string& err) {
    out.fill(0);
    if (sections.empty()) {
        err = "pack identity: the pack has no sections";
        return false;
    }
    std::sort(sections.begin(), sections.end(),
              [](const SectionDigest& a, const SectionDigest& b) { return a.name < b.name; });
    for (size_t i = 0; i < sections.size(); ++i) {
        if (i && sections[i].name == sections[i - 1].name) {
            err = "pack identity: section '" + sections[i].name + "' is listed twice";
            return false;
        }
        if (is_unset(sections[i].sha256)) {
            err = "pack identity: section '" + sections[i].name + "' has no recorded SHA-256 (re-convert the pack)";
            return false;
        }
    }
    Sha256 h;
    const std::string magic = "basalt-pack-identity v1\n";
    h.update(reinterpret_cast<const uint8_t*>(magic.data()), magic.size());
    for (const SectionDigest& s : sections) {
        detail::put_le(h, s.name.size(), 4);
        h.update(reinterpret_cast<const uint8_t*>(s.name.data()), s.name.size());
        h.update(s.sha256.data(), s.sha256.size());
    }
    detail::put_le(h, pack_bytes, 8);
    detail::put_le(h, block_bytes, 8);
    detail::put_le(h, warm_format.size(), 4);
    h.update(reinterpret_cast<const uint8_t*>(warm_format.data()), warm_format.size());
    out = h.finish();
    return true;
}

/// The identity as 64 lowercase hex digits.
inline std::string identity_hex(const PackIdentity& id) {
    static const char hex[] = "0123456789abcdef";
    std::string s;
    for (uint8_t b : id) {
        s += hex[b >> 4];
        s += hex[b & 15];
    }
    return s;
}

}  // namespace basalt::moe
