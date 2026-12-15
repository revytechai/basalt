// src/moe/warm_format.hpp - the selectable warm-tier formats of the generic MoE expert cache (Track 2823).
//
// A warm copy of an expert keeps each weight row (groups run along the row, as in MXFP4) in a smaller format, so more
// experts fit in RAM than at the pack's hot format. Any model's expert rows can use it: the format only needs the row
// as floats and a column count that is a multiple of 32. The chosen format is recorded in the pack metadata under
// kWarmFormatKey ("moe.warm_format") so the converter, the warm-file writer and the cache agree.
//
// Formats (bytes per 32 weights; MXFP4 is 17):
//   q2a-g32-fp8       2-bit asymmetric, groups of 32: FP8 E4M3 scale code + int8 zero point + 8 B of codes = 10 B
//                     (2.5 bits per weight), plus one float32 row scale. The default.
//   q2a-g32-fp8-o0.5  as q2a-g32-fp8, plus the row's largest 0.5% of weights (by magnitude) kept in FP16 in a fixed
//                     side list: ceil(cols * 0.005) slots of (uint16 column, FP16 value) and a uint16 count.
//   q3a-g32-fp8       3-bit asymmetric, groups of 32: scale code + zero + 12 B of codes = 14 B (3.5 bits per weight).
//   none              no warm tier.
// The rejected 2-bit tier (E8M0 step, 4 fixed uniform levels, "q2") is not a warm format; its name is refused.
//
// Row layout: float32 super (the largest group step of the row before clipping), then per group of 32: uint8 E4M3
// scale code c, int8 zero z, the codes q (little-endian bit order, value j at bit bits*j). The group step is
// sq = e4m3_decode(c) * super / 448 and a weight is (q - z) * sq. Quantizing tries clip factors 1.0, 0.9 ... 0.5 on the
// group's range (which always holds 0) and keeps the lowest squared error.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::moe {

enum class WarmFormat : uint8_t { None = 0, Q2aG32Fp8 = 1, Q2aG32Fp8Outliers = 2, Q3aG32Fp8 = 3 };
inline constexpr WarmFormat kDefaultWarmFormat = WarmFormat::Q2aG32Fp8;
inline constexpr const char* kWarmFormatKey = "moe.warm_format";
inline constexpr int kWarmGroup = 32;
/// Every warm format, in one place: parsing, naming and the tests walk this list.
inline constexpr WarmFormat kAllWarmFormats[] = {WarmFormat::None, WarmFormat::Q2aG32Fp8, WarmFormat::Q2aG32Fp8Outliers,
                                                 WarmFormat::Q3aG32Fp8};
inline constexpr float kE4m3Max = 448.0f;
/// Outlier share of the outlier format, per mille (the "o0.5" in its name).
inline constexpr int kOutlierPermille = 5;
/// The side list stores 16-bit columns, so the outlier format takes rows of at most this many columns.
inline constexpr int kOutlierMaxCols = 65536;
/// Bytes per 32 weights of each format (not counting the 4-byte row scale or the outlier side list), as a literal table
/// for other languages: tools/convert/warm_format.py's test reads it, and the C++ test holds warm_group_bytes and the
/// format names to it, so the copies cannot drift apart unnoticed.
struct WarmFormatBytes { const char* name; int bytes_per_32; };
inline constexpr WarmFormatBytes kWarmFormatBytes[] = {
    {"none", 0}, {"q2a-g32-fp8", 10}, {"q2a-g32-fp8-o0.5", 10}, {"q3a-g32-fp8", 14}};
/// Clip factors tried on a group's range when quantizing, in order; ties keep the earlier one.
inline constexpr float kClipFactors[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f};

inline const char* warm_format_name(WarmFormat f) {
    switch (f) {
        case WarmFormat::None: return "none";
        case WarmFormat::Q2aG32Fp8: return "q2a-g32-fp8";
        case WarmFormat::Q2aG32Fp8Outliers: return "q2a-g32-fp8-o0.5";
        case WarmFormat::Q3aG32Fp8: return "q3a-g32-fp8";
    }
    return "";
}
/// Exact, case-sensitive name match; anything else (including the rejected "q2") is refused.
inline bool parse_warm_format(const char* s, WarmFormat& out) {
    if (!s) return false;
    for (WarmFormat f : kAllWarmFormats)
        if (std::strcmp(s, warm_format_name(f)) == 0) { out = f; return true; }
    return false;
}
inline int warm_bits(WarmFormat f) { return f == WarmFormat::Q3aG32Fp8 ? 3 : (f == WarmFormat::None ? 0 : 2); }
/// Bytes of one group of 32 (scale code, zero, codes); 0 for none.
inline int warm_group_bytes(WarmFormat f) { return f == WarmFormat::None ? 0 : 2 + kWarmGroup * warm_bits(f) / 8; }
inline int warm_outlier_slots(int cols) { return (int) (((long long) cols * kOutlierPermille + 999) / 1000); }
/// Byte offset of the outlier side list (uint16 count, then slots of uint16 column + FP16 value) within a row.
inline size_t warm_side_offset(WarmFormat f, int cols) { return 4 + (size_t) (cols / kWarmGroup) * (size_t) warm_group_bytes(f); }
/// Bytes of one warm row of cols weights; 0 for none, a column count that is not a positive multiple of 32, or (outlier
/// format) more than kOutlierMaxCols columns.
inline size_t warm_row_bytes(WarmFormat f, int cols) {
    if (f == WarmFormat::None || cols <= 0 || cols % kWarmGroup != 0) return 0;
    if (f == WarmFormat::Q2aG32Fp8Outliers && cols > kOutlierMaxCols) return 0;
    size_t b = warm_side_offset(f, cols);
    if (f == WarmFormat::Q2aG32Fp8Outliers) b += 2 + (size_t) warm_outlier_slots(cols) * 4;
    return b;
}

/// FP8 E4M3 (bias 7, no infinities, 0x7F NaN): codes 0..126 are the finite non-negative values, 0x7E = 448.
inline float e4m3_decode(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    if ((c & 0x7F) == 0x7F) return NAN;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return (c & 0x80) ? -v : v;
}
/// Nearest non-negative E4M3 code to x (ties to the even code); 0 for x <= 0 or NaN, 0x7E above 448.
inline uint8_t e4m3_encode(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= kE4m3Max) return 0x7E;
    int lo = 0, hi = 126;   // largest code with decode <= x
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (e4m3_decode((uint8_t) mid) <= x) lo = mid; else hi = mid - 1; }
    if (lo == 126) return 126;
    const double dl = (double) x - e4m3_decode((uint8_t) lo), dh = (double) e4m3_decode((uint8_t) (lo + 1)) - x;
    if (dl < dh) return (uint8_t) lo;
    if (dh < dl) return (uint8_t) (lo + 1);
    return (uint8_t) ((lo & 1) == 0 ? lo : lo + 1);
}
inline uint16_t f16_bits(float x) { _Float16 h = (_Float16) x; uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline float f16_value(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }

namespace detail {
inline void put_code(uint8_t* codes, int bits, int j, int q) {
    const int bit = bits * j;
    for (int b = 0; b < bits; ++b) if ((q >> b) & 1) codes[(bit + b) / 8] |= (uint8_t) (1u << ((bit + b) % 8));
}
inline int get_code(const uint8_t* codes, int bits, int j) {
    const int bit = bits * j; int q = 0;
    for (int b = 0; b < bits; ++b) q |= ((codes[(bit + b) / 8] >> ((bit + b) % 8)) & 1) << b;
    return q;
}
// quantize one row (skip[j] marks outlier columns, left out of every range); out holds warm_row_bytes(f, cols) bytes
// the range [mn, mx] of a group (always holding 0), outlier columns left out
inline void group_range(const float* x, const uint8_t* skip, float& mn, float& mx) {
    mn = 0; mx = 0;
    for (int j = 0; j < kWarmGroup; ++j) if (!skip || !skip[j]) { mn = std::min(mn, x[j]); mx = std::max(mx, x[j]); }
}
// one clip candidate: the step code, zero and codes for range [lo, hi]; returns the squared error, or -1 when the step
// rounds to zero
struct Candidate { uint8_t code = 0; int zero = 0; int q[kWarmGroup] = {0}; };
inline double try_clip(const float* x, const uint8_t* skip, float lo, float hi, int L, float sup, Candidate& c) {
    const float s = (hi - lo) / L;
    c.code = e4m3_encode(s / sup * kE4m3Max);
    const float sq = e4m3_decode(c.code) * sup / kE4m3Max;
    if (!(sq > 0)) return -1;
    const float z = std::fmin(127.0f, std::fmax(-128.0f, std::nearbyint(-lo / sq)));
    c.zero = (int) z;
    double e = 0;
    for (int j = 0; j < kWarmGroup; ++j) {
        const float q = std::fmin((float) L, std::fmax(0.0f, std::nearbyint(x[j] / sq + z)));
        c.q[j] = (int) q;
        if (skip && skip[j]) continue;
        const float t = (q - z) * sq; const double d = (double) t - x[j]; e += d * d;
    }
    return e;
}
// false when the row's range is too large for a finite step (the row scale times 448 must stay finite), or a group's
// range is too small next to the row scale for any E4M3 step (the row then stays hot)
inline bool quant_groups(WarmFormat f, const float* x, int cols, const uint8_t* skip, uint8_t* out) {
    const int bits = warm_bits(f), L = (1 << bits) - 1, gb = warm_group_bytes(f);
    double super = 0;
    for (int g = 0; g < cols; g += kWarmGroup) {
        float mn, mx; group_range(x + g, skip ? skip + g : nullptr, mn, mx);
        super = std::max(super, ((double) mx - (double) mn) / L);
    }
    const float sup = (float) super;
    if (!std::isfinite(sup) || !std::isfinite(sup * kE4m3Max)) return false;
    std::memcpy(out, &sup, 4);
    for (int g = 0; g < cols; g += kWarmGroup) {
        uint8_t* grp = out + 4 + (size_t) (g / kWarmGroup) * gb;
        std::memset(grp, 0, (size_t) gb);
        if (!(sup > 0)) continue;
        const uint8_t* sk = skip ? skip + g : nullptr;
        float mn, mx; group_range(x + g, sk, mn, mx);
        double best = -1; Candidate keep, c;
        for (float a : kClipFactors) {
            const double e = try_clip(x + g, sk, mn * a, mx * a, L, sup, c);
            if (e >= 0 && (best < 0 || e < best)) { best = e; keep = c; }
        }
        if (best < 0 && mx > mn) return false;
        grp[0] = keep.code; grp[1] = (uint8_t) (int8_t) keep.zero;
        for (int j = 0; j < kWarmGroup; ++j) put_code(grp + 2, bits, j, keep.q[j]);
    }
    return true;
}
}  // namespace detail

/// Quantize one row of cols floats into out (warm_row_bytes(f, cols) bytes). Refuses none, a bad column count, NaN or
/// infinite input, a row whose range is too large for a finite step (or a group too small next to it for any step), and (outlier format) an outlier past FP16's range; out is then left unspecified and the caller keeps
/// the row in its hot format.
inline bool warm_quantize_row(WarmFormat f, const float* x, int cols, uint8_t* out) {
    const size_t rb = warm_row_bytes(f, cols);
    if (rb == 0 || !x || !out) return false;
    for (int j = 0; j < cols; ++j) if (!std::isfinite(x[j])) return false;
    std::memset(out, 0, rb);
    std::vector<uint8_t> skip;
    if (f == WarmFormat::Q2aG32Fp8Outliers) {
        const int k = warm_outlier_slots(cols);
        std::vector<int> idx((size_t) cols);
        for (int j = 0; j < cols; ++j) idx[(size_t) j] = j;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
            const float fa = std::fabs(x[a]), fb = std::fabs(x[b]); return fa != fb ? fa > fb : a < b; });
        skip.assign((size_t) cols, 0);
        uint8_t* side = out + warm_side_offset(f, cols);
        uint16_t n = 0;
        for (int i = 0; i < k; ++i) {
            const int j = idx[(size_t) i];
            if (x[j] == 0.0f) break;      // nothing left worth keeping
            skip[(size_t) j] = 1;
            const uint16_t col = (uint16_t) j, v = f16_bits(x[j]);
            if (!std::isfinite(f16_value(v))) return false;   // |x| > 65504 would come back as infinity
            std::memcpy(side + 2 + (size_t) n * 4, &col, 2); std::memcpy(side + 4 + (size_t) n * 4, &v, 2); ++n;
        }
        std::memcpy(side, &n, 2);
    }
    return detail::quant_groups(f, x, cols, skip.empty() ? nullptr : skip.data(), out);
}
/// Dequantize one warm row into cols floats. Refuses none, a bad column count and a damaged row (negative or
/// non-finite row scale, a negative or NaN scale code, a step that overflows, an outlier list that is too long, points
/// past the row or holds a non-finite value).
inline bool warm_dequant_row(WarmFormat f, const uint8_t* row, int cols, float* y) {
    if (warm_row_bytes(f, cols) == 0 || !row || !y) return false;
    const int bits = warm_bits(f), gb = warm_group_bytes(f);
    float sup; std::memcpy(&sup, row, 4);
    if (!std::isfinite(sup) || sup < 0 || !std::isfinite(sup * kE4m3Max)) return false;
    for (int g = 0; g < cols; g += kWarmGroup) {
        const uint8_t* grp = row + 4 + (size_t) (g / kWarmGroup) * gb;
        if (grp[0] & 0x80 || grp[0] == 0x7F) return false;
        const float sq = e4m3_decode(grp[0]) * sup / kE4m3Max;
        if (!std::isfinite(sq)) return false;
        const float z = (float) (int8_t) grp[1];
        for (int j = 0; j < kWarmGroup; ++j) y[g + j] = ((float) detail::get_code(grp + 2, bits, j) - z) * sq;
    }
    if (f == WarmFormat::Q2aG32Fp8Outliers) {
        const uint8_t* side = row + warm_side_offset(f, cols);
        uint16_t n; std::memcpy(&n, side, 2);
        if (n > warm_outlier_slots(cols)) return false;
        for (int i = 0; i < n; ++i) {
            uint16_t col, v; std::memcpy(&col, side + 2 + (size_t) i * 4, 2); std::memcpy(&v, side + 4 + (size_t) i * 4, 2);
            if (col >= cols || !std::isfinite(f16_value(v))) return false;
            y[col] = f16_value(v);
        }
    }
    return true;
}

/// Refusal and advice text for the moe.warm_format key, the same for every model.
/// "one of: 'none', 'q2a-g32-fp8', ..." built from kAllWarmFormats, so a new format shows up in every message;
/// include_none false leaves none out (where none is not an answer).
inline std::string warm_format_choices(bool include_none = true) {
    std::string s;
    for (WarmFormat f : kAllWarmFormats)
        if (include_none || f != WarmFormat::None) s += (s.empty() ? "one of: '" : ", '") + std::string(warm_format_name(f)) + "'";
    return s;
}

/// Why value is not a warm format: the retired "q2" is named as retired; anything else is echoed with the choices.
inline std::string warm_format_refusal(const std::string& value) {
    if (value == "q2")
        return "'q2' is the retired 2-bit format (it lost too much accuracy); use a current warm format (" +
               warm_format_choices() + ")";
    static const char hex[] = "0123456789abcdef";
    std::string shown;   // the value as the user can read it: control bytes and a NUL escaped as \xNN
    for (unsigned char ch : value) {
        if (ch < 0x20 || ch == 0x7f) {
            shown += "\\x";
            shown += hex[ch >> 4];
            shown += hex[ch & 15];
        } else {
            shown += (char) ch;
        }
    }
    return "'" + shown + "' is not a warm format (" + warm_format_choices() + ")";
}

}  // namespace basalt::moe
