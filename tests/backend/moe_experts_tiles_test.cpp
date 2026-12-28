// tests/backend/moe_experts_tiles_test.cpp - the fp16 expert kernel's own text (shaders/moe_experts_sizes.glsl, moe_experts_tiles.glsl) run on the host, for every matrix shape the planner may choose. No
// software driver lists 16 x 16 x 16, the GB10's, so the K = 16 branches run nowhere else before that device. What is the shader's: the decode, the shared-memory layout, every load and store address, which
// tiles are multiplied, the order of the sum, the places of the outputs. What is this file's: matrices as plain arrays, one invocation after the other, main()'s sequence of steps. So it does NOT show how a
// device lays a matrix over its lanes, barriers, races, or registers.
//   sums      all values are small whole numbers of one unit, so every sum is exact in f32 and has to be the reference's to the bit: a weight, a code or a scale left out, read twice or read from another
//             place changes it. The reference decodes the blobs by moe_experts_checks.hpp.
//   memory    every word of shared memory is written once a step and read only after that; the scales only by the subgroup that wrote them; nothing outside the arrays, and no codes past the padding;
//             every matrix load and store starts at a multiple of 16 bytes and has such a stride.
//   outputs   each (pair, row) of the job once, no other; the dispatch's workgroups cover the matrix's rows; the job's width is coded_group_max's.
#include "moe_experts_checks.hpp"
#include "vk_matrix.hpp"

#include "basalt/backend/backend.hpp"

#include <functional>
#include <memory>

namespace {

namespace mx = moe_experts_check;
namespace vd = basalt::backend::vulkan_detail;
using uint = uint32_t;

int g_bad = 0;
void need(bool ok, const char* what) {
    if (!ok && g_bad++ < 20) std::printf("FAIL %s\n", what);
}

// ---- what GLSL has and C++ has not
struct vec2 { float x, y; vec2 operator*(float s) const { return {x * s, y * s}; } };
struct vec3 { float x = 1, y = 1, z = 1; };
float uintBitsToFloat(uint v) { float f; std::memcpy(&f, &v, 4); return f; }
uint floatBitsToUint(float f) { uint v; std::memcpy(&v, &f, 4); return v; }
/// The half of an fp16-exact, normal or zero value; anything else is a fault of the kernel, which promises such weights.
uint half_of(float f) {
    if (f == 0.0f) return std::signbit(f) ? 0x8000u : 0u;
    const uint b = floatBitsToUint(f);
    const int e = (int) (b >> 23 & 255u) - 112;
    need(e >= 1 && e <= 30 && (b & 0x1FFFu) == 0, "a value that fp16 does not hold exactly");
    return (b >> 16 & 0x8000u) | (uint) e << 10 | (b >> 13 & 0x3FFu);
}
float of_half(uint h) {
    h &= 0xFFFFu;
    if ((h & 0x7FFFu) == 0) return h ? -0.0f : 0.0f;
    return uintBitsToFloat((h & 0x8000u) << 16 | ((h >> 10 & 31u) + 112u) << 23 | (h & 0x3FFu) << 13);
}
uint packHalf2x16(vec2 v) { return half_of(v.x) | half_of(v.y) << 16; }
constexpr int gl_CooperativeMatrixLayoutRowMajor = 0, gl_CooperativeMatrixLayoutColumnMajor = 1;
#define precise

/// An array of the shader that knows who wrote what: shared memory, cleared at each step.
template <class T> struct Memory {
    const char* name;
    std::vector<T> v;
    std::vector<int> writer;   ///< the subgroup, -1: not written since the last clear
    const uint* subgroup;
    Memory(const char* what, size_t n, const uint* sg) : name(what), v(n), writer(n, -1), subgroup(sg) {}
    void clear() { std::fill(writer.begin(), writer.end(), -1); }
    T get(uint i) const {
        if (i >= v.size() || writer[i] < 0) { need(false, i >= v.size() ? "a read outside shared memory" : "a read of shared memory that nobody wrote"); return T(); }
        return v[i];
    }
    void set(uint i, T x) {
        if (i >= v.size()) return need(false, "a write outside shared memory");
        need(writer[i] < 0, "a word of shared memory written twice in one step");
        v[i] = x;
        writer[i] = (int) *subgroup;
    }
    struct Ref { Memory& m; uint i; operator T() const { return m.get(i); } void operator=(T x) { m.set(i, x); } };
    Ref operator[](uint i) { return {*this, i}; }
};
template <class T> struct Buffer {   ///< a storage buffer the shader only reads
    std::vector<T> v;
    T get(uint i) const { need(i < v.size(), "a read outside a buffer"); return i < v.size() ? v[i] : T(); }
    T operator[](uint i) const { return get(i); }
};

template <uint R, uint C, bool Half> struct Matrix {
    std::vector<float> e = std::vector<float>(R * C, NAN);
    Matrix() = default;
    explicit Matrix(double all) : e(R * C, (float) all) {}
    float operator[](uint i) const { return e[i]; }
    Matrix operator+(const Matrix& o) const { Matrix r; for (uint i = 0; i < R * C; ++i) r.e[i] = e[i] + o.e[i]; return r; }
    Matrix operator*(const Matrix& o) const { Matrix r; for (uint i = 0; i < R * C; ++i) r.e[i] = e[i] * o.e[i]; return r; }
};
void aligned(uint at, uint stride) { need(at % 4 == 0 && stride % 4 == 0, "a matrix load or store that is not at 16 bytes"); }   // in words of 4 bytes
template <uint R, uint C, bool Half, class Mem> void coopMatLoad(Matrix<R, C, Half>& m, const Mem& from, uint at, uint stride, int layout) {
    aligned(at, stride);
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < C; ++c) {
            const uint outer = layout == gl_CooperativeMatrixLayoutRowMajor ? r : c, inner = layout == gl_CooperativeMatrixLayoutRowMajor ? c : r;
            if constexpr (Half) m.e[r * C + c] = of_half(from.get(at + outer * stride + inner / 2) >> (inner % 2 * 16));
            else m.e[r * C + c] = from.get(at + outer * stride + inner);
        }
}
template <uint R, uint C> void coopMatStore(const Matrix<R, C, false>& m, Memory<uint>& to, uint at, uint stride, int) {
    aligned(at, stride);
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < C; ++c) to.set(at + r * stride + c, floatBitsToUint(m.e[r * C + c]));
}
template <uint R, uint C, uint L> Matrix<R, C, false> coopMatMulAdd(const Matrix<R, L, true>& a, const Matrix<L, C, true>& b, const Matrix<R, C, false>& c) {
    Matrix<R, C, false> out = c;
    for (uint r = 0; r < R; ++r)
        for (uint l = 0; l < L; ++l)
            for (uint k = 0; k < C; ++k) out.e[r * C + k] += a.e[r * L + l] * b.e[l * C + k];
    return out;
}

struct Id { uint x = 0, y = 0; };
struct Sums { float a, b; int times = 0; };

/// The shader's text as members of a struct of the shape, and main() around it for one workgroup.
template <uint M, uint N, uint K, uint SG, uint ORDERED> struct Parts {
    static constexpr uint LANES = vd::kMatrixSubgroups * SG;   // specialization constant 3, as choose_matrix_shape makes it
    using ACC = Matrix<M, N, false>;
    using WEIGHTS = Matrix<M, K, true>;
    using CODES = Matrix<K, N, true>;
    struct { uint n_in = 0, row_bytes = 0, up_off = 0; } pc;
    Id gl_LocalInvocationID, gl_WorkGroupID;
    uint gl_SubgroupID = 0, gl_SubgroupInvocationID = 0;
    Buffer<uint> blob_words, codes;
    Buffer<float> scales;
    Memory<uint> s_w{"s_w", 4096, &gl_SubgroupID};
    Memory<float> s_d{"s_d", 512, &gl_SubgroupID};
    std::map<std::pair<uint, uint>, Sums> out;   ///< (pair, row)
    void emit(uint pair, uint row, float a, float b, vec3) {
        Sums& s = out[{pair, row}];
        s.a = a;
        s.b = b;
        ++s.times;
    }
    template <class F> void every_lane(F f) {
        for (uint i = 0; i < LANES; ++i) {
            gl_LocalInvocationID.x = i;
            gl_SubgroupID = i / SG;
            gl_SubgroupInvocationID = i % SG;
            f();
        }
    }
};
#define KERNEL(name)                                                                                    \
    template <uint M, uint N, uint K, uint SG, uint ORDERED> struct name : Parts<M, N, K, SG, ORDERED> { \
        using P = Parts<M, N, K, SG, ORDERED>;                                                          \
        using P::LANES, P::pc, P::gl_LocalInvocationID, P::gl_WorkGroupID, P::gl_SubgroupID, P::gl_SubgroupInvocationID, P::blob_words, P::codes, P::scales, P::s_w, P::s_d, P::emit, P::every_lane; \
        using ACC = typename P::ACC;                                                                    \
        using WEIGHTS = typename P::WEIGHTS;                                                            \
        using CODES = typename P::CODES;
/// main() of the shader. Each subgroup's loop runs alone, the whole workgroup staging before each of its steps; the stores of all subgroups then meet in one shared memory, as on a device.
#define WORKGROUP(second, third)                                                                         \
    void workgroup(uint x, uint blob, uint first, uint count) {                                          \
        gl_WorkGroupID.x = x;                                                                            \
        const uint n0 = x * kOutRows;                                                                    \
        std::vector<std::function<void(int)>> stores;                                                    \
        for (uint sg = 0; sg < kSubgroups; ++sg) {                                                       \
            const uint own = sg * kPairTiles * N, pair0 = first + own, zero = pc.row_bytes & 3u;         \
            const bool live = own < count, both = own + N < count;                                       \
            (void) zero;                                                                                 \
            ACCUMULATORS                                                                                 \
            for (uint k0 = 0u; k0 < pc.n_in; k0 += kStep) {                                              \
                s_w.clear();                                                                             \
                s_d.clear();                                                                             \
                every_lane([&] { stage_weights(blob, k0); stage_scales(first, count, k0); });            \
                gl_SubgroupID = sg;                                                                      \
                for (uint i = 0; i < kPairTiles * 4u * N; ++i) need(s_d.writer[sg * kPairTiles * 4u * N + i] == (int) sg, "scales of another subgroup"); \
                STEP                                                                                     \
            }                                                                                            \
            stores.push_back([=, this](int round) {                                                      \
                gl_SubgroupID = sg;                                                                      \
                if (round == 0) { STORE(0, 0) STORE(second, 1) } else { STORE(third, 0) STORE(3, 1) }    \
            });                                                                                          \
        }                                                                                                \
        for (int round = 0; round < 2; ++round) {                                                        \
            s_w.clear();                                                                                 \
            for (const auto& store : stores) store(round);                                               \
            every_lane([&] { emit_sums(first, count, n0 + (uint) round * (kOutRows / 2u), vec3()); });   \
        }                                                                                                \
    }

#define DOWN 0
KERNEL(GateUp)
#include "moe_experts_sizes.glsl"
#include "moe_experts_tiles.glsl"
    WORKGROUP(2, 1)
};
#undef DOWN
#define DOWN 1
KERNEL(Down)
#include "moe_experts_sizes.glsl"
#include "moe_experts_tiles.glsl"
    WORKGROUP(1, 2)
};
#undef DOWN

/// A blob, the codes and the scales of `pairs` pairs: weights of 0 to 6 times a block scale of 0.5, 1 or 2, codes of -15 to 15, scales of 1, 2 or 4: a sum of 2,048 is below 2^24 units of 1/4.
struct Data {
    mx::Geometry g;
    std::vector<uint8_t> blob;
    std::vector<int> code;       ///< [pair][n_in]
    std::vector<float> scale;    ///< [pair][n_in / 32]
    int n_in, n_out, pairs;
    Data(mx::Geometry geometry, bool down, int pairs_, uint32_t seed) : g(geometry), blob(g.bytes()), n_in(down ? g.n_ff : g.n_embd), n_out(down ? g.n_embd : g.n_ff), pairs(pairs_) {
        std::mt19937 rng(seed);
        for (size_t o = 0; o < g.tail(); o += 36) {
            for (size_t s = 0; s < 4; ++s) blob[o + s] = (uint8_t) ((7 + rng() % 3) << 3);
            for (size_t i = 4; i < 36; ++i) blob[o + i] = (uint8_t) rng();
        }
        code.resize((size_t) pairs * (size_t) n_in);
        for (int& c : code) c = (int) (rng() % 31) - 15;
        scale.resize((size_t) pairs * (size_t) n_in / 32);
        for (float& s : scale) s = (float) (1u << rng() % 3);
    }
    double sum(int mat, int row, int pair) const {
        const uint8_t* w = blob.data() + g.at(mat) + (size_t) row * (mat == 2 ? g.d_row() : g.gu_row());
        double s = 0;
        for (int i = 0; i < n_in; ++i) s += mx::weight(w, i) * code[(size_t) pair * (size_t) n_in + (size_t) i] * (double) scale[(size_t) pair * (size_t) n_in / 32 + (size_t) i / 32];
        return s;
    }
};

// the kernel of a job: the blob, the sizes of the op, and the check that the op and the shader agree
template <class Kernel> uint prepare_kernel(Kernel& k, const Data& d, bool down, uint M, uint width, uint& groups_x) {
    k.blob_words.v.resize(d.blob.size() / 4);
    std::memcpy(k.blob_words.v.data(), d.blob.data(), d.blob.size());
    k.pc.n_in = (uint) d.n_in;
    k.pc.row_bytes = (uint) (down ? d.g.d_row() : d.g.gu_row());
    k.pc.up_off = (uint) (down ? d.g.at(2) : d.g.at(1));
    const uint out_rows = M * (down ? vd::kMatrixRowTiles : vd::kMatrixRowTiles / 2);
    groups_x = (uint) d.n_out / out_rows;   // coded_rows (vk_ops_moe_coded.cpp)
    need(k.kGroupPairs == width && k.kSubgroups == vd::kMatrixSubgroups && k.kOutRows == out_rows && out_rows * groups_x == (uint) d.n_out, "the sizes of the op and of the shader");
    return out_rows;
}

// the codes and the scales of a job: the codes of the held cells, the scales of their blocks
template <class Kernel> void fill_codes(Kernel& k, const Data& d, size_t held) {
    k.codes.v.assign((held + (size_t) basalt::backend::kMoeCodePadRows * (size_t) d.n_in) / 2, 0x7E007E00u);
    for (size_t i = 0; i < held; ++i) k.codes.v[i / 2] = i % 2 ? (k.codes.v[i / 2] & 0xFFFFu) | half_of((float) d.code[i]) << 16 : half_of((float) d.code[i]);
    k.scales.v.assign(d.scale.begin(), d.scale.begin() + (ptrdiff_t) (held / 32));
}

// one job at one group: the workgroup's outputs, and the reference's sums
template <class Kernel> int run_one_job(Kernel& k, const Data& d, bool down, uint first, uint count, uint x, uint out_rows) {
    k.out.clear();
    k.workgroup(x, 0u, first, count);
    need(k.out.size() == (size_t) count * out_rows, "the outputs are not the job's");
    int sums = 0;
    for (const auto& [at, got] : k.out) {
        const auto [pair, row] = at;
        const bool mine = pair >= first && pair < first + count && row >= x * out_rows && row < (x + 1) * out_rows;
        need(mine && got.times == 1, "an output of another job or row, or one written twice");
        if (!mine) continue;
        need((double) got.a == d.sum(down ? 2 : 0, (int) row, (int) pair) && (down || (double) got.b == d.sum(1, (int) row, (int) pair)), "a sum is not the reference's");
        sums += down ? 1 : 2;
    }
    return sums;
}

template <class Kernel> int run_jobs(const Data& d, bool down, uint M, uint width) {
    auto k = std::make_unique<Kernel>();
    uint groups_x = 0;
    const uint out_rows = prepare_kernel(*k, d, down, M, width, groups_x);
    int sums = 0;
    for (const uint first : {0u, 5u})
        for (const uint count : {1u, width / 8 - 1, width / 8, width / 8 + 1, width / 2, width / 2 + 3, width - 1, width}) {
            const size_t held = (first + count) * (size_t) d.n_in;   // the job is the last of its buffers: behind it the padding only
            fill_codes(*k, d, held);
            for (const uint x : {0u, groups_x / 2, groups_x - 1}) sums += run_one_job(*k, d, down, first, count, x, out_rows);
        }
    return sums;
}

template <uint M, uint N, uint K, uint SG, uint ORDERED = 0> void shape(mx::Geometry g) {
    const uint width = vd::kMatrixSubgroups * vd::kMatrixPairTiles * N;   // VulkanDevice::coded_group_max
    const int before = g_bad;
    int sums = 0;
    for (const bool down : {false, true}) {
        const Data d(g, down, (int) width + 5, 7u + M + N + K);
        sums += down ? run_jobs<Down<M, N, K, SG, ORDERED>>(d, down, M, width) : run_jobs<GateUp<M, N, K, SG, ORDERED>>(d, down, M, width);
    }
    std::printf("%s %u x %u x %u, subgroups of %u, order %s, %d x %d: %d sums, jobs of 1 to %u pairs\n", g_bad == before ? "ok  " : "FAIL", M, N, K, SG, ORDERED ? "forced" : "free", g.n_embd, g.n_ff, sums, width);
}

}  // namespace

int main() {
    shape<16, 16, 16, 32>({2048, 512});   // the GB10's, with Qwen4-35B-A3B's experts
    shape<16, 16, 16, 32, 1>({512, 512});
    shape<16, 16, 16, 16>({512, 512});
    shape<16, 8, 16, 32>({512, 512});
    shape<16, 16, 8, 32>({512, 512});
    shape<16, 8, 8, 32>({512, 512});
    shape<8, 16, 16, 32>({512, 512});
    shape<8, 8, 8, 8>({512, 512});        // lavapipe's
    std::printf("moe_experts_tiles_test: %s (%d faults)\n", g_bad == 0 ? "PASS" : "FAILED", g_bad);
    return g_bad != 0;
}
