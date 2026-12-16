// src/models/ergo/kernels/ops.cu - Amazon Ergo (2823) CUDA kernels: the ops of src/models/ergo/ref_ops.hpp in float
// on the device (the RMS norm, the residual gate, the sigmoid top-k router, the two MXFP4 products of a routed expert
// and the BF16 rounding that closes it), each with a launcher over a stream.
#include "models/ergo/kernels/ops.cuh"

#include "models/ergo/ref_ops.hpp"
#include "models/ergo/q2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <climits>
#include <cstdint>

namespace basalt::models::ergo {
namespace {

constexpr int kThreads = 256;           // the block width of every kernel here
constexpr int kWarps = kThreads / 32;   // the warps of a block: one per row in the MXFP4 kernels
constexpr int kMaxExperts = 1024;       // router_topk_kernel's n_expert
constexpr int kNoExpert = 0x7fffffff;  // an empty candidate in the router's reductions (the reference's best < 0)
constexpr int kMaxTopK = 32;            // router_topk_kernel's top_k
constexpr int kMaxSharedFloats = 8192;  // the row kernels hold their vector in shared memory (32 KiB of the 48 a
                                        // block may use without opting in to more)

constexpr int kBlock = ref::kBlock;            // values per MXFP4 block
constexpr int kBlockBytes = ref::kBlockBytes;  // bytes per block: the E8M0 scale and 16 bytes of E2M1 nibble pairs

// The E2M1 code table in device memory, as the kernels cannot index a host table: built from ref::kE2M1 itself, so
// the two cannot drift (test_e2m1_codes_device checks every code against the literal values).
__device__ __constant__ float kE2M1Dev[16] = {
    ref::kE2M1[0],  ref::kE2M1[1],  ref::kE2M1[2],  ref::kE2M1[3],
    ref::kE2M1[4],  ref::kE2M1[5],  ref::kE2M1[6],  ref::kE2M1[7],
    ref::kE2M1[8],  ref::kE2M1[9],  ref::kE2M1[10], ref::kE2M1[11],
    ref::kE2M1[12], ref::kE2M1[13], ref::kE2M1[14], ref::kE2M1[15],
};

/// ref::bf16_round in float on the device: the value's bit pattern rounded to its top 16 bits, ties to even.
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

/// The relu of ref::relu2: a NaN survives, as np.maximum does.
__device__ __forceinline__ float relu_nan(float x) { return x <= 0.0f ? 0.0f : x; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// The sum of the block's v in a fixed order, the same value in every thread of the kThreads-wide block.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < kWarps; ++i) s = __fadd_rn(s, red[i]);
    __syncthreads();
    return s;
}

/// ref::rms_norm for one row per block: out = x / sqrt(mean(x^2) + eps) * w, the squares accumulated in float.
__global__ void __launch_bounds__(kThreads) rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           int n, float eps, float* __restrict__ out) {
    __shared__ float red[kWarps];
    const float* xr = x + (size_t) blockIdx.x * (size_t) n;
    float* yr = out + (size_t) blockIdx.x * (size_t) n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) ss = __fadd_rn(ss, __fmul_rn(xr[i], xr[i]));
    const float s = sqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) yr[i] = __fmul_rn(__fdiv_rn(xr[i], s), w[i]);
}

/// ref::residual_gate: branch * sigmoid(w) + residual * sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2).
__global__ void residual_gate_kernel(const float* __restrict__ branch, const float* __restrict__ residual,
                                     const float* __restrict__ w, int64_t n, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = 1.0f / (1.0f + expf(-w[i]));
    const float sp = log1pf(expf(-fabsf(w[i]))) + fmaxf(w[i], 0.0f);   // softplus: neither tail overflows
    out[i] = g * branch[i] + sqrtf(1.0f + g) * expf(-0.5f * sp) * residual[i];
}

/// ref::route's pick: the larger value, the lower expert among equals.  An incumbent that is no expert at all
/// (0x7fffffff, the reference's `best < 0`) loses to any expert, so a thread's first untaken expert is a candidate
/// whatever its value and a pick never comes back empty.
// An empty candidate never beats an expert, even one whose value is -inf (below the -DBL_MAX it carries).
__device__ __forceinline__ bool better(double a, int ia, double b, int ib) {
    if (ia == kNoExpert) return false;
    if (ib == kNoExpert) return true;
    return a > b || (a == b && ia < ib);
}

// The warp's best (value, expert), the same pair in every lane.
__device__ __forceinline__ void warp_best(double& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
}

/// ref::route for one token per block: the sigmoid scores, the top_k picks by (score + bias) with a tie to the lower
/// index, and the weights of the picked scores over their sum, scaled and rounded to BF16, in pick order.
__global__ void __launch_bounds__(kThreads) router_topk_kernel(const float* __restrict__ logits,
                                                               const float* __restrict__ bias, int n_expert,
                                                               int top_k, float scaling, int32_t* __restrict__ idx,
                                                               float* __restrict__ weight) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ double smem_d[];
    double* sel = smem_d;   // [n_expert] score + bias in double, what the pick ranks, as ref::route ranks it
    float* score = reinterpret_cast<float*>(sel + n_expert);   // [n_expert] sigmoid(logit), kept for the weights
    unsigned char* taken = reinterpret_cast<unsigned char*>(score + n_expert);   // [n_expert] picked already
    __shared__ double red_v[kWarps];
    __shared__ int red_i[kWarps];
    __shared__ int picked[kMaxTopK];
    __shared__ float total;

    const float* row = logits + (size_t) t * (size_t) n_expert;
    for (int e = tid; e < n_expert; e += kThreads) {
        const double s = 1.0 / (1.0 + exp(-(double) row[e]));   // the sigmoid and the sum in double, as ref::route
        score[e] = (float) s;
        sel[e] = s + (double) bias[e];
        taken[e] = 0;
    }
    if (tid == 0) total = 0.0f;
    __syncthreads();

    // picks <= n_expert, so an untaken expert is left at every step: the scan of the reference, a pick at a time.
    const int picks = top_k < n_expert ? top_k : n_expert;
    for (int k = 0; k < picks; ++k) {
        double bv = -DBL_MAX;
        int bi = kNoExpert;
        for (int e = tid; e < n_expert; e += kThreads)
            if (!taken[e] && better(sel[e], e, bv, bi)) {
                bv = sel[e];
                bi = e;
            }
        warp_best(bv, bi);
        if ((tid & 31) == 0) {
            red_v[tid >> 5] = bv;
            red_i[tid >> 5] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            double v = -DBL_MAX;
            int id = kNoExpert;
            for (int w = 0; w < kWarps; ++w)
                if (better(red_v[w], red_i[w], v, id)) {
                    v = red_v[w];
                    id = red_i[w];
                }
            picked[k] = id;
            taken[id] = 1;
            total = __fadd_rn(total, score[id]);
        }
        __syncthreads();
    }

    for (int k = tid; k < picks; k += kThreads) {
        const int id = picked[k];
        idx[(size_t) t * (size_t) top_k + (size_t) k] = id;
        weight[(size_t) t * (size_t) top_k + (size_t) k] = bf16_round(score[id] / (total + (float) ref::kRouteEps) * scaling);
    }
}

// One MXFP4 row (ref::mxfp4_dequant_row) of `cols` values dotted with xs, a warp at a time: lane c takes values
// c, c + 32, ... and the warp reduces them, in float and as two IEEE operations a product and a sum (the reference
// takes them in double, serially).
__device__ __forceinline__ float mxfp4_row_dot(const uint8_t* row, int cols, const float* xs, int lane) {
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        const uint8_t* blk = row + (size_t) (c / kBlock) * (size_t) kBlockBytes;
        const float d = ldexpf(1.0f, (int) blk[0] - 127);   // the block's E8M0 scale, 2^(e - 127)
        const int j = c % kBlock;                           // value j is the low nibble of byte 1 + j, value j + 16 the high one
        const unsigned q = blk[1 + (j & 15)];
        const float v = kE2M1Dev[j < kBlock / 2 ? (q & 0x0Fu) : (q >> 4)] * d;
        acc = __fadd_rn(acc, __fmul_rn(v, xs[c]));
    }
    return warp_sum(acc);
}

// One Q2 row (q2.hpp's q2_dequant_row) of cols values dotted with xs, a warp at a time as mxfp4_row_dot: the
// code of value j of a block sits in byte 1 + j / 4 at bit 2 (j % 4), its value (c - 1.5) * 2^(s - 127) exact.
__device__ __forceinline__ float q2_row_dot(const uint8_t* row, int cols, const float* xs, int lane) {
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        const uint8_t* blk = row + (size_t) (c / kBlock) * (size_t) kQ2BlockBytes;
        const int j = c % kBlock;
        const unsigned code = (blk[1 + j / 4] >> (2 * (j % 4))) & 3u;
        const float v = ldexpf((float) code - 1.5f, (int) blk[0] - 127);
        acc = __fadd_rn(acc, __fmul_rn(v, xs[c]));
    }
    return warp_sum(acc);
}

/// The expert kernels' row formats: bytes per 32-value block and the warp's row dot product.
struct Mxfp4Rows {
    static constexpr int kBytes = kBlockBytes;
    __device__ static float dot(const uint8_t* row, int cols, const float* xs, int lane) {
        return mxfp4_row_dot(row, cols, xs, lane);
    }
};
struct Q2Rows {
    static constexpr int kBytes = kQ2BlockBytes;
    __device__ static float dot(const uint8_t* row, int cols, const float* xs, int lane) {
        return q2_row_dot(row, cols, xs, lane);
    }
};

/// ref::expert_forward's up half: y[i] = relu^2(bf16(up_row_i . x)), a warp per up row with x in shared memory.
template <class Rows>
__global__ void __launch_bounds__(kThreads) expert_up_kernel(const uint8_t* __restrict__ blob, int hidden,
                                                            int ff, const float* __restrict__ x,
                                                            float* __restrict__ y) {
    extern __shared__ float xs[];
    const int tid = threadIdx.x;
    for (int c = tid; c < hidden; c += kThreads) xs[c] = x[c];
    __syncthreads();
    const int row = blockIdx.x * kWarps + (tid >> 5);
    if (row >= ff) return;
    const uint8_t* up = blob + (size_t) row * (size_t) ((hidden / kBlock) * Rows::kBytes);
    const float v = relu_nan(bf16_round(Rows::dot(up, hidden, xs, tid & 31)));
    if ((tid & 31) == 0) y[row] = bf16_round(__fmul_rn(v, v));
}

/// ref::expert_forward's down half: z[j] = bf16(down_row_j . y), a warp per down row with y in shared memory.
template <class Rows>
__global__ void __launch_bounds__(kThreads) expert_down_kernel(const uint8_t* __restrict__ down, int ff,
                                                              int hidden, const float* __restrict__ y,
                                                              float* __restrict__ z) {
    extern __shared__ float ys[];
    const int tid = threadIdx.x;
    for (int c = tid; c < ff; c += kThreads) ys[c] = y[c];
    __syncthreads();
    const int row = blockIdx.x * kWarps + (tid >> 5);
    if (row >= hidden) return;
    const uint8_t* dn = down + (size_t) row * (size_t) ((ff / kBlock) * Rows::kBytes);
    const float acc = Rows::dot(dn, ff, ys, tid & 31);   // the whole warp: the reduction shuffles across it
    if ((tid & 31) == 0) z[row] = bf16_round(acc);
}

/// ref::bf16_round over n values in place: the last loop of ref::expert_forward.
__global__ void bf16_round_kernel(float* __restrict__ v, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = bf16_round(v[i]);
}

/// ref::bf16_matvec: out[r] = W_r . x, a warp per row, lane c taking values c, c + kWarpSize, ... as a product and
/// a sum in float (the reference takes them in double), reduced over the warp; then ref::bf16_round when round_bf16
/// is set.
constexpr int kWarpSize = 32;   // the lanes of a warp: bf16_matvec_kernel's lane stride along a row
static_assert(kThreads == kWarps * kWarpSize, "a block is kWarps whole warps");

__global__ void __launch_bounds__(kThreads) bf16_matvec_kernel(const uint16_t* __restrict__ w, int n_out, int n_in,
                                                              const float* __restrict__ x, bool round_bf16,
                                                              float* __restrict__ out) {
    const int lane = (int) threadIdx.x % kWarpSize;
    const int row = (int) blockIdx.x * kWarps + (int) threadIdx.x / kWarpSize;
    if (row >= n_out) return;
    const uint16_t* wr = w + (size_t) row * (size_t) n_in;
    float acc = 0.0f;
    for (int c = lane; c < n_in; c += kWarpSize) acc = __fadd_rn(acc, __fmul_rn(__uint_as_float((unsigned) wr[c] << 16), x[c]));
    acc = warp_sum(acc);
    if (lane == 0) out[row] = round_bf16 ? bf16_round(acc) : acc;
}

/// ref::relu2 over n BF16-rounded values in place: v = bf16(max(v, 0)^2), a NaN kept (the shared expert's middle).
__global__ void relu2_bf16_kernel(float* __restrict__ v, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = relu_nan(v[i]);
    v[i] = bf16_round(__fmul_rn(r, r));
}

/// ref::moe_branch's combine: out[j] = bf16(bf16(sum_k w_k * e[k][j]) + sh[j]), the sum in float in pick order.
__global__ void moe_combine_kernel(const float* __restrict__ e, const float* __restrict__ w, int picks, int hidden,
                                   const float* __restrict__ sh, float* __restrict__ out) {
    const int j = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= hidden) return;
    float acc = 0.0f;
    for (int k = 0; k < picks; ++k) acc = __fadd_rn(acc, __fmul_rn(w[k], e[(size_t) k * (size_t) hidden + (size_t) j]));
    out[j] = bf16_round(__fadd_rn(bf16_round(acc), sh[j]));
}

/// ref::attention_decode for query head blockIdx.x: a warp per position for the scores, a block max and sum for the
/// softmax, then a thread per output dimension summing the weighted values over the positions in order.
__global__ void __launch_bounds__(kThreads) attention_decode_kernel(const float* __restrict__ q,
                                                                   const float* __restrict__ k,
                                                                   const float* __restrict__ v, int n_kv, int group,
                                                                   int head_dim, int n_pos, int first, float scale,
                                                                   float* __restrict__ out, float* __restrict__ ws) {
    __shared__ float red[kWarps];
    const int h = (int) blockIdx.x, kv = h / group, lane = (int) threadIdx.x % 32, warp = (int) threadIdx.x / 32;
    const float* qh = q + (size_t) h * (size_t) head_dim;
    float* s = ws + (size_t) h * (size_t) n_pos;
    for (int j = first + warp; j < n_pos; j += kWarps) {
        const float* kj = k + ((size_t) j * (size_t) n_kv + (size_t) kv) * (size_t) head_dim;
        float acc = 0.0f;
        for (int d = lane; d < head_dim; d += 32) acc = __fadd_rn(acc, __fmul_rn(qh[d], kj[d]));
        acc = warp_sum(acc);
        if (lane == 0) s[j] = bf16_round(__fmul_rn(bf16_round(acc), scale));
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = first + (int) threadIdx.x; j < n_pos; j += kThreads) mx = fmaxf(mx, s[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < kWarps; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float part = 0.0f;
    for (int j = first + (int) threadIdx.x; j < n_pos; j += kThreads) {
        const float e = expf(s[j] - mx);
        s[j] = e;
        part = __fadd_rn(part, e);
    }
    const float sum = block_sum(part, red);
    for (int j = first + (int) threadIdx.x; j < n_pos; j += kThreads) s[j] = bf16_round(s[j] / sum);
    __syncthreads();
    for (int d = (int) threadIdx.x; d < head_dim; d += kThreads) {
        float acc = 0.0f;
        for (int j = first; j < n_pos; ++j)
            acc = __fadd_rn(acc, __fmul_rn(s[j], v[((size_t) j * (size_t) n_kv + (size_t) kv) * (size_t) head_dim + (size_t) d]));
        out[(size_t) h * (size_t) head_dim + (size_t) d] = bf16_round(acc);
    }
}

/// ref::rope: a thread per (row, pair i), the angle pos * theta^(-2i / head_dim), cos and sin in double rounded to
/// float, the rotation in double rounded to BF16.
__global__ void rope_kernel(float* __restrict__ v, int n_rows, int head_dim, int pos, double theta) {
    const int half = head_dim / 2;
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t) n_rows * half) return;
    const int i = (int) (t % half);
    float* p = v + (t / half) * (int64_t) head_dim + 2 * i;
    const double inv = 1.0 / pow(theta, (double) (2 * i) / (double) head_dim);
    const double c = (double) (float) cos((double) pos * inv), s = (double) (float) sin((double) pos * inv);
    const double a = p[0], b = p[1];
    p[0] = __bfloat162float(__double2bfloat16(a * c - b * s));
    p[1] = __bfloat162float(__double2bfloat16(b * c + a * s));
}

}  // namespace

cudaError_t rms_norm_launch(const float* x, const float* w, int n_rows, int n, float eps, float* out,
                            cudaStream_t stream) {
    if (!x || !w || !out || n_rows <= 0 || n <= 0) return cudaErrorInvalidValue;
    rms_norm_kernel<<<(unsigned) n_rows, kThreads, 0, stream>>>(x, w, n, eps, out);
    return cudaGetLastError();
}

cudaError_t residual_gate_launch(const float* branch, const float* residual, const float* w, int64_t n, float* out,
                                 cudaStream_t stream) {
    if (!branch || !residual || !w || !out || n <= 0) return cudaErrorInvalidValue;
    residual_gate_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(branch, residual, w, n,
                                                                                              out);
    return cudaGetLastError();
}

cudaError_t router_topk_launch(const float* logits, const float* bias, int n_tokens, int n_expert, int top_k,
                               float scaling, int32_t* idx, float* weight, cudaStream_t stream) {
    if (!logits || !bias || !idx || !weight || n_tokens <= 0 || n_expert <= 0 || top_k <= 0 ||
        n_expert > kMaxExperts || top_k > kMaxTopK)
        return cudaErrorInvalidValue;
    const size_t smem = (size_t) n_expert * (sizeof(double) + sizeof(float) + sizeof(unsigned char));
    router_topk_kernel<<<(unsigned) n_tokens, kThreads, smem, stream>>>(logits, bias, n_expert, top_k, scaling, idx,
                                                                        weight);
    return cudaGetLastError();
}

namespace {

template <class Rows>
cudaError_t expert_up_rows_launch(const uint8_t* blob, int hidden, int ff, const float* x, float* y,
                                  cudaStream_t stream) {
    if (!blob || !x || !y || ff <= 0 || hidden <= 0 || hidden % kBlock != 0 || hidden > kMaxSharedFloats)
        return cudaErrorInvalidValue;
    const size_t smem = (size_t) hidden * sizeof(float);
    expert_up_kernel<Rows><<<(unsigned) ((ff + kWarps - 1) / kWarps), kThreads, smem, stream>>>(blob, hidden, ff, x, y);
    return cudaGetLastError();
}

template <class Rows>
cudaError_t expert_down_rows_launch(const uint8_t* blob, int hidden, int ff, const float* y, float* z,
                                    cudaStream_t stream) {
    if (!blob || !y || !z || ff <= 0 || hidden <= 0 || hidden % kBlock != 0 || ff % kBlock != 0 ||
        ff > kMaxSharedFloats)
        return cudaErrorInvalidValue;
    const uint8_t* down = blob + (size_t) ff * (size_t) ((hidden / kBlock) * Rows::kBytes);   // the down rows follow the ff up rows
    const size_t smem = (size_t) ff * sizeof(float);
    expert_down_kernel<Rows><<<(unsigned) ((hidden + kWarps - 1) / kWarps), kThreads, smem, stream>>>(down, ff, hidden,
                                                                                                       y, z);
    return cudaGetLastError();
}

}  // namespace

cudaError_t mxfp4_expert_up_launch(const uint8_t* blob, int hidden, int ff, const float* x, float* y,
                                   cudaStream_t stream) {
    return expert_up_rows_launch<Mxfp4Rows>(blob, hidden, ff, x, y, stream);
}

cudaError_t mxfp4_expert_down_launch(const uint8_t* blob, int hidden, int ff, const float* y, float* z,
                                     cudaStream_t stream) {
    return expert_down_rows_launch<Mxfp4Rows>(blob, hidden, ff, y, z, stream);
}

cudaError_t bf16_round_launch(float* v, int64_t n, cudaStream_t stream) {
    if (!v || n <= 0) return cudaErrorInvalidValue;
    bf16_round_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(v, n);
    return cudaGetLastError();
}

namespace {

template <class Rows>
cudaError_t expert_forward_rows_launch(const uint8_t* blob, int hidden, int ff, const float* x, const float* out_norm,
                                       float eps, float* out, float* workspace, cudaStream_t stream) {
    // every refusal before the first launch, so a bad geometry queues nothing
    if (!blob || !x || !out_norm || !out || !workspace || hidden <= 0 || ff <= 0 || hidden % kBlock != 0 ||
        ff % kBlock != 0 || hidden > kMaxSharedFloats || ff > kMaxSharedFloats)
        return cudaErrorInvalidValue;
    float* const y = workspace;       // [ff]
    float* const z = workspace + ff;  // [hidden]
    if (const cudaError_t e = expert_up_rows_launch<Rows>(blob, hidden, ff, x, y, stream); e != cudaSuccess) return e;
    if (const cudaError_t e = expert_down_rows_launch<Rows>(blob, hidden, ff, y, z, stream); e != cudaSuccess) return e;
    if (const cudaError_t e = rms_norm_launch(z, out_norm, 1, hidden, eps, out, stream); e != cudaSuccess) return e;
    return bf16_round_launch(out, hidden, stream);
}

}  // namespace

cudaError_t expert_forward_launch(const uint8_t* blob, int hidden, int ff, const float* x, const float* out_norm,
                                  float eps, float* out, float* workspace, cudaStream_t stream) {
    return expert_forward_rows_launch<Mxfp4Rows>(blob, hidden, ff, x, out_norm, eps, out, workspace, stream);
}

cudaError_t q2_expert_forward_launch(const uint8_t* q2_blob, int hidden, int ff, const float* x, const float* out_norm,
                                     float eps, float* out, float* workspace, cudaStream_t stream) {
    return expert_forward_rows_launch<Q2Rows>(q2_blob, hidden, ff, x, out_norm, eps, out, workspace, stream);
}

namespace {

/// bf16_matvec_launch's int limits on its dims (the warp-strided column loop and the per-warp row grid), shared
/// with head_valid so the decode step's precheck can't drift from the kernel.
bool matvec_dims_ok(int n_out, int n_in) {
    return n_out > 0 && n_in > 0 && n_in <= INT_MAX - kWarpSize && n_out <= INT_MAX - kWarps + 1;
}

}  // namespace

cudaError_t bf16_matvec_launch(const uint16_t* w, int n_out, int n_in, const float* x, bool round_bf16, float* out,
                               cudaStream_t stream) {
    // n_in past INT_MAX - kWarpSize would overflow the kernel's lane stride, n_out past INT_MAX - kWarps + 1 the grid
    // sum n_out + kWarps - 1
    if (!w || !x || !out || !matvec_dims_ok(n_out, n_in)) return cudaErrorInvalidValue;
    bf16_matvec_kernel<<<(unsigned) ((n_out + kWarps - 1) / kWarps), kThreads, 0, stream>>>(w, n_out, n_in, x,
                                                                                           round_bf16, out);
    return cudaGetLastError();
}

cudaError_t moe_branch_launch(const MoeDevice& m, const float* x, float* out, float* workspace, int32_t* idx,
                              float* weight, cudaStream_t stream) {
    if (!x || !out || !workspace || !idx || !weight || !m.gate || !m.bias || !m.blobs || !m.out_norm || !m.up_sh ||
        !m.down_sh || !m.sh_norm || m.hidden <= 0 || m.ff <= 0 || m.shared_ff <= 0 || m.n_expert <= 0 ||
        m.top_k <= 0 || m.top_k > kMaxTopK || m.n_expert > kMaxExperts || m.hidden % kBlock != 0 ||
        m.ff % kBlock != 0 || m.hidden > kMaxSharedFloats || m.ff > kMaxSharedFloats ||
        m.shared_ff > INT_MAX - kThreads)   // the shared expert's relu^2 grid sum and bf16_matvec_launch's bounds
        return cudaErrorInvalidValue;
    const uint64_t blob_bytes = (uint64_t) m.ff * (uint64_t) (m.hidden / kBlock * kBlockBytes) +
                                (uint64_t) m.hidden * (uint64_t) (m.ff / kBlock * kBlockBytes);
    if (m.blob_stride < blob_bytes) return cudaErrorInvalidValue;
    const int picks = m.top_k < m.n_expert ? m.top_k : m.n_expert;
    float* const logits = workspace;                                         // [n_expert]
    int32_t* const d_idx = reinterpret_cast<int32_t*>(logits + m.n_expert);  // [top_k]
    float* const d_w = logits + m.n_expert + m.top_k;                        // [top_k]
    float* const e = d_w + m.top_k;                                          // [top_k x hidden]
    float* const ews = e + (size_t) m.top_k * (size_t) m.hidden;             // expert_workspace_floats
    float* const s = ews + expert_workspace_floats(m.hidden, m.ff);          // [shared_ff]
    float* const z = s + m.shared_ff;                                        // [hidden]
    float* const sh = z + m.hidden;                                          // [hidden]
    if (cudaError_t r = bf16_matvec_launch(m.gate, m.n_expert, m.hidden, x, false, logits, stream); r != cudaSuccess)
        return r;
    if (cudaError_t r = router_topk_launch(logits, m.bias, 1, m.n_expert, m.top_k, m.scaling, d_idx, d_w, stream);
        r != cudaSuccess)
        return r;
    // the picked blobs are chosen on the host: copy the picks back and wait for them
    if (cudaError_t r = cudaMemcpyAsync(idx, d_idx, (size_t) picks * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        r != cudaSuccess)
        return r;
    if (cudaError_t r = cudaMemcpyAsync(weight, d_w, (size_t) picks * sizeof(float), cudaMemcpyDeviceToHost, stream);
        r != cudaSuccess)
        return r;
    if (cudaError_t r = cudaStreamSynchronize(stream); r != cudaSuccess) return r;
    // every pick checked before the first expert launch: a bad router output queues no expert work
    for (int k = 0; k < picks; ++k)
        if (idx[k] < 0 || idx[k] >= m.n_expert) return cudaErrorInvalidValue;
    for (int k = 0; k < picks; ++k) {
        const size_t ex = (size_t) idx[k];
        if (cudaError_t r = expert_forward_launch(m.blobs + ex * m.blob_stride, m.hidden, m.ff, x,
                                                  m.out_norm + ex * (size_t) m.hidden, m.eps,
                                                  e + (size_t) k * (size_t) m.hidden, ews, stream);
            r != cudaSuccess)
            return r;
    }
    if (cudaError_t r = bf16_matvec_launch(m.up_sh, m.shared_ff, m.hidden, x, true, s, stream); r != cudaSuccess)
        return r;
    relu2_bf16_kernel<<<(unsigned) ((m.shared_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(s, m.shared_ff);
    if (cudaError_t r = cudaGetLastError(); r != cudaSuccess) return r;
    if (cudaError_t r = bf16_matvec_launch(m.down_sh, m.hidden, m.shared_ff, s, true, z, stream); r != cudaSuccess)
        return r;
    if (cudaError_t r = rms_norm_launch(z, m.sh_norm, 1, m.hidden, m.eps, sh, stream); r != cudaSuccess) return r;
    if (cudaError_t r = bf16_round_launch(sh, m.hidden, stream); r != cudaSuccess) return r;
    moe_combine_kernel<<<(unsigned) ((m.hidden + kThreads - 1) / kThreads), kThreads, 0, stream>>>(e, d_w, picks,
                                                                                                m.hidden, sh, out);
    return cudaGetLastError();
}

cudaError_t attention_decode_launch(const AttnDecodeShape& a, const float* q, const float* k, const float* v,
                                    float* out, float* workspace, cudaStream_t stream) {
    const int n_heads = a.n_heads, n_kv = a.n_kv, head_dim = a.head_dim, n_pos = a.n_pos, window = a.window;
    const float scale = a.scale;
    if (!q || !k || !v || !out || !workspace || n_heads <= 0 || n_kv <= 0 || head_dim <= 0 || n_pos <= 0 ||
        n_heads % n_kv != 0)
        return cudaErrorInvalidValue;
    const int last = n_pos - 1;
    const int first = window > 0 && last - window + 1 > 0 ? last - window + 1 : 0;   // a local layer's window
    attention_decode_kernel<<<(unsigned) n_heads, kThreads, 0, stream>>>(q, k, v, n_kv, n_heads / n_kv, head_dim,
                                                                         n_pos, first, scale, out, workspace);
    return cudaGetLastError();
}

cudaError_t rope_launch(float* v, int n_rows, int head_dim, int pos, double theta, cudaStream_t stream) {
    if (!v || n_rows <= 0 || head_dim <= 0 || head_dim % 2 != 0) return cudaErrorInvalidValue;
    const int64_t n = (int64_t) n_rows * (head_dim / 2);
    if ((n + kThreads - 1) / kThreads > INT_MAX) return cudaErrorInvalidValue;   // past the grid-x limit
    rope_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(v, n_rows, head_dim, pos, theta);
    return cudaGetLastError();
}

cudaError_t attention_branch_launch(const AttnDevice& a, const float* x, float* k_cache, float* v_cache, int pos,
                                    float* out, float* workspace, cudaStream_t stream) {
    if (!x || !k_cache || !v_cache || !out || !workspace || !a.qkv || !a.q_norm || !a.k_norm || !a.wo || a.hidden <= 0 ||
        a.n_heads <= 0 || a.n_kv <= 0 || a.head_dim <= 0 || pos < 0 || pos >= a.n_pos || a.n_heads % a.n_kv != 0 || a.head_dim % 2 != 0)
        return cudaErrorInvalidValue;
    if ((int64_t) (a.n_heads + 2LL * a.n_kv) * a.head_dim > INT_MAX) return cudaErrorInvalidValue;   // int counts below
    const int nq = a.n_heads * a.head_dim, nk = a.n_kv * a.head_dim;
    float* const qkv = workspace;             // [nq + 2 nk]
    float* const q = qkv + nq + 2 * nk;       // [nq], normed (and rotated)
    float* const att = q + nq;                // [nq]
    float* const scores = att + nq;           // [n_heads x (pos + 1)]
    float* const kr = k_cache + (size_t) pos * (size_t) nk;
    float* const vr = v_cache + (size_t) pos * (size_t) nk;
    if (cudaError_t r = bf16_matvec_launch(a.qkv, nq + 2 * nk, a.hidden, x, true, qkv, stream); r != cudaSuccess) return r;
    if (cudaError_t r = rms_norm_launch(qkv, a.q_norm, a.n_heads, a.head_dim, a.eps, q, stream); r != cudaSuccess) return r;
    if (cudaError_t r = bf16_round_launch(q, nq, stream); r != cudaSuccess) return r;
    if (cudaError_t r = rms_norm_launch(qkv + nq, a.k_norm, a.n_kv, a.head_dim, a.eps, kr, stream); r != cudaSuccess)
        return r;
    if (cudaError_t r = bf16_round_launch(kr, nk, stream); r != cudaSuccess) return r;
    if (cudaError_t r = cudaMemcpyAsync(vr, qkv + nq + nk, sizeof(float) * (size_t) nk, cudaMemcpyDeviceToDevice, stream);
        r != cudaSuccess)
        return r;
    if (a.rope) {   // RoPE on q and the new k row
        if (cudaError_t r = rope_launch(q, a.n_heads, a.head_dim, pos, a.theta, stream); r != cudaSuccess) return r;
        if (cudaError_t r = rope_launch(kr, a.n_kv, a.head_dim, pos, a.theta, stream); r != cudaSuccess) return r;
    }
    const AttnDecodeShape s{a.n_heads, a.n_kv, a.head_dim, pos + 1, a.window, (float) (1.0 / sqrt((double) a.head_dim))};
    if (cudaError_t r = attention_decode_launch(s, q, k_cache, v_cache, att, scores, stream); r != cudaSuccess) return r;
    return bf16_matvec_launch(a.wo, a.hidden, nq, att, true, out, stream);
}

cudaError_t dense_ffn_launch(const uint16_t* up, const uint16_t* down, int hidden, int dense_ff, const float* x,
                             float* out, float* workspace, cudaStream_t stream) {
    if (!up || !down || !x || !out || !workspace || hidden <= 0 || dense_ff <= 0 || dense_ff > INT_MAX - kThreads)
        return cudaErrorInvalidValue;
    if (cudaError_t r = bf16_matvec_launch(up, dense_ff, hidden, x, true, workspace, stream); r != cudaSuccess) return r;
    relu2_bf16_kernel<<<(unsigned) ((dense_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(workspace, dense_ff);
    if (cudaError_t r = cudaGetLastError(); r != cudaSuccess) return r;
    return bf16_matvec_launch(down, hidden, dense_ff, workspace, true, out, stream);
}


namespace {

bool layer_valid(const LayerDevice& L, const float* h, const float* k_cache, const float* v_cache,
                 const DeviceSpan& workspace, int pos, const MoePicks& picks) {
    const bool norms = L.attn_norm && L.attn_post_norm && L.attn_gate && L.ffn_norm && L.ffn_post_norm && L.ffn_gate;
    if (!h || !k_cache || !v_cache || !workspace.p || !norms) return false;
    if (L.hidden <= 0 || L.dense_ff < 0 || L.attn.hidden != L.hidden) return false;
    if (workspace.floats < layer_workspace_floats(L)) return false;
    if (pos < 0 || pos >= L.attn.n_pos) return false;
    if (L.dense_ff > 0) return L.up && L.down;
    return L.moe.hidden == L.hidden && picks.idx && picks.weight && picks.capacity >= L.moe.top_k;
}

/// x = bf16(rms_norm(h, w)) for one [n] row.
cudaError_t norm_round(const float* h, const float* w, int n, float eps, float* x, cudaStream_t stream) {
    if (cudaError_t r = rms_norm_launch(h, w, 1, n, eps, x, stream); r != cudaSuccess) return r;
    return bf16_round_launch(x, n, stream);
}

/// h = residual_gate(rms_norm(branch, norm_w), h, gate_w); scratch holds 2 n floats.  The gate's output is copied
/// back because residual_gate_kernel takes residual and out as __restrict__, so they must not alias.
cudaError_t gated_residual(const float* branch, const float* norm_w, const float* gate_w, int n, float eps, float* h,
                           float* scratch, cudaStream_t stream) {
    float* const t = scratch;
    float* const o = scratch + n;
    if (cudaError_t r = rms_norm_launch(branch, norm_w, 1, n, eps, t, stream); r != cudaSuccess) return r;
    if (cudaError_t r = residual_gate_launch(t, h, gate_w, n, o, stream); r != cudaSuccess) return r;
    return cudaMemcpyAsync(h, o, sizeof(float) * (size_t) n, cudaMemcpyDeviceToDevice, stream);
}

}  // namespace

cudaError_t layer_step_launch(const LayerDevice& L, float* h, float* k_cache, float* v_cache, int pos,
                              DeviceSpan workspace, MoePicks picks, cudaStream_t stream) {
    if (!layer_valid(L, h, k_cache, v_cache, workspace, pos, picks)) return cudaErrorInvalidValue;
    const int n = L.hidden;
    float* const x = workspace.p;                    // [n], the normed input of a branch
    float* const b = x + n;                         // [n], a branch's output
    float* const sc = b + n;                        // [2n], the gated residual's scratch
    float* const bw = x + (size_t) kLayerFixedVectors * n;   // the branch's own scratch, after the fixed vectors
    if (cudaError_t r = norm_round(h, L.attn_norm, n, L.eps, x, stream); r != cudaSuccess) return r;
    if (cudaError_t r = attention_branch_launch(L.attn, x, k_cache, v_cache, pos, b, bw, stream); r != cudaSuccess)
        return r;
    if (cudaError_t r = gated_residual(b, L.attn_post_norm, L.attn_gate, n, L.eps, h, sc, stream); r != cudaSuccess)
        return r;
    if (cudaError_t r = norm_round(h, L.ffn_norm, n, L.eps, x, stream); r != cudaSuccess) return r;
    const cudaError_t f = L.dense_ff > 0 ? dense_ffn_launch(L.up, L.down, n, L.dense_ff, x, b, bw, stream)
                                         : moe_branch_launch(L.moe, x, b, bw, picks.idx, picks.weight, stream);
    if (f != cudaSuccess) return f;
    return gated_residual(b, L.ffn_post_norm, L.ffn_gate, n, L.eps, h, sc, stream);
}

namespace {

__global__ void embed_kernel(const uint16_t* __restrict__ row, int hidden, float* __restrict__ h) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < hidden) h[j] = __uint_as_float((uint32_t) row[j] << 16);
}

/// Whether (a, ia) beats (b, ib): an unset index (-1) and a NaN never win, then the larger value, then the lower index.
__device__ bool argmax_beats(float a, int ia, float b, int ib) {
    if (ia < 0 || isnan(a)) return false;
    if (ib < 0 || isnan(b)) return true;
    return a > b || (a == b && ia < ib);
}

__global__ void argmax_kernel(const float* __restrict__ v, int n, int32_t* __restrict__ out) {
    __shared__ float sv[kArgmaxThreads];
    __shared__ int si[kArgmaxThreads];
    const int t = threadIdx.x;
    float bv = 0.0f;
    int bi = -1;
    for (int i = t; i < n; i += blockDim.x)
        if (argmax_beats(v[i], i, bv, bi)) { bv = v[i]; bi = i; }
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s && argmax_beats(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        __syncthreads();
    }
    if (t == 0) *out = si[0];
}

}  // namespace

cudaError_t embed_launch(const uint16_t* embd, int hidden, int vocab, int id, float* h, cudaStream_t stream) {
    if (!embd || !h || hidden <= 0 || vocab <= 0 || id < 0 || id >= vocab || hidden > INT_MAX - kThreads)
        return cudaErrorInvalidValue;
    embed_kernel<<<(unsigned) ((hidden + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        embd + (size_t) id * (size_t) hidden, hidden, h);
    return cudaGetLastError();
}

namespace {

/// What lm_head_launch checks before it launches: the pointers, a positive hidden and vocab within
/// bf16_matvec_launch's dims (rms_norm_launch and bf16_round_launch add no limit of their own on one row), and the
/// workspace length; decode_step_launch calls it before its first launch.
bool head_valid(const HeadDevice& d, const float* h, const float* logits, const DeviceSpan& workspace) {
    if (!h || !logits || !d.out_w || !d.norm_w || !workspace.p || d.hidden <= 0 || d.vocab <= 0) return false;
    if (!matvec_dims_ok(d.vocab, d.hidden)) return false;
    return workspace.floats >= head_workspace_floats(d);
}

}  // namespace

cudaError_t lm_head_launch(const HeadDevice& d, const float* h, float* logits, DeviceSpan workspace,
                           cudaStream_t stream) {
    if (!head_valid(d, h, logits, workspace)) return cudaErrorInvalidValue;
    float* const x = workspace.p;
    if (cudaError_t r = rms_norm_launch(h, d.norm_w, 1, d.hidden, d.eps, x, stream); r != cudaSuccess) return r;
    if (cudaError_t r = bf16_round_launch(x, d.hidden, stream); r != cudaSuccess) return r;
    return bf16_matvec_launch(d.out_w, d.vocab, d.hidden, x, /*round_bf16=*/false, logits, stream);   // logits unrounded
}

cudaError_t argmax_launch(const float* v, int n, int32_t* out, cudaStream_t stream) {
    if (!v || !out || n <= 0 || n > INT_MAX - kArgmaxThreads) return cudaErrorInvalidValue;
    argmax_kernel<<<1, kArgmaxThreads, 0, stream>>>(v, n, out);
    return cudaGetLastError();
}

namespace {

/// Whether layer l agrees with the model and its KV cache: hidden, the cache's rows (n_kv * head_dim) and positions.
bool layer_fits(const ModelDevice& m, const LayerDevice& L) {
    return L.hidden == m.hidden && (int64_t) L.attn.n_kv * L.attn.head_dim == m.kv.row_floats &&
           L.attn.n_pos == m.kv.n_pos;
}

/// Everything decode_step_launch needs, checked before the first launch so a refusal leaves the caches and the
/// workspace untouched: each layer is checked here exactly as layer_step_launch will check it.
bool model_valid(const ModelDevice& m, int token, int pos, const DeviceSpan& workspace, const MoePicks& picks,
                 const float* logits, const int32_t* pick) {
    if (!m.embd || !m.layers || !logits || !pick || !workspace.p || m.hidden <= 0 || m.vocab <= 0) return false;
    if (m.n_layers <= 0 || m.kv.n_layers != m.n_layers || !m.kv.k || !m.kv.v) return false;
    if (kv_layer_offset(m.kv, m.n_layers - 1) < 0) return false;   // every layer's slice exists (counts, no overflow)
    if (m.head.hidden != m.hidden || m.head.vocab != m.vocab) return false;
    if (token < 0 || token >= m.vocab || pos < 0 || pos >= m.kv.n_pos) return false;
    if (workspace.floats < decode_workspace_floats(m)) return false;
    const DeviceSpan rest{workspace.p + m.hidden, workspace.floats - m.hidden};
    for (int l = 0; l < m.n_layers; ++l) {
        const LayerDevice& L = m.layers[l];
        if (!layer_fits(m, L) || !layer_valid(L, workspace.p, kv_layer_k(m.kv, l), kv_layer_v(m.kv, l), rest, pos, picks))
            return false;
    }
    return head_valid(m.head, workspace.p, logits, rest);   // the last launch, checked first like the rest
}

}  // namespace

cudaError_t decode_step_launch(const ModelDevice& m, int token, int pos, DeviceSpan workspace, MoePicks picks,
                               float* logits, int32_t* pick, cudaStream_t stream) {
    if (!model_valid(m, token, pos, workspace, picks, logits, pick)) return cudaErrorInvalidValue;
    float* const h = workspace.p;
    const DeviceSpan rest{workspace.p + m.hidden, workspace.floats - m.hidden};
    if (cudaError_t r = embed_launch(m.embd, m.hidden, m.vocab, token, h, stream); r != cudaSuccess) return r;
    for (int l = 0; l < m.n_layers; ++l) {
        cudaError_t r = layer_step_launch(m.layers[l], h, kv_layer_k(m.kv, l), kv_layer_v(m.kv, l), pos, rest, picks,
                                          stream);
        if (r != cudaSuccess) return r;
    }
    if (cudaError_t r = lm_head_launch(m.head, h, logits, rest, stream); r != cudaSuccess) return r;
    return argmax_launch(logits, m.vocab, pick, stream);
}

namespace {

/// A dense layer (dense_ff > 0, the same test layer_step_launch makes) routes nothing; every other layer is an MoE layer.
bool is_dense(const LayerDevice& L) { return L.dense_ff > 0; }

/// The widest top_k of the model's MoE layers (0 when every layer is dense).
int widest_top_k(const ModelDevice& m) {
    int most = 0;
    for (int l = 0; l < m.n_layers; ++l)
        if (!is_dense(m.layers[l]) && m.layers[l].moe.top_k > most) most = m.layers[l].moe.top_k;
    return most;
}

/// What verify_window_launch checks before its first launch: the window inside the cache and the vocabulary, the output
/// buffers and their sizes against the window, the tap layers inside the model, and (through model_valid, on the last
/// row's residual-stream slot, which is where decode_step_launch keeps its own) the model's wiring, the scratch and the
/// MoE picks buffer.
bool verify_valid(const ModelDevice& m, const VerifyWindow& w, const DeviceSpan& workspace, const MoePicks& picks,
                  const float* logits, const int32_t* d_picks, const VerifyOutput& out) {
    if (!w.tokens || w.n <= 0 || w.pos < 0 || !m.layers || m.n_layers <= 0 || m.hidden <= 0) return false;
    if ((int64_t) w.pos + w.n > m.kv.n_pos) return false;
    if (!out.picks || out.n_taps < 0 || out.top_k_cap < 0) return false;
    if (out.n_taps > 0 && (!out.tap_layers || !out.taps)) return false;
    for (int t = 0; t < out.n_taps; ++t)
        if (out.tap_layers[t] < 0 || out.tap_layers[t] >= m.n_layers) return false;
    if ((out.moe_idx != nullptr) != (out.top_k_cap > 0)) return false;   // both set, or both unset
    if (out.moe_idx && out.top_k_cap < widest_top_k(m)) return false;
    if (!workspace.p || workspace.floats < verify_workspace_floats(m, w.n)) return false;
    for (int r = 0; r < w.n; ++r)
        if (w.tokens[r] < 0 || w.tokens[r] >= m.vocab) return false;
    const int64_t before_last = (int64_t) (w.n - 1) * m.hidden;
    const DeviceSpan last{workspace.p + before_last, workspace.floats - before_last};
    return model_valid(m, w.tokens[w.n - 1], w.pos + w.n - 1, last, picks, logits, d_picks);
}

/// After row r ran layer l: its routed experts into the report, and its residual stream into every tap of that layer.
cudaError_t report_row(const ModelDevice& m, const VerifyWindow& w, const VerifyOutput& out, const MoePicks& picks,
                       int l, int r, const float* h, cudaStream_t stream) {
    if (out.moe_idx) {
        const int top_k = is_dense(m.layers[l]) ? 0 : m.layers[l].moe.top_k;
        int32_t* const row = out.moe_idx + ((size_t) l * (size_t) w.n + (size_t) r) * (size_t) out.top_k_cap;
        for (int j = 0; j < out.top_k_cap; ++j) row[j] = j < top_k ? picks.idx[j] : -1;
    }
    for (int t = 0; t < out.n_taps; ++t) {
        if (out.tap_layers[t] != l) continue;
        float* const dst = out.taps + ((size_t) r * (size_t) out.n_taps + (size_t) t) * (size_t) m.hidden;
        if (cudaError_t e = cudaMemcpyAsync(dst, h, sizeof(float) * (size_t) m.hidden, cudaMemcpyDeviceToHost, stream);
            e != cudaSuccess)
            return e;
    }
    return cudaSuccess;
}

}  // namespace

cudaError_t verify_window_launch(const ModelDevice& m, const VerifyWindow& w, DeviceSpan workspace, MoePicks moe_scratch,
                                 float* logits, int32_t* d_picks, const VerifyOutput& out, cudaStream_t stream) {
    if (!verify_valid(m, w, workspace, moe_scratch, logits, d_picks, out)) return cudaErrorInvalidValue;
    const size_t hidden = (size_t) m.hidden;
    float* const rows = workspace.p;   // row r's residual stream at rows + r * hidden
    const DeviceSpan rest{workspace.p + (size_t) w.n * hidden, workspace.floats - (int64_t) w.n * m.hidden};
    for (int r = 0; r < w.n; ++r)
        if (cudaError_t e = embed_launch(m.embd, m.hidden, m.vocab, w.tokens[r], rows + (size_t) r * hidden, stream);
            e != cudaSuccess)
            return e;
    for (int l = 0; l < m.n_layers; ++l)
        for (int r = 0; r < w.n; ++r) {
            float* const h = rows + (size_t) r * hidden;
            if (cudaError_t e = layer_step_launch(m.layers[l], h, kv_layer_k(m.kv, l), kv_layer_v(m.kv, l), w.pos + r,
                                                  rest, moe_scratch, stream);
                e != cudaSuccess)
                return e;
            if (cudaError_t e = report_row(m, w, out, moe_scratch, l, r, h, stream); e != cudaSuccess) return e;
        }
    for (int r = 0; r < w.n; ++r) {
        if (cudaError_t e = lm_head_launch(m.head, rows + (size_t) r * hidden, logits, rest, stream); e != cudaSuccess)
            return e;
        if (cudaError_t e = argmax_launch(logits, m.vocab, d_picks + r, stream); e != cudaSuccess) return e;
    }
    if (cudaError_t e = cudaMemcpyAsync(out.picks, d_picks, sizeof(int32_t) * (size_t) w.n, cudaMemcpyDeviceToHost, stream);
        e != cudaSuccess)
        return e;
    return cudaStreamSynchronize(stream);
}
namespace {

/// One thread per value: the code of value j of its 32-value block sits in byte 1 + j / 4 at bit 2 (j % 4); the
/// level times 2^(s - 127) is exact in float, as in q2_dequant_row.
__global__ void __launch_bounds__(kThreads) q2_dequant_kernel(const uint8_t* __restrict__ q2, int n,
                                                              float* __restrict__ out) {
    const int i = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (i >= n) return;
    const uint8_t* blk = q2 + (size_t) (i / kBlock) * (size_t) kQ2BlockBytes;
    const int j = i % kBlock;
    const unsigned c = (blk[1 + j / 4] >> (2 * (j % 4))) & 3u;
    out[i] = ldexpf((float) c - 1.5f, (int) blk[0] - 127);
}

}  // namespace

cudaError_t q2_dequant_launch(const uint8_t* q2, int64_t n, float* out, cudaStream_t stream) {
    // n <= INT_MAX - kThreads keeps blockIdx.x * kThreads + threadIdx.x, the kernel's int index, from overflowing
    if (!q2 || !out || n <= 0 || n % kBlock != 0 || n > INT_MAX - kThreads) return cudaErrorInvalidValue;
    q2_dequant_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(q2, (int) n, out);
    return cudaGetLastError();
}
}  // namespace basalt::models::ergo
