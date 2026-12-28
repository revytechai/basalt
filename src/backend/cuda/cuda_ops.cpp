// src/backend/cuda/cuda_ops.cpp - the CUDA backend's op table: the engine's existing elementwise and norm launchers, the
// probe's own scale and mul kernels, and the matmul through cuBLAS. The engine does not go through this table, so it adds
// nothing to the decode path; the probe, the parity tests and the synthetic forward do. An op not filled here (softmax_rows,
// matvec) is null and --list-backends says so.
#include "cuda_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/row_norm.hpp"

namespace basalt::backend::cuda_detail {

namespace {

constexpr uint64_t kF32Bytes = sizeof(float);
constexpr int kRmsNormMaxColumns = 8192;   // row_norm.hpp: one fp32 row of n (a multiple of 4, at most 8192) per token

CudaDevice& cuda(Device& d) { return static_cast<CudaDevice&>(d); }

// the device address of an f32 span, or the reason it cannot be one
bool f32_address(Device& d, const Span& s, const char* op, float*& out, Outcome& why) {
    if (s.dtype != Dtype::F32) {
        why = {false, std::string(op) + ": only f32 is implemented"};
        return false;
    }
    void* p = nullptr;
    if (!cuda(d).address(s, kF32Bytes, p, why)) {
        why.why = std::string(op) + ": " + why.why;
        return false;
    }
    out = static_cast<float*>(p);
    return true;
}

// the op's launch: the device is bound, the op's own preparation (the spans' addresses and its checks) runs, the kernel is launched, and the launch's error is the op's
template <typename Prepare, typename Launch>
Outcome launch_op(Device& d, Prepare prepare, Launch launch) {
    if (Outcome o = cuda(d).bind(); !o.ok) return o;
    Outcome why;
    if (!prepare(why)) return why;
    return cuda_ok(launch(), "launch");
}

Outcome scale_op(Device& d, Queue& q, Span x, float s) {
    float* p = nullptr;
    return launch_op(d, [&](Outcome& why) { return f32_address(d, x, "scale", p, why); },
                     [&] { return cuda_scale_launch(p, (int64_t) x.count, s, CudaDevice::stream_of(q)); });
}

Outcome mul_op(Device& d, Queue& q, Span dst, Span src) {
    float *a = nullptr, *b = nullptr;
    return launch_op(d,
                     [&](Outcome& why) {
                         if (!f32_address(d, dst, "mul", a, why) || !f32_address(d, src, "mul", b, why)) return false;
                         if (dst.count != src.count) {
                             why = {false, "mul: the two spans differ in length"};
                             return false;
                         }
                         return true;
                     },
                     [&] { return cuda_mul_launch(a, b, (int64_t) dst.count, CudaDevice::stream_of(q)); });
}

Outcome add_op(Device& d, Queue& q, Span dst, Span src) {
    if (Outcome o = cuda(d).bind(); !o.ok) return o;
    float *a = nullptr, *b = nullptr;
    Outcome why;
    if (!f32_address(d, dst, "add", a, why) || !f32_address(d, src, "add", b, why)) return why;
    if (dst.count != src.count) return {false, "add: the two spans differ in length"};
    // the engine's launcher: a launch error ends the process there, as it does for the engine
    basalt::kernels::add_inplace(a, b, (int64_t) dst.count, CudaDevice::stream_of(q));
    return {};
}

Outcome silu_op(Device& d, Queue& q, Span x) {
    if (Outcome o = cuda(d).bind(); !o.ok) return o;
    float* p = nullptr;
    Outcome why;
    if (!f32_address(d, x, "silu", p, why)) return why;
    basalt::kernels::silu_inplace(p, (int64_t) x.count, CudaDevice::stream_of(q));
    return {};
}

Outcome rms_norm_rows_op(Device& d, Queue& q, Span x, Span w, int rows, int n, float eps, Span out) {
    if (Outcome o = cuda(d).bind(); !o.ok) return o;
    if (rows <= 0 || n <= 0 || n % 4 != 0 || n > kRmsNormMaxColumns)
        return {false, "rms_norm_rows: rows must be positive and n a multiple of 4 up to " + std::to_string(kRmsNormMaxColumns)};
    if (x.count != (uint64_t) rows * (uint64_t) n || out.count != x.count || w.count != (uint64_t) n)
        return {false, "rms_norm_rows: the spans do not match rows and n"};
    float *px = nullptr, *pw = nullptr, *po = nullptr;
    Outcome why;
    if (!f32_address(d, x, "rms_norm_rows", px, why) || !f32_address(d, w, "rms_norm_rows", pw, why) ||
        !f32_address(d, out, "rms_norm_rows", po, why))
        return why;
    basalt::kernels::rms_norm_rows(px, pw, rows, n, eps, po, CudaDevice::stream_of(q));
    return {};
}

// C[M][N] = A[M][K] * B[N][K]^T: the row-major matrices are the column-major transposes, so cuBLAS computes
// C^T = B * A^T with B transposed (the same call as the vision encoder's gemm)
Outcome matmul_op(Device& d, Queue& q, const MatmulArgs& args) {
    if (Outcome o = cuda(d).bind(); !o.ok) return o;
    if (args.acc != Dtype::F32) return {false, "matmul: only an f32 accumulator is implemented"};
    if (args.M <= 0 || args.N <= 0 || args.K <= 0) return {false, "matmul: M, N and K must be positive"};
    if (args.a.count != (uint64_t) args.M * (uint64_t) args.K || args.b.count != (uint64_t) args.N * (uint64_t) args.K ||
        args.c.count != (uint64_t) args.M * (uint64_t) args.N)
        return {false, "matmul: the spans do not match M, N and K"};
    float *pa = nullptr, *pb = nullptr, *pc = nullptr;
    Outcome why;
    if (!f32_address(d, args.a, "matmul", pa, why) || !f32_address(d, args.b, "matmul", pb, why) || !f32_address(d, args.c, "matmul", pc, why))
        return why;
    cublasHandle_t handle = nullptr;
    if (Outcome o = cuda(d).blas(CudaDevice::stream_of(q), handle); !o.ok) return o;
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t s = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, args.N, args.M, args.K, &one, pb, CUDA_R_32F, args.K, pa, CUDA_R_32F, args.K,
                                          &zero, pc, CUDA_R_32F, args.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? Outcome{} : fail_blas("cublasGemmEx", s);
}

}  // namespace

const OpTable& cuda_op_table() {
    static const OpTable table = [] {
        OpTable t;
        t.scale = scale_op;
        t.add = add_op;
        t.mul = mul_op;
        t.silu = silu_op;
        t.rms_norm_rows = rms_norm_rows_op;
        t.matmul = matmul_op;
        return t;
    }();
    return table;
}

}  // namespace basalt::backend::cuda_detail
