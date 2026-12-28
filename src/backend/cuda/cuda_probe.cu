// src/backend/cuda/cuda_probe.cu - the probe's own kernels, so a probe checks that a kernel built for this build's
// architecture runs on this device and not that the engine's kernels do (an sm_89 card under an sm_121 build fails here
// with "no kernel image is available" and the probe says so).
#include "cuda_internal.hpp"

namespace basalt::backend::cuda_detail {

namespace {

constexpr int kThreads = 256;

__global__ void probe_scale_kernel(float* x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void probe_mul_kernel(float* dst, const float* src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= src[i];
}

unsigned grid_for(int64_t n) { return (unsigned) ((n + kThreads - 1) / kThreads); }

}  // namespace

cudaError_t cuda_scale_launch(float* x, int64_t n, float s, cudaStream_t stream) {
    if (x == nullptr || n <= 0) return cudaErrorInvalidValue;
    probe_scale_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n, s);
    return cudaGetLastError();
}

cudaError_t cuda_mul_launch(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    if (dst == nullptr || src == nullptr || n <= 0) return cudaErrorInvalidValue;
    probe_mul_kernel<<<grid_for(n), kThreads, 0, stream>>>(dst, src, n);
    return cudaGetLastError();
}

}  // namespace basalt::backend::cuda_detail
