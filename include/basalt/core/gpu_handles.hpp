// include/basalt/core/gpu_handles.hpp - the GPU runtime's handle types, for shared headers.
//
// A CUDA build includes the runtime. A build without CUDA (BASALT_NO_CUDA) gets the two handle names as opaque pointers and
// nothing else: shared code can hold and pass a handle, and a call into the runtime does not compile. Do not add functions,
// error codes or constants here: such a call has to stop the build, not pass it.
#pragma once

#ifndef BASALT_NO_CUDA
#include <cuda_runtime.h>
#else
struct CUstream_st;
struct CUevent_st;
using cudaStream_t = CUstream_st*;
using cudaEvent_t = CUevent_st*;
#endif
