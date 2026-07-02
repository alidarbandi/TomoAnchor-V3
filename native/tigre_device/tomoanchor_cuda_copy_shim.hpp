#pragma once

#include <cuda_runtime.h>

static inline bool tomoanchor_is_cuda_pointer(const void* ptr) {
    if (ptr == nullptr) {
        return false;
    }
    cudaPointerAttributes attr;
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
#if CUDART_VERSION >= 10000
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
#else
    return attr.memoryType == cudaMemoryTypeDevice;
#endif
}

static inline cudaMemcpyKind tomoanchor_resolve_copy_kind(const void* dst, const void* src, cudaMemcpyKind requested) {
    if (tomoanchor_is_cuda_pointer(dst) || tomoanchor_is_cuda_pointer(src)) {
        return cudaMemcpyDefault;
    }
    return requested;
}

static inline cudaError_t tomoanchor_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
    return cudaMemcpyAsync(dst, src, count, tomoanchor_resolve_copy_kind(dst, src, kind), stream);
}

static inline cudaError_t tomoanchor_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return cudaMemcpy(dst, src, count, tomoanchor_resolve_copy_kind(dst, src, kind));
}

static inline cudaMemcpy3DParms tomoanchor_resolve_copy_3d_params(cudaMemcpy3DParms params) {
    if (tomoanchor_is_cuda_pointer(params.dstPtr.ptr) || tomoanchor_is_cuda_pointer(params.srcPtr.ptr)) {
        params.kind = cudaMemcpyDefault;
    }
    return params;
}

static inline cudaError_t tomoanchor_cudaMemcpy3D(const cudaMemcpy3DParms* params) {
    cudaMemcpy3DParms resolved = tomoanchor_resolve_copy_3d_params(*params);
    return cudaMemcpy3D(&resolved);
}

static inline cudaError_t tomoanchor_cudaMemcpy3DAsync(const cudaMemcpy3DParms* params, cudaStream_t stream) {
    cudaMemcpy3DParms resolved = tomoanchor_resolve_copy_3d_params(*params);
    return cudaMemcpy3DAsync(&resolved, stream);
}

static inline cudaError_t tomoanchor_cudaMemcpy3DAsync(const cudaMemcpy3DParms* params) {
    cudaMemcpy3DParms resolved = tomoanchor_resolve_copy_3d_params(*params);
    return cudaMemcpy3DAsync(&resolved);
}

static inline cudaError_t tomoanchor_cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    if (tomoanchor_is_cuda_pointer(ptr)) {
        return cudaSuccess;
    }
    return cudaHostRegister(ptr, size, flags);
}

static inline cudaError_t tomoanchor_cudaHostUnregister(void* ptr) {
    if (tomoanchor_is_cuda_pointer(ptr)) {
        return cudaSuccess;
    }
    return cudaHostUnregister(ptr);
}

#define cudaMemcpyAsync tomoanchor_cudaMemcpyAsync
#define cudaMemcpy tomoanchor_cudaMemcpy
#define cudaMemcpy3D tomoanchor_cudaMemcpy3D
#define cudaMemcpy3DAsync tomoanchor_cudaMemcpy3DAsync
#define cudaHostRegister tomoanchor_cudaHostRegister
#define cudaHostUnregister tomoanchor_cudaHostUnregister
