// src/poly/poly_pdl.hpp - Programmatic Dependent Launch (PDL) helpers for strata-poly CUDA kernels.
//
// Self-contained header inside src/poly/ (zero dependency on strata_kernels, 0-byte diff to upstream Strata core).
// On CUDA 12.3+ sm_90+ (e.g. RTX 5060 Laptop sm_120) inside a capturing stream when `poly_pdl_scope()` is enabled
// (opt-in STRATA_POLY_DF2_PDL=1), `poly_launch_pdl` attaches `cudaLaunchAttributeProgrammaticStreamSerialization`
// whenever the kernel binary is sm_90+ and every predecessor in the capture graph is a kernel node.
// On sm_89 and older, on HIP, or when `poly_pdl_scope()` is false (default), this compiles/dispatches to an
// ordinary kernel launch and `poly_pdl_wait()` / `poly_pdl_trigger()` are no-ops.
#pragma once

#include <cuda_runtime.h>

#include <mutex>
#include <utility>
#include <vector>

namespace strata::poly {

/// Thread-local PDL scope flag for strata-poly kernels (defined in kernels.cu).
bool& poly_pdl_scope();

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void poly_pdl_wait() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void poly_pdl_trigger() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

#if !defined(__HIPCC__)
inline bool poly_pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel;
    (void) stream;
    return false;
#else
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen) {
            if (e.first.first == kernel && e.first.second == dev) {
                found = true;
                ok = e.second;
                break;
            }
        }
        if (!found) {
            int major = 0;
            cudaFuncAttributes fa{};
            ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9 &&
                 cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            (void) cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }

    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

template <typename... KArgs, typename... Args>
inline void poly_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                            Args&&... args) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    if (poly_pdl_scope() && poly_pdl_launch_ok(reinterpret_cast<const void*>(kernel), stream)) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(static_cast<KArgs>(args)...);
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::poly
