// metal/src/poly/moe_i8.metal - Batched multi-expert INT8 MoE kernels for --moe-agg on Apple10 Metal 4
// Neural Accelerators (0 extra large memory: strictly reuses dq_store <= 64 MiB).
// Prepended by moe_i8.cpp with metal_stdlib + strata-quant-common.h (GGML_COMMON_DECL_METAL / IMPL_METAL) + dequant.metal.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ---- Kernel 1: Fused Gather + Per-Row INT8 Quantization (replaces gather_half + poly_half_to_i8_row for gu) --------
struct GatherI8RowArgs {
    device void* p[4];   // 0:src_x (half [n_tok, cols]), 1:tok_ids (int32 [sub_rows]), 2:dst_i8, 3:dst_s
    int cols, sub_rows, n_tok, pad;
};

kernel void poly_gather_i8_row(constant GatherI8RowArgs& a [[buffer(0)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.sub_rows)) return;
    const int tid_row = static_cast<device const int*>(a.p[1])[row];
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + row * ulong(a.cols);
    device float* dst_s = static_cast<device float*>(a.p[3]);
    if (tid_row < 0 || tid_row >= a.n_tok) {
        if (tid == 0u) dst_s[row] = 0.0f;
        for (uint k = uint(tid) * 16u; k < uint(a.cols); k += 4096u) {
            *reinterpret_cast<device uint4*>(dst_row + k) = uint4(0u);
        }
        return;
    }

    threadgroup float s_max[8];
    device const half* src_row = static_cast<device const half*>(a.p[0]) + ulong(tid_row) * ulong(a.cols);

    if (a.cols <= 4096) {
        const uint k0 = uint(tid) * 16u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
        float amax = 0.0f;
        if (k0 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k0);
            h0 = select(half4(0.0h), src[0], isfinite(src[0]));
            h1 = select(half4(0.0h), src[1], isfinite(src[1]));
            h2 = select(half4(0.0h), src[2], isfinite(src[2]));
            h3 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h0), abs(h1)), max(abs(h2), abs(h3)));
            amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < uint(a.cols)) {
            const char4 q0 = char4(clamp(rint(float4(h0) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(float4(h1) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(float4(h2) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(float4(h3) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    if (a.cols <= 8192) {
        const uint k0 = uint(tid) * 16u;
        const uint k1 = k0 + 4096u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
        half4 h4 = half4(0.0h), h5 = half4(0.0h), h6 = half4(0.0h), h7 = half4(0.0h);
        float amax = 0.0f;
        if (k0 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k0);
            h0 = select(half4(0.0h), src[0], isfinite(src[0]));
            h1 = select(half4(0.0h), src[1], isfinite(src[1]));
            h2 = select(half4(0.0h), src[2], isfinite(src[2]));
            h3 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h0), abs(h1)), max(abs(h2), abs(h3)));
            amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
        }
        if (k1 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k1);
            h4 = select(half4(0.0h), src[0], isfinite(src[0]));
            h5 = select(half4(0.0h), src[1], isfinite(src[1]));
            h6 = select(half4(0.0h), src[2], isfinite(src[2]));
            h7 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h4), abs(h5)), max(abs(h6), abs(h7)));
            amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < uint(a.cols)) {
            const char4 q0 = char4(clamp(rint(float4(h0) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(float4(h1) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(float4(h2) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(float4(h3) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        if (k1 < uint(a.cols)) {
            const char4 q4 = char4(clamp(rint(float4(h4) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q5 = char4(clamp(rint(float4(h5) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q6 = char4(clamp(rint(float4(h6) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q7 = char4(clamp(rint(float4(h7) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k1) =
                uint4(as_type<uint>(q4), as_type<uint>(q5), as_type<uint>(q6), as_type<uint>(q7));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.cols); k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 h0 = float4(src[0]);
        const float4 h1 = float4(src[1]);
        const float4 h2 = float4(src[2]);
        const float4 h3 = float4(src[3]);
        const float4 f0 = select(float4(0.0f), h0, isfinite(h0));
        const float4 f1 = select(float4(0.0f), h1, isfinite(h1));
        const float4 f2 = select(float4(0.0f), h2, isfinite(h2));
        const float4 f3 = select(float4(0.0f), h3, isfinite(h3));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.cols); k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 h0 = float4(src[0]);
        const float4 h1 = float4(src[1]);
        const float4 h2 = float4(src[2]);
        const float4 h3 = float4(src[3]);
        const float4 f0 = select(float4(0.0f), h0, isfinite(h0));
        const float4 f1 = select(float4(0.0f), h1, isfinite(h1));
        const float4 f2 = select(float4(0.0f), h2, isfinite(h2));
        const float4 f3 = select(float4(0.0f), h3, isfinite(h3));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

// ---- Fallback Half -> INT8 kernels (used for down when need_ex || gelu_ || situ_beta_ > 0) --------------------------
struct HalfToI8MoeArgs {
    device void* p[3];   // 0:src_half, 1:dst_i8, 2:dst_s
    int rows, cols;
};

kernel void poly_half_to_i8_k256_moe(constant HalfToI8MoeArgs& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    const uint ngrp = uint(a.cols >> 8);
    const ulong gid = ulong(tg.x) * 16ul + ulong(tid >> 4);
    if (gid >= ulong(a.rows) * ulong(ngrp)) return;
    const uint sub = uint(tid & 15u);
    device const half4* src = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.p[0]) + gid * 256ul + ulong(sub) * 16ul);
    const float4 h0 = float4(src[0]);
    const float4 h1 = float4(src[1]);
    const float4 h2 = float4(src[2]);
    const float4 h3 = float4(src[3]);
    const float4 f0 = select(float4(0.0f), h0, isfinite(h0));
    const float4 f1 = select(float4(0.0f), h1, isfinite(h1));
    const float4 f2 = select(float4(0.0f), h2, isfinite(h2));
    const float4 f3 = select(float4(0.0f), h3, isfinite(h3));
    const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    float amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    if (sub == 0u) static_cast<device float*>(a.p[2])[gid] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint4*>(static_cast<device int8_t*>(a.p[1]) + gid * 256ul + ulong(sub) * 16ul) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

kernel void poly_half_to_i8_row_moe(constant HalfToI8MoeArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.rows)) return;
    threadgroup float s_max[8];
    device const half* src_row = static_cast<device const half*>(a.p[0]) + row * ulong(a.cols);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[1]) + row * ulong(a.cols);
    if (a.cols <= 4096) {
        const uint k0 = uint(tid) * 16u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
        float amax = 0.0f;
        if (k0 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k0);
            h0 = select(half4(0.0h), src[0], isfinite(src[0]));
            h1 = select(half4(0.0h), src[1], isfinite(src[1]));
            h2 = select(half4(0.0h), src[2], isfinite(src[2]));
            h3 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h0), abs(h1)), max(abs(h2), abs(h3)));
            amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < uint(a.cols)) {
            const char4 q0 = char4(clamp(rint(float4(h0) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(float4(h1) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(float4(h2) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(float4(h3) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }
    if (a.cols <= 8192) {
        const uint k0 = uint(tid) * 16u;
        const uint k1 = k0 + 4096u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
        half4 h4 = half4(0.0h), h5 = half4(0.0h), h6 = half4(0.0h), h7 = half4(0.0h);
        float amax = 0.0f;
        if (k0 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k0);
            h0 = select(half4(0.0h), src[0], isfinite(src[0]));
            h1 = select(half4(0.0h), src[1], isfinite(src[1]));
            h2 = select(half4(0.0h), src[2], isfinite(src[2]));
            h3 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h0), abs(h1)), max(abs(h2), abs(h3)));
            amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
        }
        if (k1 < uint(a.cols)) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k1);
            h4 = select(half4(0.0h), src[0], isfinite(src[0]));
            h5 = select(half4(0.0h), src[1], isfinite(src[1]));
            h6 = select(half4(0.0h), src[2], isfinite(src[2]));
            h7 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h4), abs(h5)), max(abs(h6), abs(h7)));
            amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < uint(a.cols)) {
            const char4 q0 = char4(clamp(rint(float4(h0) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(float4(h1) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(float4(h2) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(float4(h3) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        if (k1 < uint(a.cols)) {
            const char4 q4 = char4(clamp(rint(float4(h4) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q5 = char4(clamp(rint(float4(h5) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q6 = char4(clamp(rint(float4(h6) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q7 = char4(clamp(rint(float4(h7) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k1) =
                uint4(as_type<uint>(q4), as_type<uint>(q5), as_type<uint>(q6), as_type<uint>(q7));
        }
        return;
    }
    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.cols); k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 h0 = float4(src[0]);
        const float4 h1 = float4(src[1]);
        const float4 h2 = float4(src[2]);
        const float4 h3 = float4(src[3]);
        const float4 f0 = select(float4(0.0f), h0, isfinite(h0));
        const float4 f1 = select(float4(0.0f), h1, isfinite(h1));
        const float4 f2 = select(float4(0.0f), h2, isfinite(h2));
        const float4 f3 = select(float4(0.0f), h3, isfinite(h3));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.cols); k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 h0 = float4(src[0]);
        const float4 h1 = float4(src[1]);
        const float4 h2 = float4(src[2]);
        const float4 h3 = float4(src[3]);
        const float4 f0 = select(float4(0.0f), h0, isfinite(h0));
        const float4 f1 = select(float4(0.0f), h1, isfinite(h1));
        const float4 f2 = select(float4(0.0f), h2, isfinite(h2));
        const float4 f3 = select(float4(0.0f), h3, isfinite(h3));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

// ---- Kernel 2: Batched Multi-Expert Dequant -> INT8 + Scales (row & k256) -------------------------------------------
struct DqMoeArgs {
    device void* p[6];   // 0:w_base, 1:at (int64*), 2:ptrs (uint64*), 3:w_i8, 4:ws, 5:bounds (optional int32*)
    ulong w_stride;
    ulong row_bytes;
    int nr, nc, m_chunk, pad;
};

static inline device const uchar* moe_expert_base(constant DqMoeArgs& a, uint e) {
    if (a.p[1]) {
        const long off = static_cast<device const long*>(a.p[1])[e];
        return static_cast<device const uchar*>(a.p[0]) + ulong(off);
    }
    if (a.p[2]) {
        const ulong addr = static_cast<device const ulong*>(a.p[2])[e];
        return reinterpret_cast<device const uchar*>(addr);
    }
    return static_cast<device const uchar*>(a.p[0]) + ulong(e) * a.w_stride;
}

template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void poly_dq_i8_k256_moe(constant DqMoeArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    const uint e = tg.y;
    if (e >= uint(a.m_chunk)) return;
    if (a.p[5]) {
        device const int* b = static_cast<device const int*>(a.p[5]);
        if (b[e + 1] <= b[e]) return;
    }
    const uint ngrp = uint(a.nc >> 8);
    const ulong total_blks = ulong(a.nr) * ulong(ngrp);
    const ulong gid = ulong(tg.x) * 16ul + ulong(tid >> 4);
    if (gid >= total_blks) return;
    device const uchar* w_e = moe_expert_base(a, e);
    if (!w_e) return;

    const uint sub = uint(tid & 15u);
    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid % ulong(ngrp));
    const uint k = (g << 8) + (sub << 4);
    float4x4 v;
    Deq(reinterpret_cast<device const Block*>(w_e + row * a.row_bytes) + k / QK,
        short((k % QK) / 16), v);
    const float4 f0 = select(float4(0.0f), v[0], isfinite(v[0]));
    const float4 f1 = select(float4(0.0f), v[1], isfinite(v[1]));
    const float4 f2 = select(float4(0.0f), v[2], isfinite(v[2]));
    const float4 f3 = select(float4(0.0f), v[3], isfinite(v[3]));
    const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    float amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    const ulong out_blk = ulong(e) * total_blks + gid;
    if (sub == 0u) static_cast<device float*>(a.p[4])[out_blk] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint4*>(static_cast<device int8_t*>(a.p[3]) + out_blk * 256ul + ulong(sub) * 16ul) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void poly_dq_i8_row_moe(constant DqMoeArgs& a [[buffer(0)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    const uint e = tg.y;
    if (row >= uint(a.nr) || e >= uint(a.m_chunk)) return;
    if (a.p[5]) {
        device const int* b = static_cast<device const int*>(a.p[5]);
        if (b[e + 1] <= b[e]) return;
    }
    device const uchar* w_e = moe_expert_base(a, e);
    if (!w_e) return;

    threadgroup float s_max[8];
    device const uchar* w_row = w_e + ulong(row) * a.row_bytes;
    const ulong out_row = ulong(e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[3]) + out_row * ulong(a.nc);

    if (a.nc <= 4096) {
        const uint k = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k < uint(a.nc)) {
            float4x4 v;
            Deq(reinterpret_cast<device const Block*>(w_row) + k / QK, short((k % QK) / 16), v);
            f0 = select(float4(0.0f), v[0], isfinite(v[0]));
            f1 = select(float4(0.0f), v[1], isfinite(v[1]));
            f2 = select(float4(0.0f), v[2], isfinite(v[2]));
            f3 = select(float4(0.0f), v[3], isfinite(v[3]));
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[4])[out_row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k < uint(a.nc)) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.nc); k += 4096u) {
        float4x4 v;
        Deq(reinterpret_cast<device const Block*>(w_row) + k / QK, short((k % QK) / 16), v);
        const float4 f0 = select(float4(0.0f), v[0], isfinite(v[0]));
        const float4 f1 = select(float4(0.0f), v[1], isfinite(v[1]));
        const float4 f2 = select(float4(0.0f), v[2], isfinite(v[2]));
        const float4 f3 = select(float4(0.0f), v[3], isfinite(v[3]));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[4])[out_row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.nc); k += 4096u) {
        float4x4 v;
        Deq(reinterpret_cast<device const Block*>(w_row) + k / QK, short((k % QK) / 16), v);
        const float4 f0 = select(float4(0.0f), v[0], isfinite(v[0]));
        const float4 f1 = select(float4(0.0f), v[1], isfinite(v[1]));
        const float4 f2 = select(float4(0.0f), v[2], isfinite(v[2]));
        const float4 f3 = select(float4(0.0f), v[3], isfinite(v[3]));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

static inline uint moe_q8_rescale_pack4(char4 c, float sc) {
    return as_type<uint>(char4(clamp(rint(float4(c) * sc), float4(-127.0f), float4(127.0f))));
}

// 3-tier fast path for Q8_0 (matches mm.metal poly_dq_i8_row_q8_0: <=4096 1-pass, <=8192 1-pass, >8192 2-pass)
kernel void poly_dq_i8_row_moe_q8_0(constant DqMoeArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    const uint e = tg.y;
    if (row >= uint(a.nr) || e >= uint(a.m_chunk)) return;
    if (a.p[5]) {
        device const int* b = static_cast<device const int*>(a.p[5]);
        if (b[e + 1] <= b[e]) return;
    }
    device const uchar* w_e = moe_expert_base(a, e);
    if (!w_e) return;

    threadgroup float s_max[8];
    device const block_q8_0* w_row = reinterpret_cast<device const block_q8_0*>(w_e + ulong(row) * a.row_bytes);
    const ulong out_row = ulong(e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[3]) + out_row * ulong(a.nc);
    const uint nb = uint(a.nc >> 5);

    if (a.nc <= 4096) {
        const uint nhalf = uint(a.nc >> 4);
        float d = 0.0f;
        char4 c0 = char4(0), c1 = char4(0), c2 = char4(0), c3 = char4(0);
        float amax = 0.0f;
        if (uint(tid) < nhalf) {
            const uint b = uint(tid) >> 1u;
            const uint half_idx = uint(tid) & 1u;
            device const block_q8_0* blk = w_row + b;
            d = float(blk->d);
            if (!isfinite(d)) d = 0.0f;
            device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs + half_idx * 16u);
            const ushort4 u0 = ushort4(wp[0]);
            const ushort4 u1 = ushort4(wp[1]);
            c0 = as_type<char4>(u0.xy);
            c1 = as_type<char4>(u0.zw);
            c2 = as_type<char4>(u1.xy);
            c3 = as_type<char4>(u1.zw);
            short4 m4 = max(max(abs(short4(c0)), abs(short4(c1))), max(abs(short4(c2)), abs(short4(c3))));
            const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
            amax = fabs(d) * float(qmax);
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[4])[out_row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (uint(tid) < nhalf) {
            float sc = d * inv;
            if (!isfinite(sc)) sc = 0.0f;
            *reinterpret_cast<device uint4*>(dst_row + uint(tid) * 16u) =
                uint4(moe_q8_rescale_pack4(c0, sc), moe_q8_rescale_pack4(c1, sc),
                      moe_q8_rescale_pack4(c2, sc), moe_q8_rescale_pack4(c3, sc));
        }
        return;
    }

    if (a.nc <= 8192) {
        float d = 0.0f;
        char4 c0 = char4(0), c1 = char4(0), c2 = char4(0), c3 = char4(0);
        char4 c4 = char4(0), c5 = char4(0), c6 = char4(0), c7 = char4(0);
        float amax = 0.0f;
        if (uint(tid) < nb) {
            device const block_q8_0* blk = w_row + uint(tid);
            d = float(blk->d);
            if (!isfinite(d)) d = 0.0f;
            device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs);
            const ushort4 u0 = ushort4(wp[0]);
            const ushort4 u1 = ushort4(wp[1]);
            const ushort4 u2 = ushort4(wp[2]);
            const ushort4 u3 = ushort4(wp[3]);
            c0 = as_type<char4>(u0.xy);
            c1 = as_type<char4>(u0.zw);
            c2 = as_type<char4>(u1.xy);
            c3 = as_type<char4>(u1.zw);
            c4 = as_type<char4>(u2.xy);
            c5 = as_type<char4>(u2.zw);
            c6 = as_type<char4>(u3.xy);
            c7 = as_type<char4>(u3.zw);
            short4 m4 = max(max(abs(short4(c0)), abs(short4(c1))), max(abs(short4(c2)), abs(short4(c3))));
            m4 = max(m4, max(max(abs(short4(c4)), abs(short4(c5))), max(abs(short4(c6)), abs(short4(c7)))));
            const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
            amax = fabs(d) * float(qmax);
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[4])[out_row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (uint(tid) < nb) {
            float sc = d * inv;
            if (!isfinite(sc)) sc = 0.0f;
            device uint4* dst = reinterpret_cast<device uint4*>(dst_row + uint(tid) * 32u);
            dst[0] = uint4(moe_q8_rescale_pack4(c0, sc), moe_q8_rescale_pack4(c1, sc),
                           moe_q8_rescale_pack4(c2, sc), moe_q8_rescale_pack4(c3, sc));
            dst[1] = uint4(moe_q8_rescale_pack4(c4, sc), moe_q8_rescale_pack4(c5, sc),
                           moe_q8_rescale_pack4(c6, sc), moe_q8_rescale_pack4(c7, sc));
        }
        return;
    }

    float amax = 0.0f;
    for (uint b = uint(tid); b < nb; b += 256u) {
        device const block_q8_0* blk = w_row + b;
        float d = float(blk->d);
        if (!isfinite(d)) d = 0.0f;
        device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs);
        const ushort4 u0 = ushort4(wp[0]);
        const ushort4 u1 = ushort4(wp[1]);
        const ushort4 u2 = ushort4(wp[2]);
        const ushort4 u3 = ushort4(wp[3]);
        const char4 c0 = as_type<char4>(u0.xy);
        const char4 c1 = as_type<char4>(u0.zw);
        const char4 c2 = as_type<char4>(u1.xy);
        const char4 c3 = as_type<char4>(u1.zw);
        const char4 c4 = as_type<char4>(u2.xy);
        const char4 c5 = as_type<char4>(u2.zw);
        const char4 c6 = as_type<char4>(u3.xy);
        const char4 c7 = as_type<char4>(u3.zw);
        short4 m4 = max(max(abs(short4(c0)), abs(short4(c1))), max(abs(short4(c2)), abs(short4(c3))));
        m4 = max(m4, max(max(abs(short4(c4)), abs(short4(c5))), max(abs(short4(c6)), abs(short4(c7)))));
        const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
        amax = max(amax, fabs(d) * float(qmax));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[4])[out_row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint b = uint(tid); b < nb; b += 256u) {
        device const block_q8_0* blk = w_row + b;
        float d = float(blk->d);
        if (!isfinite(d)) d = 0.0f;
        float sc = d * inv;
        if (!isfinite(sc)) sc = 0.0f;
        device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs);
        const ushort4 u0 = ushort4(wp[0]);
        const ushort4 u1 = ushort4(wp[1]);
        const ushort4 u2 = ushort4(wp[2]);
        const ushort4 u3 = ushort4(wp[3]);
        const char4 c0 = as_type<char4>(u0.xy);
        const char4 c1 = as_type<char4>(u0.zw);
        const char4 c2 = as_type<char4>(u1.xy);
        const char4 c3 = as_type<char4>(u1.zw);
        const char4 c4 = as_type<char4>(u2.xy);
        const char4 c5 = as_type<char4>(u2.zw);
        const char4 c6 = as_type<char4>(u3.xy);
        const char4 c7 = as_type<char4>(u3.zw);
        device uint4* dst = reinterpret_cast<device uint4*>(dst_row + b * 32u);
        dst[0] = uint4(moe_q8_rescale_pack4(c0, sc), moe_q8_rescale_pack4(c1, sc),
                       moe_q8_rescale_pack4(c2, sc), moe_q8_rescale_pack4(c3, sc));
        dst[1] = uint4(moe_q8_rescale_pack4(c4, sc), moe_q8_rescale_pack4(c5, sc),
                       moe_q8_rescale_pack4(c6, sc), moe_q8_rescale_pack4(c7, sc));
    }
}

#define MOE_DQ_K256(name, QK) \
    template [[host_name("poly_dq_i8_k256_moe_" #name)]] \
    kernel decltype(poly_dq_i8_k256_moe<block_##name, QK, dequantize_##name<float4x4>>) \
    poly_dq_i8_k256_moe<block_##name, QK, dequantize_##name<float4x4>>;
#define MOE_DQ_BOTH(name, QK) \
    MOE_DQ_K256(name, QK) \
    template [[host_name("poly_dq_i8_row_moe_" #name)]] \
    kernel decltype(poly_dq_i8_row_moe<block_##name, QK, dequantize_##name<float4x4>>) \
    poly_dq_i8_row_moe<block_##name, QK, dequantize_##name<float4x4>>;

MOE_DQ_BOTH(q4_K, 256)
MOE_DQ_BOTH(q5_K, 256)
MOE_DQ_BOTH(q6_K, 256)
MOE_DQ_K256(q8_0, 32)
MOE_DQ_BOTH(iq3_xxs, 256)
MOE_DQ_BOTH(iq3_s, 256)
MOE_DQ_BOTH(iq2_xxs, 256)
MOE_DQ_BOTH(iq2_xs, 256)
MOE_DQ_BOTH(iq2_s, 256)

// ---- Kernel 4: Fused SwiGLU + Clamp -> INT8 + Scales (row & k256; zero mq2_ FP16 round-trip) ------------------------
struct SwigluI8Args {
    device void* p[3];   // 0:gu_f32 ([sub_rows, 2*ff]), 1:dst_i8 ([sub_rows, ff]), 2:dst_s
    int ff, sub_rows;
    float limit;
    int pad;
};

static inline float4 swiglu_clamp_f4(float4 g, float4 u, float limit, bool do_clamp) {
    if (do_clamp) {
        g = min(g, float4(limit));
        u = clamp(u, float4(-limit), float4(limit));
    }
    const float4 res = (g / (1.0f + exp(-g))) * u;
    return select(float4(0.0f), res, isfinite(res));
}

kernel void poly_swiglu_clamp_i8_row(constant SwigluI8Args& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.sub_rows)) return;
    threadgroup float s_max[8];
    const ulong ff = ulong(a.ff);
    device const float* g_row = static_cast<device const float*>(a.p[0]) + row * (2ul * ff);
    device const float* u_row = g_row + ff;
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[1]) + row * ff;
    const bool do_clamp = (a.limit > 0.0f && isfinite(a.limit));

    if (a.ff <= 4096) {
        const uint k = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k < uint(a.ff)) {
            device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
            device const float4* up = reinterpret_cast<device const float4*>(u_row + k);
            f0 = swiglu_clamp_f4(gp[0], up[0], a.limit, do_clamp);
            f1 = swiglu_clamp_f4(gp[1], up[1], a.limit, do_clamp);
            f2 = swiglu_clamp_f4(gp[2], up[2], a.limit, do_clamp);
            f3 = swiglu_clamp_f4(gp[3], up[3], a.limit, do_clamp);
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k < uint(a.ff)) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.ff); k += 4096u) {
        device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
        device const float4* up = reinterpret_cast<device const float4*>(u_row + k);
        const float4 f0 = swiglu_clamp_f4(gp[0], up[0], a.limit, do_clamp);
        const float4 f1 = swiglu_clamp_f4(gp[1], up[1], a.limit, do_clamp);
        const float4 f2 = swiglu_clamp_f4(gp[2], up[2], a.limit, do_clamp);
        const float4 f3 = swiglu_clamp_f4(gp[3], up[3], a.limit, do_clamp);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.ff); k += 4096u) {
        device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
        device const float4* up = reinterpret_cast<device const float4*>(u_row + k);
        const float4 f0 = swiglu_clamp_f4(gp[0], up[0], a.limit, do_clamp);
        const float4 f1 = swiglu_clamp_f4(gp[1], up[1], a.limit, do_clamp);
        const float4 f2 = swiglu_clamp_f4(gp[2], up[2], a.limit, do_clamp);
        const float4 f3 = swiglu_clamp_f4(gp[3], up[3], a.limit, do_clamp);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

kernel void poly_swiglu_clamp_i8_k256(constant SwigluI8Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    const uint ngrp = uint(a.ff >> 8);
    const ulong gid = ulong(tg.x) * 16ul + ulong(tid >> 4);
    if (gid >= ulong(a.sub_rows) * ulong(ngrp)) return;
    const uint sub = uint(tid & 15u);
    const ulong row = gid / ulong(ngrp);
    const uint gblk = uint(gid % ulong(ngrp));
    const uint k = (gblk << 8) + (sub << 4);
    const ulong ff = ulong(a.ff);
    const bool do_clamp = (a.limit > 0.0f && isfinite(a.limit));
    device const float* g_row = static_cast<device const float*>(a.p[0]) + row * (2ul * ff);
    device const float4* gp = reinterpret_cast<device const float4*>(g_row + k);
    device const float4* up = reinterpret_cast<device const float4*>(g_row + ff + k);
    const float4 f0 = swiglu_clamp_f4(gp[0], up[0], a.limit, do_clamp);
    const float4 f1 = swiglu_clamp_f4(gp[1], up[1], a.limit, do_clamp);
    const float4 f2 = swiglu_clamp_f4(gp[2], up[2], a.limit, do_clamp);
    const float4 f3 = swiglu_clamp_f4(gp[3], up[3], a.limit, do_clamp);
    const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    float amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    if (sub == 0u) static_cast<device float*>(a.p[2])[gid] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint4*>(static_cast<device int8_t*>(a.p[1]) + gid * 256ul + ulong(sub) * 16ul) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

// ---- Kernel 3: Batched Multi-Expert INT8 GEMM via Metal 4 matmul2d (row & k256) -------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct GemmI8MoeArgs {
    device void* p[6];   // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:y, 5:bounds
    int nr, nc, ld, m_chunk;
};

template<int TM, int TN>
kernel void poly_gemm_i8_row_moe(constant GemmI8MoeArgs& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]]) {
    const int e = int(tg.z);
    if (e >= a.m_chunk) return;
    device const int* bounds = static_cast<device const int*>(a.p[5]);
    const int b0 = bounds[e];
    const int b1 = bounds[e + 1];
    const int m_e = b1 - b0;
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    if (m_e <= 0 || m0 >= m_e || n0 >= a.nr) return;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]) + ulong(b0) * ulong(a.nc),
        dextents<int32_t, 2>(a.nc, m_e));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]) + ulong(e) * ulong(a.nr) * ulong(a.nc),
        dextents<int32_t, 2>(a.nc, a.nr));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);

    device const float* As = static_cast<device const float*>(a.p[2]) + ulong(b0);
    device const float* Bs = static_cast<device const float*>(a.p[3]) + ulong(e) * ulong(a.nr);
    device float* C = static_cast<device float*>(a.p[4]) + ulong(b0) * ulong(a.ld);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int gm = m0 + int(ix[1]);
            const int gn = n0 + int(ix[0]);
            if (gm < m_e && gn < a.nr) {
                C[ulong(gm) * ulong(a.ld) + ulong(gn)] = float(ci[i]) * (As[gm] * Bs[gn]);
            }
        }
    }
}

template<int TM, int TN>
kernel void poly_gemm_i8_k256_moe(constant GemmI8MoeArgs& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const int e = int(tg.z);
    if (e >= a.m_chunk) return;
    device const int* bounds = static_cast<device const int*>(a.p[5]);
    const int b0 = bounds[e];
    const int b1 = bounds[e + 1];
    const int m_e = b1 - b0;
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    if (m_e <= 0 || m0 >= m_e || n0 >= a.nr) return;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]) + ulong(b0) * ulong(a.nc),
        dextents<int32_t, 2>(a.nc, m_e));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]) + ulong(e) * ulong(a.nr) * ulong(a.nc),
        dextents<int32_t, 2>(a.nc, a.nr));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint ngrp = uint(a.nc >> 8);
    device const float* As = static_cast<device const float*>(a.p[2]) + ulong(b0) * ulong(ngrp);
    device const float* Bs = static_cast<device const float*>(a.p[3]) + ulong(e) * ulong(a.nr) * ulong(ngrp);
    device float* C = static_cast<device float*>(a.p[4]) + ulong(b0) * ulong(a.ld);

    threadgroup float s_as[TM];
    threadgroup float s_bs[TN];
    constexpr uint16_t kMaxCap = uint16_t((TM * TN) / 128);
    const uint16_t cap = ci.get_capacity();
    if (cap <= kMaxCap) {
        float acc[kMaxCap];
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        for (int k0 = 0, g = 0; k0 < a.nc; k0 += 256, ++g) {
            if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < TM) {
                const int gm = m0 + int(tid);
                s_as[tid] = (gm < m_e) ? As[ulong(gm) * ulong(ngrp) + ulong(g)] : 0.0f;
            }
            if (int(tid) < TN) {
                const int gn = n0 + int(tid);
                s_bs[tid] = (gn < a.nr) ? Bs[ulong(gn) * ulong(ngrp) + ulong(g)] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA.slice(k0, m0);
            auto mB = tB.slice(k0, n0);
            op.run(mA, mB, ci);
            for (uint16_t i = 0; i < cap; ++i) {
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    acc[i] = fma(float(ci[i]), s_as[ix[1]] * s_bs[ix[0]], acc[i]);
                }
            }
        }
        for (uint16_t i = 0; i < cap; ++i) {
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                const int gm = m0 + int(ix[1]);
                const int gn = n0 + int(ix[0]);
                if (gm < m_e && gn < a.nr) {
                    C[ulong(gm) * ulong(a.ld) + ulong(gn)] = acc[i];
                }
            }
        }
    } else {
        for (int k0 = 0, g = 0; k0 < a.nc; k0 += 256, ++g) {
            if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < TM) {
                const int gm = m0 + int(tid);
                s_as[tid] = (gm < m_e) ? As[ulong(gm) * ulong(ngrp) + ulong(g)] : 0.0f;
            }
            if (int(tid) < TN) {
                const int gn = n0 + int(tid);
                s_bs[tid] = (gn < a.nr) ? Bs[ulong(gn) * ulong(ngrp) + ulong(g)] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA.slice(k0, m0);
            auto mB = tB.slice(k0, n0);
            op.run(mA, mB, ci);
            for (uint16_t i = 0; i < cap; ++i) {
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    const int gm = m0 + int(ix[1]);
                    const int gn = n0 + int(ix[0]);
                    if (gm < m_e && gn < a.nr) {
                        device float* dst = C + ulong(gm) * ulong(a.ld) + ulong(gn);
                        const float sc = s_as[ix[1]] * s_bs[ix[0]];
                        *dst = (g == 0) ? (float(ci[i]) * sc) : fma(float(ci[i]), sc, *dst);
                    }
                }
            }
        }
    }
}

template [[host_name("poly_gemm_i8_row_moe_128_64")]] kernel decltype(poly_gemm_i8_row_moe<128, 64>) poly_gemm_i8_row_moe<128, 64>;
template [[host_name("poly_gemm_i8_row_moe_64_64")]] kernel decltype(poly_gemm_i8_row_moe<64, 64>) poly_gemm_i8_row_moe<64, 64>;
template [[host_name("poly_gemm_i8_k256_moe_128_64")]] kernel decltype(poly_gemm_i8_k256_moe<128, 64>) poly_gemm_i8_k256_moe<128, 64>;
template [[host_name("poly_gemm_i8_k256_moe_64_64")]] kernel decltype(poly_gemm_i8_k256_moe<64, 64>) poly_gemm_i8_k256_moe<64, 64>;
#endif
