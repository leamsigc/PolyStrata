// metal/src/poly/gr_mpp_i8.metal - Apple10 Metal 4 prefill Gated Residual kernels:
//   - poly_a10_gr_{write_}norm_half_4s{_xn}: 1-TG-per-row 4-stream register-resident RMSNorm (+optional write) -> FP16 mqx_
//   - poly_a10_gr_{write_}norm_half_4s_i8{_xn}: dual-output RMSNorm -> FP16 mqx_ + row-INT8 (X_i8, Xs) in DqStore
//   - poly_a10_gr_{split_}silu_h / _i8_k256: (split +) scaled SiLU -> FP16 or K=256 INT8 (reusing gr_lo_ / gr_lo_inj_)
//   - poly_a10_dequant_q8_0{_k8}_to_{half,i8_k256}: Q8_0 / TileQ8_0_K8 w_up -> FP16 or K=256 INT8 (reusing gr_gate_)
//   - poly_a10_gr_up_gate_mean_mpp_{f16,i8,i8_v2}: fused 4-stream Metal 4 MPP up-projection + sigmoid + mqx_ gate-mean -> out_mixed
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kGrHalfMax = 65504.0f;

struct GrMppNorm4sArgs {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device float* xn_out;
    device half* mq_out;
    device float* inv_out;
    int n_embd;
    int rows;
    float eps;
    uint pad;
};
static_assert(sizeof(GrMppNorm4sArgs) == 72, "GrMppNorm4sArgs size mismatch");

struct GrMppSiluArgs {
    device const float* src;
    device half* lo_h;
    device float* out_inj;
    int hc_lr;
    int hc;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppSiluArgs) == 40, "GrMppSiluArgs size mismatch");

struct GrMppDqArgs {
    device const uchar* w_q8;
    device half* dst_h;
    ulong row_bytes;
    int no;
    int ni;
};
static_assert(sizeof(GrMppDqArgs) == 32, "GrMppDqArgs size mismatch");

struct GrMppUpArgs {
    device half* lo_h;
    device half* w_up_h;
    device const half* xn_h;
    device float* out_mixed;
    int n_embd;
    int hc_lr;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppUpArgs) == 48, "GrMppUpArgs size mismatch");

struct GrMppNorm4sI8Args {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device float* xn_out;
    device half* mq_out;
    device float* inv_out;
    device int8_t* x_i8_out;
    device float* xs_out;
    int n_embd;
    int rows;
    float eps;
    uint pad;
};
static_assert(sizeof(GrMppNorm4sI8Args) == 88, "GrMppNorm4sI8Args size mismatch");

struct GrMppSiluI8Args {
    device const float* src;
    device int8_t* lo_i8;
    device float* lo_s;
    device float* out_inj;
    int hc_lr;
    int hc;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppSiluI8Args) == 48, "GrMppSiluI8Args size mismatch");

struct GrMppDqI8Args {
    device const uchar* w_q8;
    device int8_t* dst_i8;
    device float* dst_s;
    ulong row_bytes;
    int no;
    int ni;
};
static_assert(sizeof(GrMppDqI8Args) == 40, "GrMppDqI8Args size mismatch");

struct GrMppUpI8Args {
    device int8_t* lo_i8;
    device const float* lo_s;
    device int8_t* w_up_i8;
    device const float* w_up_s;
    device const half* xn_h;
    device float* out_mixed;
    int n_embd;
    int hc_lr;
    int rows;
    uint pad;
};
static_assert(sizeof(GrMppUpI8Args) == 64, "GrMppUpI8Args size mismatch");

// ---- 1. Rank #5: 1-TG-per-Row 4-Stream Register-Resident RMSNorm (+ Optional Residual Write) -> FP16 mqx_ ----
// Requires hc == 4, (n_embd & 3) == 0, n_embd <= 2048 (n4 <= 512 -> 2 float4s/thread -> 32 regs for 4 streams).
// Grid: {rows, 1, 1}, Threads: 256 (8 simdgroups).
template <bool WRITE_PREV, bool NO_XN>
kernel void poly_a10_gr_norm_half_4s_kernel(constant GrMppNorm4sArgs& a [[buffer(0)]],
                                            uint t [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 s_part[8];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong n4_u = ulong(n4);
    const ulong row_base4 = ulong(t) * 4ul * n4_u;

    device float4* r0 = reinterpret_cast<device float4*>(a.r_io) + row_base4;
    device float4* r1 = r0 + n4_u;
    device float4* r2 = r0 + 2ul * n4_u;
    device float4* r3 = r0 + 3ul * n4_u;

    device const float4* bo4 = WRITE_PREV
        ? (reinterpret_cast<device const float4*>(a.block_out) + ulong(t) * n4_u)
        : nullptr;

    float4 gwt = float4(0.0f);
    if (WRITE_PREV) {
        device const float* pinj = a.prev_inj + ulong(t) * 4ul;
        const float4 p4 = float4(pinj[0], pinj[1], pinj[2], pinj[3]);
        gwt = 2.0f / (1.0f + exp(-p4 * 0.25f));
    }

    float4 v0_0 = float4(0.0f), v1_0 = float4(0.0f), v2_0 = float4(0.0f), v3_0 = float4(0.0f);
    float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    float4 ss = float4(0.0f);

    const uint i4_0 = tid;
    if (i4_0 < n4) {
        float4 x0 = r0[i4_0];
        float4 x1 = r1[i4_0];
        float4 x2 = r2[i4_0];
        float4 x3 = r3[i4_0];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_0];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_0] = x0;
            r1[i4_0] = x1;
            r2[i4_0] = x2;
            r3[i4_0] = x3;
        }
        v0_0 = x0; v1_0 = x1; v2_0 = x2; v3_0 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const uint i4_1 = tid + 256u;
    if (i4_1 < n4) {
        float4 x0 = r0[i4_1];
        float4 x1 = r1[i4_1];
        float4 x2 = r2[i4_1];
        float4 x3 = r3[i4_1];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_1];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_1] = x0;
            r1[i4_1] = x1;
            r2[i4_1] = x2;
            r3[i4_1] = x3;
        }
        v0_1 = x0; v1_1 = x1; v2_1 = x2; v3_1 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const float4 wsum = float4(simd_sum(ss.x), simd_sum(ss.y), simd_sum(ss.z), simd_sum(ss.w));
    if ((tid & 31u) == 0u) s_part[tid >> 5u] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                          + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float4 rs = rsqrt(total_ss / float(n_embd) + float4(a.eps));

    if (NO_XN && tid == 0u) {
        device float* inv = a.inv_out + ulong(t) * 4ul;
        inv[0] = rs.x;
        inv[1] = rs.y;
        inv[2] = rs.z;
        inv[3] = rs.w;
    }

    device const float4* wn0 = reinterpret_cast<device const float4*>(a.w_norm);
    device const float4* wn1 = wn0 + n4_u;
    device const float4* wn2 = wn0 + 2ul * n4_u;
    device const float4* wn3 = wn0 + 3ul * n4_u;

    device half4* mq0 = reinterpret_cast<device half4*>(a.mq_out) + row_base4;
    device half4* mq1 = mq0 + n4_u;
    device half4* mq2 = mq0 + 2ul * n4_u;
    device half4* mq3 = mq0 + 3ul * n4_u;

    device float4* xn0 = NO_XN ? nullptr : (reinterpret_cast<device float4*>(a.xn_out) + row_base4);
    device float4* xn1 = NO_XN ? nullptr : (xn0 + n4_u);
    device float4* xn2 = NO_XN ? nullptr : (xn0 + 2ul * n4_u);
    device float4* xn3 = NO_XN ? nullptr : (xn0 + 3ul * n4_u);

    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);

    if (i4_0 < n4) {
        const float4 y0 = (v0_0 * rs.x) * wn0[i4_0];
        const float4 y1 = (v1_0 * rs.y) * wn1[i4_0];
        const float4 y2 = (v2_0 * rs.z) * wn2[i4_0];
        const float4 y3 = (v3_0 * rs.w) * wn3[i4_0];
        if (!NO_XN) {
            xn0[i4_0] = y0;
            xn1[i4_0] = y1;
            xn2[i4_0] = y2;
            xn3[i4_0] = y3;
        }
        mq0[i4_0] = half4(clamp(y0, lo_c, hi_c));
        mq1[i4_0] = half4(clamp(y1, lo_c, hi_c));
        mq2[i4_0] = half4(clamp(y2, lo_c, hi_c));
        mq3[i4_0] = half4(clamp(y3, lo_c, hi_c));
    }

    if (i4_1 < n4) {
        const float4 y0 = (v0_1 * rs.x) * wn0[i4_1];
        const float4 y1 = (v1_1 * rs.y) * wn1[i4_1];
        const float4 y2 = (v2_1 * rs.z) * wn2[i4_1];
        const float4 y3 = (v3_1 * rs.w) * wn3[i4_1];
        if (!NO_XN) {
            xn0[i4_1] = y0;
            xn1[i4_1] = y1;
            xn2[i4_1] = y2;
            xn3[i4_1] = y3;
        }
        mq0[i4_1] = half4(clamp(y0, lo_c, hi_c));
        mq1[i4_1] = half4(clamp(y1, lo_c, hi_c));
        mq2[i4_1] = half4(clamp(y2, lo_c, hi_c));
        mq3[i4_1] = half4(clamp(y3, lo_c, hi_c));
    }
}

template [[host_name("poly_a10_gr_norm_half_4s_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<false, false>) poly_a10_gr_norm_half_4s_kernel<false, false>;
template [[host_name("poly_a10_gr_norm_half_4s")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<false, true>) poly_a10_gr_norm_half_4s_kernel<false, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<true, false>) poly_a10_gr_norm_half_4s_kernel<true, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s")]]
kernel decltype(poly_a10_gr_norm_half_4s_kernel<true, true>) poly_a10_gr_norm_half_4s_kernel<true, true>;

// ---- 2. Step A: (Split +) Scaled SiLU -> FP16 lo_h (non-aliasing reuse of gr_lo_ / gr_lo_inj_) ----
// Grid: {ceil(rows / 4), 1, 1}, Threads: 256 (4 rows/TG, 64 threads/row).
template <bool SPLIT>
kernel void poly_a10_gr_silu_h_kernel(constant GrMppSiluArgs& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg * 4u + (tid >> 6u);
    if (row >= uint(a.rows)) return;
    const uint lane64 = tid & 63u;
    const int hc_lr = a.hc_lr;
    const int hc = a.hc;
    const float inv_hc = 1.0f / float(hc);
    const ulong src_stride = SPLIT ? ulong(hc_lr + hc) : ulong(hc_lr);

    device const float* src = a.src + ulong(row) * src_stride;
    device half4* dst4 = reinterpret_cast<device half4*>(a.lo_h + ulong(row) * ulong(hc_lr));

    if (SPLIT) {
        if (lane64 < uint(hc) && a.out_inj != nullptr) {
            a.out_inj[ulong(row) * ulong(hc) + ulong(lane64)] = src[ulong(hc_lr) + ulong(lane64)];
        }
    }

    const uint n4 = uint(hc_lr) >> 2u;
    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);
    for (uint i4 = lane64; i4 < n4; i4 += 64u) {
        const float4 s4 = float4(*reinterpret_cast<device const packed_float4*>(src + ulong(i4) * 4ul));
        const float4 v = s4 * inv_hc;
        const float4 y = v / (1.0f + exp(-v));
        dst4[i4] = half4(clamp(y, lo_c, hi_c));
    }
}

template [[host_name("poly_a10_gr_split_silu_h")]]
kernel decltype(poly_a10_gr_silu_h_kernel<true>) poly_a10_gr_silu_h_kernel<true>;
template [[host_name("poly_a10_gr_silu_h")]]
kernel decltype(poly_a10_gr_silu_h_kernel<false>) poly_a10_gr_silu_h_kernel<false>;

// ---- 3. Step B: Fast Q8_0 -> FP16 Weight Dequantization (reusing gr_gate_) ----
// 1 thread per 32-element Q8_0 block (34 bytes -> 64 bytes FP16).
// Grid: {ceil(no * (ni / 32) / 256), 1, 1}, Threads: 256.
kernel void poly_a10_dequant_q8_0_to_half(constant GrMppDqArgs& a [[buffer(0)]],
                                          uint gid [[thread_position_in_grid]]) {
    const uint nb = uint(a.ni) >> 5u;
    const ulong total_blks = ulong(a.no) * ulong(nb);
    if (ulong(gid) >= total_blks) return;

    const ulong row = ulong(gid) / ulong(nb);
    const uint blk = uint(ulong(gid) % ulong(nb));
    device const uchar* bl = a.w_q8 + row * a.row_bytes + ulong(blk) * 34ul;
    const half d = *reinterpret_cast<device const half*>(bl);
    device const packed_char4* qs = reinterpret_cast<device const packed_char4*>(bl + 2u);
    device half4* dst = reinterpret_cast<device half4*>(a.dst_h + row * ulong(a.ni) + ulong(blk << 5u));
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = half4(char4(qs[i])) * d;
    }
}

// ---- 4. Step C (Rank #1): Fused 4-Stream Metal 4 MPP Up-Projection + Sigmoid Gate-Mean ----
// Eliminates 128 MiB FP32 gr_gate_ write/read round-trip and 128 MiB r_io re-read by keeping each stream's
// [32, 64] gate tile in 8 KiB TGSM and fusing sigmoid + FP16 mqx_ (xn_h) reduction directly into float4 regs.
// Grid: {ceil(n_embd / 64), ceil(rows / 32), 1}, Threads: 128 (execution_simdgroups<4>).
kernel void poly_a10_gr_up_gate_mean_mpp_f16(constant GrMppUpArgs& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    const int c0 = int(tg.x) * 64;
    const int r0 = int(tg.y) * 32;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    threadgroup float4 s_gate_v[32 * 16];  // 8 KiB TGSM (16-byte aligned for float4 loads)
    threadgroup float* s_gate = reinterpret_cast<threadgroup float*>(s_gate_v);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        s_gate, dextents<int32_t, 2>(64, 32));

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_h, dextents<int32_t, 2>(a.hc_lr, a.rows));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_h, dextents<int32_t, 2>(a.hc_lr, a.n_embd));

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, float>();

    const uint r_local = uint(tid) >> 4u;    // 0..7
    const uint c4_local = uint(tid) & 15u;   // 0..15 (16 float4 cols = 64 cols)
    const int col = c0 + int(c4_local) * 4;
    const bool col_valid = (col < a.n_embd);

    float4 mix[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const ulong stream_w_elems = ulong(a.n_embd) * ulong(a.hc_lr);
    const ulong ne = ulong(a.n_embd);

    for (int s = 0; s < 4; ++s) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_s(
            a.w_up_h + ulong(s) * stream_w_elems,
            dextents<int32_t, 2>(a.hc_lr, a.n_embd));

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (int k0 = 0; k0 < a.hc_lr; k0 += 32) {
            auto mA = tLo.slice(k0, r0);
            auto mB = tW_s.slice(k0, c0);
            op.run(mA, mB, acc);
        }

        acc.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col_valid) {
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r_tile = int(r_local) + ri * 8;
                const int row = r0 + r_tile;
                if (row < a.rows) {
                    const float4 g4 = s_gate_v[r_tile * 16 + int(c4_local)];
                    const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                    const half4 xh4 = *reinterpret_cast<device const half4*>(a.xn_h + x_idx);
                    const float4 sig = 1.0f / (1.0f + exp(-clamp(g4, float4(-80.0f), float4(80.0f))));
                    mix[ri] = fma(float4(xh4), sig, mix[ri]);
                }
            }
        }

        if (s < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (col_valid) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < 4; ++ri) {
            const int r_tile = int(r_local) + ri * 8;
            const int row = r0 + r_tile;
            if (row < a.rows) {
                const ulong out_idx = ulong(row) * ne + ulong(col);
                *reinterpret_cast<device float4*>(a.out_mixed + out_idx) = 0.25f * mix[ri];
            }
        }
    }
}

// ---- 5. Dual-Output 4-Stream RMSNorm -> FP16 mqx_ + Row-INT8 (X_i8, Xs) (STRATA_METAL_GR_PREFILL_I8=1) ----
// Bit-exact with poly_a10_gr_{write_}norm_half_4s followed by poly_half_to_i8_row.
// Grid: {rows, 1, 1}, Threads: 256 (8 simdgroups).
static inline uint gr_h4_to_i8_pack(half4 h, float inv) {
    const char4 q = char4(clamp(rint(float4(h) * inv), float4(-127.0f), float4(127.0f)));
    return as_type<uint>(q);
}

template <bool WRITE_PREV, bool NO_XN>
kernel void poly_a10_gr_norm_half_4s_i8_kernel(constant GrMppNorm4sI8Args& a [[buffer(0)]],
                                               uint t [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 s_part[8];
    threadgroup float s_max[8];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong n4_u = ulong(n4);
    const ulong row_base4 = ulong(t) * 4ul * n4_u;

    device float4* r0 = reinterpret_cast<device float4*>(a.r_io) + row_base4;
    device float4* r1 = r0 + n4_u;
    device float4* r2 = r0 + 2ul * n4_u;
    device float4* r3 = r0 + 3ul * n4_u;

    device const float4* bo4 = WRITE_PREV
        ? (reinterpret_cast<device const float4*>(a.block_out) + ulong(t) * n4_u)
        : nullptr;

    float4 gwt = float4(0.0f);
    if (WRITE_PREV) {
        device const float* pinj = a.prev_inj + ulong(t) * 4ul;
        const float4 p4 = float4(pinj[0], pinj[1], pinj[2], pinj[3]);
        gwt = 2.0f / (1.0f + exp(-p4 * 0.25f));
    }

    float4 v0_0 = float4(0.0f), v1_0 = float4(0.0f), v2_0 = float4(0.0f), v3_0 = float4(0.0f);
    float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    float4 ss = float4(0.0f);

    const uint i4_0 = tid;
    if (i4_0 < n4) {
        float4 x0 = r0[i4_0];
        float4 x1 = r1[i4_0];
        float4 x2 = r2[i4_0];
        float4 x3 = r3[i4_0];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_0];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_0] = x0;
            r1[i4_0] = x1;
            r2[i4_0] = x2;
            r3[i4_0] = x3;
        }
        v0_0 = x0; v1_0 = x1; v2_0 = x2; v3_0 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const uint i4_1 = tid + 256u;
    if (i4_1 < n4) {
        float4 x0 = r0[i4_1];
        float4 x1 = r1[i4_1];
        float4 x2 = r2[i4_1];
        float4 x3 = r3[i4_1];
        if (WRITE_PREV) {
            const float4 bo = bo4[i4_1];
            x0 = fma(bo, gwt.x, x0);
            x1 = fma(bo, gwt.y, x1);
            x2 = fma(bo, gwt.z, x2);
            x3 = fma(bo, gwt.w, x3);
            r0[i4_1] = x0;
            r1[i4_1] = x1;
            r2[i4_1] = x2;
            r3[i4_1] = x3;
        }
        v0_1 = x0; v1_1 = x1; v2_1 = x2; v3_1 = x3;
        ss.x += dot(x0, x0);
        ss.y += dot(x1, x1);
        ss.z += dot(x2, x2);
        ss.w += dot(x3, x3);
    }

    const float4 wsum = float4(simd_sum(ss.x), simd_sum(ss.y), simd_sum(ss.z), simd_sum(ss.w));
    if ((tid & 31u) == 0u) s_part[tid >> 5u] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                          + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float4 rs = rsqrt(total_ss / float(n_embd) + float4(a.eps));

    if (NO_XN && tid == 0u) {
        device float* inv = a.inv_out + ulong(t) * 4ul;
        inv[0] = rs.x;
        inv[1] = rs.y;
        inv[2] = rs.z;
        inv[3] = rs.w;
    }

    device const float4* wn0 = reinterpret_cast<device const float4*>(a.w_norm);
    device const float4* wn1 = wn0 + n4_u;
    device const float4* wn2 = wn0 + 2ul * n4_u;
    device const float4* wn3 = wn0 + 3ul * n4_u;

    device half4* mq0 = reinterpret_cast<device half4*>(a.mq_out) + row_base4;
    device half4* mq1 = mq0 + n4_u;
    device half4* mq2 = mq0 + 2ul * n4_u;
    device half4* mq3 = mq0 + 3ul * n4_u;

    device float4* xn0 = NO_XN ? nullptr : (reinterpret_cast<device float4*>(a.xn_out) + row_base4);
    device float4* xn1 = NO_XN ? nullptr : (xn0 + n4_u);
    device float4* xn2 = NO_XN ? nullptr : (xn0 + 2ul * n4_u);
    device float4* xn3 = NO_XN ? nullptr : (xn0 + 3ul * n4_u);

    const float4 lo_c = float4(-kGrHalfMax);
    const float4 hi_c = float4(kGrHalfMax);

    half4 h0_0 = half4(0.0h), h1_0 = half4(0.0h), h2_0 = half4(0.0h), h3_0 = half4(0.0h);
    half4 h0_1 = half4(0.0h), h1_1 = half4(0.0h), h2_1 = half4(0.0h), h3_1 = half4(0.0h);
    float amax = 0.0f;

    if (i4_0 < n4) {
        const float4 y0 = (v0_0 * rs.x) * wn0[i4_0];
        const float4 y1 = (v1_0 * rs.y) * wn1[i4_0];
        const float4 y2 = (v2_0 * rs.z) * wn2[i4_0];
        const float4 y3 = (v3_0 * rs.w) * wn3[i4_0];
        if (!NO_XN) {
            xn0[i4_0] = y0;
            xn1[i4_0] = y1;
            xn2[i4_0] = y2;
            xn3[i4_0] = y3;
        }
        const half4 m0 = half4(clamp(y0, lo_c, hi_c));
        const half4 m1 = half4(clamp(y1, lo_c, hi_c));
        const half4 m2 = half4(clamp(y2, lo_c, hi_c));
        const half4 m3 = half4(clamp(y3, lo_c, hi_c));
        mq0[i4_0] = m0;
        mq1[i4_0] = m1;
        mq2[i4_0] = m2;
        mq3[i4_0] = m3;
        h0_0 = select(half4(0.0h), m0, isfinite(m0));
        h1_0 = select(half4(0.0h), m1, isfinite(m1));
        h2_0 = select(half4(0.0h), m2, isfinite(m2));
        h3_0 = select(half4(0.0h), m3, isfinite(m3));
        const half4 a4 = max(max(abs(h0_0), abs(h1_0)), max(abs(h2_0), abs(h3_0)));
        amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }

    if (i4_1 < n4) {
        const float4 y0 = (v0_1 * rs.x) * wn0[i4_1];
        const float4 y1 = (v1_1 * rs.y) * wn1[i4_1];
        const float4 y2 = (v2_1 * rs.z) * wn2[i4_1];
        const float4 y3 = (v3_1 * rs.w) * wn3[i4_1];
        if (!NO_XN) {
            xn0[i4_1] = y0;
            xn1[i4_1] = y1;
            xn2[i4_1] = y2;
            xn3[i4_1] = y3;
        }
        const half4 m0 = half4(clamp(y0, lo_c, hi_c));
        const half4 m1 = half4(clamp(y1, lo_c, hi_c));
        const half4 m2 = half4(clamp(y2, lo_c, hi_c));
        const half4 m3 = half4(clamp(y3, lo_c, hi_c));
        mq0[i4_1] = m0;
        mq1[i4_1] = m1;
        mq2[i4_1] = m2;
        mq3[i4_1] = m3;
        h0_1 = select(half4(0.0h), m0, isfinite(m0));
        h1_1 = select(half4(0.0h), m1, isfinite(m1));
        h2_1 = select(half4(0.0h), m2, isfinite(m2));
        h3_1 = select(half4(0.0h), m3, isfinite(m3));
        const half4 a4 = max(max(abs(h0_1), abs(h1_1)), max(abs(h2_1), abs(h3_1)));
        amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
    }

    const float sg_max = simd_max(amax);
    if ((tid & 31u) == 0u) s_max[tid >> 5u] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float row_max = max(max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3])),
                              max(max(s_max[4], s_max[5]), max(s_max[6], s_max[7])));
    if (tid == 0u) a.xs_out[t] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    device uint* q0 = reinterpret_cast<device uint*>(a.x_i8_out) + row_base4;
    device uint* q1 = q0 + n4_u;
    device uint* q2 = q0 + 2ul * n4_u;
    device uint* q3 = q0 + 3ul * n4_u;

    if (i4_0 < n4) {
        q0[i4_0] = gr_h4_to_i8_pack(h0_0, inv);
        q1[i4_0] = gr_h4_to_i8_pack(h1_0, inv);
        q2[i4_0] = gr_h4_to_i8_pack(h2_0, inv);
        q3[i4_0] = gr_h4_to_i8_pack(h3_0, inv);
    }

    if (i4_1 < n4) {
        q0[i4_1] = gr_h4_to_i8_pack(h0_1, inv);
        q1[i4_1] = gr_h4_to_i8_pack(h1_1, inv);
        q2[i4_1] = gr_h4_to_i8_pack(h2_1, inv);
        q3[i4_1] = gr_h4_to_i8_pack(h3_1, inv);
    }
}

template [[host_name("poly_a10_gr_norm_half_4s_i8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, false>) poly_a10_gr_norm_half_4s_i8_kernel<false, false>;
template [[host_name("poly_a10_gr_norm_half_4s_i8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<false, true>) poly_a10_gr_norm_half_4s_i8_kernel<false, true>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8_xn")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, false>) poly_a10_gr_norm_half_4s_i8_kernel<true, false>;
template [[host_name("poly_a10_gr_write_norm_half_4s_i8")]]
kernel decltype(poly_a10_gr_norm_half_4s_i8_kernel<true, true>) poly_a10_gr_norm_half_4s_i8_kernel<true, true>;

// ---- 6. Step A1: Zero-Barrier, Zero-TGSM (Split +) Scaled SiLU -> K=256 INT8 + Scales ----
// Grid: {ceil(rows * (hc_lr / 256) / 8), 1, 1}, Threads: 256 (8 simdgroups, 1 SG = 32 lanes per 256-elem group).
template <bool SPLIT>
kernel void poly_a10_gr_silu_i8_k256_kernel(constant GrMppSiluI8Args& a [[buffer(0)]],
                                            uint tg [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.hc_lr >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.rows) * ulong(ngrp)) return;

    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid - row * ulong(ngrp));
    const ulong src_stride = SPLIT ? ulong(a.hc_lr + a.hc) : ulong(a.hc_lr);
    device const float* src_row = a.src + row * src_stride;

    if (SPLIT && g == 0u && uint(lane) < uint(a.hc) && a.out_inj != nullptr) {
        a.out_inj[row * ulong(a.hc) + ulong(lane)] = src_row[ulong(a.hc_lr) + ulong(lane)];
    }

    device const float* src_g = src_row + ulong(g) * 256ul + ulong(lane) * 8ul;
    const float4 s0 = float4(*reinterpret_cast<device const packed_float4*>(src_g));
    const float4 s1 = float4(*reinterpret_cast<device const packed_float4*>(src_g + 4u));

    const float inv_hc = 1.0f / float(a.hc);
    const float4 v0 = s0 * inv_hc;
    const float4 v1 = s1 * inv_hc;
    float4 y0 = v0 / (1.0f + exp(-v0));
    float4 y1 = v1 / (1.0f + exp(-v1));
    y0 = select(float4(0.0f), y0, isfinite(y0));
    y1 = select(float4(0.0f), y1, isfinite(y1));

    const float4 a4 = max(abs(y0), abs(y1));
    float amax = max(max(a4[0], a4[1]), max(a4[2], a4[3]));
    amax = simd_max(amax);
    if (lane == 0u) a.lo_s[gid] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    const char4 q0 = char4(clamp(rint(y0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(y1 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint2*>(a.lo_i8 + gid * 256ul + ulong(lane) * 8ul) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
}

template [[host_name("poly_a10_gr_split_silu_i8_k256")]]
kernel decltype(poly_a10_gr_silu_i8_k256_kernel<true>) poly_a10_gr_silu_i8_k256_kernel<true>;
template [[host_name("poly_a10_gr_silu_i8_k256")]]
kernel decltype(poly_a10_gr_silu_i8_k256_kernel<false>) poly_a10_gr_silu_i8_k256_kernel<false>;

// ---- 7. Step A2: Zero-Barrier, Zero-TGSM Q8_0 / TileQ8_0_K8 -> K=256 INT8 + Scales ----
// Grid: {ceil(no * (ni / 256) / 8), 1, 1}, Threads: 256 (1 SG = 32 lanes per 256-elem group, 4 lanes/block).
static inline uint gr_q8_rescale_pack4(char4 q, float sc) {
    const char4 r = char4(clamp(rint(float4(q) * sc), float4(-127.0f), float4(127.0f)));
    return as_type<uint>(r);
}

kernel void poly_a10_dequant_q8_0_to_i8_k256(constant GrMppDqI8Args& a [[buffer(0)]],
                                             uint tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;

    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid - row * ulong(ngrp));
    const uint blk = uint(lane) >> 2u;   // 0..7 (32-elem Q8_0 block within 256-elem group)
    const uint sub = uint(lane) & 3u;    // 0..3 (8-elem chunk within 32-elem block)

    device const uchar* bl = a.w_q8 + row * a.row_bytes + ulong((g << 3u) + blk) * 34ul;
    float d = float(*reinterpret_cast<device const half*>(bl));
    if (!isfinite(d)) d = 0.0f;
    device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bl + 2u + sub * 8u);
    const char4 c0 = char4(qp[0]);
    const char4 c1 = char4(qp[1]);

    const short4 m4 = max(abs(short4(c0)), abs(short4(c1)));
    const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
    float amax = fabs(d) * float(qmax);
    amax = simd_max(amax);
    if (lane == 0u) a.dst_s[gid] = amax * (1.0f / 127.0f);

    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    float sc = d * inv;
    if (!isfinite(sc)) sc = 0.0f;
    *reinterpret_cast<device uint2*>(a.dst_i8 + gid * 256ul + ulong(lane) * 8ul) =
        uint2(gr_q8_rescale_pack4(c0, sc), gr_q8_rescale_pack4(c1, sc));
}

// PlanarPackFormat::Q8_0_K8 layout (repack.metal):
// Each 256-elem tile is 272 B = 16 uint4s (tile[4*p + q], p=0..3, q=0..3) + 8 half scales d8[0..7].
//   tile[4*p + q].xy -> blk = 2*p   (elems blk*32 + 4*q .. +3, blk*32 + 16 + 4*q .. +3)
//   tile[4*p + q].zw -> blk = 2*p+1 (elems blk*32 + 4*q .. +3, blk*32 + 16 + 4*q .. +3)
kernel void poly_a10_dequant_q8_0_k8_to_i8_k256(constant GrMppDqI8Args& a [[buffer(0)]],
                                                uint tg [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg) * 8ul + ulong(sg);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;

    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w_q8 + gid * 272ul);
    device const half* d8 = reinterpret_cast<device const half*>(tile + 16);

    const uint blk = uint(lane) >> 2u;    // 0..7
    const uint q = uint(lane) & 3u;       // 0..3
    const uint p = blk >> 1u;             // 0..3
    const uint is_hi = blk & 1u;          // 0..1
    const uint word = (p << 2u) + q;      // 0..15

    const uint2 u2 = reinterpret_cast<device const uint2*>(tile)[(word << 1u) + is_hi];
    const char4 c0 = as_type<char4>(u2.x);
    const char4 c1 = as_type<char4>(u2.y);

    float d = float(d8[blk]);
    if (!isfinite(d)) d = 0.0f;

    const short4 m4 = max(abs(short4(c0)), abs(short4(c1)));
    const int qmax = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
    float amax = fabs(d) * float(qmax);
    amax = simd_max(amax);
    if (lane == 0u) a.dst_s[gid] = amax * (1.0f / 127.0f);

    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    float sc = d * inv;
    if (!isfinite(sc)) sc = 0.0f;

    device uint* dst_u = reinterpret_cast<device uint*>(a.dst_i8 + gid * 256ul);
    dst_u[(blk << 3u) + q] = gr_q8_rescale_pack4(c0, sc);
    dst_u[(blk << 3u) + 4u + q] = gr_q8_rescale_pack4(c1, sc);
}

// ---- 8. Step A3: Zero-TGSM, Zero-Barrier INT8 MPP Up-Projection + Sigmoid Gate-Mean ----
// Grid: {ceil(n_embd / 64), ceil(rows / 64), 1}, Threads: 128 (4 SGs = 2x2 of 32x32x256 execution_simdgroup).
kernel void poly_a10_gr_up_gate_mean_mpp_i8(constant GrMppUpI8Args& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const int sgm = int(sg) >> 1;
    const int sgn = int(sg) & 1;
    const int r0 = int(tg.y) * 64 + sgm * 32;
    const int c0 = int(tg.x) * 64 + sgn * 32;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_i8, dextents<int32_t, 2>(a.hc_lr, a.rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_i8, dextents<int32_t, 2>(a.hc_lr, a.n_embd));
    constexpr auto desc = matmul2d_descriptor(32, 32, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint ngrp = uint(a.hc_lr >> 8);
    const ulong ne = ulong(a.n_embd);
    const ulong stream_w_elems = ne * ulong(a.hc_lr);
    const ulong stream_ws_elems = ne * ulong(ngrp);

    bool fast_layout = (ci.get_capacity() == 32);
    ushort m_idx[4] = {0, 0, 0, 0};
    ushort n_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (fast_layout) {
        constexpr uint16_t m_src[4] = {0, 4, 16, 20};
        constexpr uint16_t n_src[8] = {0, 1, 2, 3, 8, 9, 10, 11};
        for (uint16_t k = 0; k < 4; ++k) {
            if (!ci.is_valid_element(m_src[k])) { fast_layout = false; break; }
            const auto ix = ci.get_multidimensional_index(m_src[k]);
            if (uint(ix[1]) >= 32u) { fast_layout = false; break; }
            m_idx[k] = ushort(ix[1]);
        }
        if (fast_layout) {
            for (uint16_t k = 0; k < 8; ++k) {
                if (!ci.is_valid_element(n_src[k])) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(n_src[k]);
                if (uint(ix[0]) >= 32u) { fast_layout = false; break; }
                n_idx[k] = ushort(ix[0]);
            }
        }
        if (fast_layout) {
            for (uint16_t i = 0; i < 32; ++i) {
                if (!ci.is_valid_element(i)) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(i);
                const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                if (uint(ix[0]) >= 32u || uint(ix[1]) >= 32u ||
                    ushort(ix[1]) != m_idx[mi] || ushort(ix[0]) != n_idx[ni]) {
                    fast_layout = false;
                    break;
                }
            }
        }
    }
    fast_layout = simd_all(fast_layout);

    if (fast_layout) {
        float mix[32];
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32; ++i) mix[i] = 0.0f;

        if (ngrp == 1u) {
            const float sa_l = (r0 + int(lane) < a.rows) ? a.lo_s[ulong(r0 + int(lane))] : 0.0f;
            const float sa[4] = {
                simd_shuffle(sa_l, m_idx[0]), simd_shuffle(sa_l, m_idx[1]),
                simd_shuffle(sa_l, m_idx[2]), simd_shuffle(sa_l, m_idx[3])
            };
            auto mA = tLo.slice(0, r0);
            for (int s = 0; s < 4; ++s) {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                    a.w_up_i8 + ulong(s) * stream_w_elems,
                    dextents<int32_t, 2>(a.hc_lr, a.n_embd));
                const float sw_l = (c0 + int(lane) < a.n_embd)
                    ? a.w_up_s[ulong(s) * ne + ulong(c0 + int(lane))] : 0.0f;
                auto mB = tW_s.slice(0, c0);
                op.run(mA, mB, ci);
                const float sw[8] = {
                    simd_shuffle(sw_l, n_idx[0]), simd_shuffle(sw_l, n_idx[1]),
                    simd_shuffle(sw_l, n_idx[2]), simd_shuffle(sw_l, n_idx[3]),
                    simd_shuffle(sw_l, n_idx[4]), simd_shuffle(sw_l, n_idx[5]),
                    simd_shuffle(sw_l, n_idx[6]), simd_shuffle(sw_l, n_idx[7])
                };
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) {
                    const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                    const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                    const int row = r0 + int(m_idx[mi]);
                    const int col = c0 + int(n_idx[ni]);
                    if (row < a.rows && col < a.n_embd) {
                        const float g_val = float(ci[i]) * (sa[mi] * sw[ni]);
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_val, -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[i] = fma(float(a.xn_h[x_idx]), sig, mix[i]);
                    }
                }
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                    a.w_up_i8 + ulong(s) * stream_w_elems,
                    dextents<int32_t, 2>(a.hc_lr, a.n_embd));
                device const float* ws_s = a.w_up_s + ulong(s) * stream_ws_elems;
                float g_acc[32];
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) g_acc[i] = 0.0f;
                for (int k0 = 0, g = 0; k0 < a.hc_lr; k0 += 256, ++g) {
                    const float sa_l = (r0 + int(lane) < a.rows)
                        ? a.lo_s[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                    const float sw_l = (c0 + int(lane) < a.n_embd)
                        ? ws_s[ulong(c0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                    auto mA = tLo.slice(k0, r0);
                    auto mB = tW_s.slice(k0, c0);
                    op.run(mA, mB, ci);
                    const float sa[4] = {
                        simd_shuffle(sa_l, m_idx[0]), simd_shuffle(sa_l, m_idx[1]),
                        simd_shuffle(sa_l, m_idx[2]), simd_shuffle(sa_l, m_idx[3])
                    };
                    const float sw[8] = {
                        simd_shuffle(sw_l, n_idx[0]), simd_shuffle(sw_l, n_idx[1]),
                        simd_shuffle(sw_l, n_idx[2]), simd_shuffle(sw_l, n_idx[3]),
                        simd_shuffle(sw_l, n_idx[4]), simd_shuffle(sw_l, n_idx[5]),
                        simd_shuffle(sw_l, n_idx[6]), simd_shuffle(sw_l, n_idx[7])
                    };
#pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < 32; ++i) {
                        const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                        const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                        g_acc[i] = fma(float(ci[i]), sa[mi] * sw[ni], g_acc[i]);
                    }
                }
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < 32; ++i) {
                    const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                    const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                    const int row = r0 + int(m_idx[mi]);
                    const int col = c0 + int(n_idx[ni]);
                    if (row < a.rows && col < a.n_embd) {
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_acc[i], -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[i] = fma(float(a.xn_h[x_idx]), sig, mix[i]);
                    }
                }
            }
        }

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32; ++i) {
            const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
            const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
            const int row = r0 + int(m_idx[mi]);
            const int col = c0 + int(n_idx[ni]);
            if (row < a.rows && col < a.n_embd) {
                a.out_mixed[ulong(row) * ne + ulong(col)] = 0.25f * mix[i];
            }
        }
        return;
    }

    // Generic non-divergent simd_shuffle fallback for unknown cooperative tensor layouts (chunked by 32 elements).
    const uint16_t cap = ci.get_capacity();
    for (uint16_t base_i = 0; base_i < cap; base_i += 32) {
        const uint16_t chunk = min(uint16_t(32), uint16_t(cap - base_i));
        float mix[32];
        for (uint16_t j = 0; j < chunk; ++j) mix[j] = 0.0f;
        for (int s = 0; s < 4; ++s) {
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
                a.w_up_i8 + ulong(s) * stream_w_elems,
                dextents<int32_t, 2>(a.hc_lr, a.n_embd));
            device const float* ws_s = a.w_up_s + ulong(s) * stream_ws_elems;
            float g_acc[32];
            for (uint16_t j = 0; j < chunk; ++j) g_acc[j] = 0.0f;
            for (int k0 = 0, g = 0; k0 < a.hc_lr; k0 += 256, ++g) {
                const float sa_l = (r0 + int(lane) < a.rows)
                    ? a.lo_s[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                const float sw_l = (c0 + int(lane) < a.n_embd)
                    ? ws_s[ulong(c0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
                auto mA = tLo.slice(k0, r0);
                auto mB = tW_s.slice(k0, c0);
                op.run(mA, mB, ci);
                for (uint16_t j = 0; j < chunk; ++j) {
                    const uint16_t i = uint16_t(base_i + j);
                    const bool valid = ci.is_valid_element(i);
                    int ix0 = 0, ix1 = 0;
                    if (valid) {
                        const auto ix = ci.get_multidimensional_index(i);
                        ix0 = int(ix[0]);
                        ix1 = int(ix[1]);
                    }
                    const float sa = simd_shuffle(sa_l, ushort(ix1));
                    const float sw = simd_shuffle(sw_l, ushort(ix0));
                    if (valid) g_acc[j] = fma(float(ci[i]), sa * sw, g_acc[j]);
                }
            }
            for (uint16_t j = 0; j < chunk; ++j) {
                const uint16_t i = uint16_t(base_i + j);
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    const int row = r0 + int(ix[1]);
                    const int col = c0 + int(ix[0]);
                    if (row < a.rows && col < a.n_embd) {
                        const float sig = 1.0f / (1.0f + exp(-clamp(g_acc[j], -80.0f, 80.0f)));
                        const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                        mix[j] = fma(float(a.xn_h[x_idx]), sig, mix[j]);
                    }
                }
            }
        }
        for (uint16_t j = 0; j < chunk; ++j) {
            const uint16_t i = uint16_t(base_i + j);
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                const int row = r0 + int(ix[1]);
                const int col = c0 + int(ix[0]);
                if (row < a.rows && col < a.n_embd) {
                    a.out_mixed[ulong(row) * ne + ulong(col)] = 0.25f * mix[j];
                }
            }
        }
    }
}

// ---- 9. STRATA_METAL_GR_PREFILL_I8_V2=1 (default OFF):
// 4-SG 64x64x256 TGSM-staged INT8 MPP Up-Projection + Sigmoid Gate-Mean V2 (hc_lr == 256).
// Uses 16 KiB TGSM s_gate4[64 * 16], 8-wide uint4 loads of xn_h, and clamped fast::exp2 sigmoid.
// Grid: {ceil(n_embd / 64), ceil(rows / 64), 1}, Threads: 128 (execution_simdgroups<4>).
kernel void poly_a10_gr_up_gate_mean_mpp_i8_v2(constant GrMppUpI8Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               ushort tid [[thread_index_in_threadgroup]]) {
    const int c0 = int(tg.x) * 64;
    const int r0 = int(tg.y) * 64;
    if (r0 >= a.rows || c0 >= a.n_embd) return;

    threadgroup int4 s_gate4[64 * 16];  // 16 KiB TGSM (64x64 int32, 16-byte aligned)
    threadgroup int32_t* s_gate = reinterpret_cast<threadgroup int32_t*>(s_gate4);
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tGate(
        s_gate, dextents<int32_t, 2>(64, 64));

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_i8, dextents<int32_t, 2>(256, a.rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
        a.w_up_i8, dextents<int32_t, 2>(256, a.n_embd));
    constexpr auto desc = matmul2d_descriptor(64, 64, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tLo.slice(0, r0);
    auto mB0 = tW0.slice(0, c0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint r_loc = uint(tid) >> 3u;   // 0..15
    const uint c8_loc = uint(tid) & 7u;   // 0..7 (8-col chunks = 64 cols)
    const int col = c0 + int(c8_loc) * 8;
    const bool col_valid = (col + 7 < a.n_embd);

    float lo_s_reg[4];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 4; ++ri) {
        const int row = r0 + int(r_loc) + ri * 16;
        lo_s_reg[ri] = (row < a.rows) ? a.lo_s[ulong(row)] : 0.0f;
    }

    float4 mix0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 mix1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const ulong ne = ulong(a.n_embd);
    const ulong stream_w_elems = ne * 256ul;
    constexpr float kNegLog2E = -1.4426950408889634f;

    for (int s = 0; s < 4; ++s) {
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW_s(
            a.w_up_i8 + ulong(s) * stream_w_elems,
            dextents<int32_t, 2>(256, a.n_embd));
        auto mB = tW_s.slice(0, c0);
        op.run(mA, mB, ci);
        ci.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col_valid) {
            device const float4* ws4p = reinterpret_cast<device const float4*>(
                a.w_up_s + ulong(s) * ne + ulong(col));
            const float4 ws0 = ws4p[0];
            const float4 ws1 = ws4p[1];
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r_tile = int(r_loc) + ri * 16;
                const int row = r0 + r_tile;
                if (row < a.rows) {
                    const int b4 = r_tile * 16 + int(c8_loc) * 2;
                    const float4 g0 = float4(s_gate4[b4]) * (lo_s_reg[ri] * ws0);
                    const float4 g1 = float4(s_gate4[b4 + 1]) * (lo_s_reg[ri] * ws1);
                    const float4 gc0 = clamp(g0, float4(-80.0f), float4(80.0f));
                    const float4 gc1 = clamp(g1, float4(-80.0f), float4(80.0f));
                    const float4 sig0 = 1.0f / (1.0f + fast::exp2(gc0 * kNegLog2E));
                    const float4 sig1 = 1.0f / (1.0f + fast::exp2(gc1 * kNegLog2E));
                    const ulong x_idx = (ulong(row) * 4ul + ulong(s)) * ne + ulong(col);
                    const uint4 xraw = *reinterpret_cast<device const uint4*>(a.xn_h + x_idx);
                    const half4 h0 = half4(as_type<half2>(xraw.x), as_type<half2>(xraw.y));
                    const half4 h1 = half4(as_type<half2>(xraw.z), as_type<half2>(xraw.w));
                    mix0[ri] = fma(float4(h0), sig0, mix0[ri]);
                    mix1[ri] = fma(float4(h1), sig1, mix1[ri]);
                }
            }
        }

        if (s < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (col_valid) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < 4; ++ri) {
            const int r_tile = int(r_loc) + ri * 16;
            const int row = r0 + r_tile;
            if (row < a.rows) {
                device float4* dp = reinterpret_cast<device float4*>(
                    a.out_mixed + ulong(row) * ne + ulong(col));
                dp[0] = 0.25f * mix0[ri];
                dp[1] = 0.25f * mix1[ri];
            }
        }
    }
}
