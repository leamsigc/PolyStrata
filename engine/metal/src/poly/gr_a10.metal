// metal/src/poly/gr_a10.metal - Apple10 Metal 4 Gated Residual (Q8_0):
//   v1 (Checkpoint #3):
//   - poly_a10_gr_norm_write_h_{a0,a1}: single-pass register-resident RMSNorm (+optional in-place residual write) -> FP16 xn_h
//   - poly_a10_gr_down_q8_0: single-dispatch hoisted COOP_K4 matmul2d<16, 16, 32> + atomic cross-TG Split-K -> FP16 lo_h (+out_inj)
//   - poly_a10_gr_up_q8_0: 4-stream hoisted COOP_K4 matmul2d<16, 16, 32> + SLC-hot xn_h gate-mean -> FP32 out_mixed (+optional FP16 out_xh)
//   v3 (fast_math=true, rows=1..32):
//   - poly_a10_gr_down_v3_fast_q8_0_{m16,m32}: single-dispatch K_SG=4 atomic Split-K (v1 grid/544-warp occupancy) + hoisted/pipelined Q8_0 decode
//   - poly_a10_gr_up_v3a_q8_0: 1-dispatch 8-SG (K_SG=2/stream) with 8 KiB aliased TGSM -> FP32 out_mixed (+optional FP16 out_xh)
//   - poly_a10_moe_combine_gr_write_ss_{0,1}: vectorized 1x-read MoE combine + GR write (+HC mean tap) + tile sum-of-squares
//   - poly_a10_gr_apply_norm_h: 512-TG 0-barrier RMSNorm -> FP16 xn_h consuming cached part_ss
//   v5 (fast_math=true, rows=1..32, raw Q8_0 & 16B-aligned TileQ8_0_K8):
//   - poly_a10_gr_inj_v5_{q8_0,q8_k8}: 4-TG pure-SIMT hc-row inject (runs concurrently FIRST in ParallelScope)
//   - poly_a10_gr_down_v5_{q8_0,q8_k8}_{m16,m32}: zero-tail 16-tile Split-K down -> FP16 lo_h (0 w_inj branch)
//   - poly_a10_gr_up_v5_{q8_0,q8_k8}: 8-SG direct device-half lo_h up (1 barrier instead of 3) -> out_mixed (+out_xh)
#include <metal_stdlib>
using namespace metal;
#ifdef POLY_GR_A10_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct GrA10NormArgs {
    device float* r_io;
    device const float* block_out;
    device const float* prev_inj;
    device const float* w_norm;
    device half* xn_h;
    int n_embd;
    int rows;
    float eps;
    uint pad;
};
static_assert(sizeof(GrA10NormArgs) == 56, "GrA10NormArgs size mismatch");

struct GrA10DownArgs {
    device const uchar* w_down;
    device const uchar* w_inj;
    device half* xn_h;
    device half* lo_h;
    device float* out_inj;
    coherent(device) device float* down_part;
    device atomic_uint* down_arrive;
    ulong row_bytes;
    int hc_dim;
    int hc_lr;
    int n_out;
    int rows;
    int sk;
    uint arrive_stride;
};
static_assert(sizeof(GrA10DownArgs) == 88, "GrA10DownArgs size mismatch");

struct GrA10UpArgs {
    device const uchar* w_up;
    device half* lo_h;
    device const half* xn_h;
    device float* out_mixed;
    device half* out_xh;
    ulong row_bytes;
    int n_embd;
    int hc_lr;
    int rows;
    int pad;
};
static_assert(sizeof(GrA10UpArgs) == 64, "GrA10UpArgs size mismatch");

static inline void gr_a10_decode_q8_pair(device const uchar* bl, uint l_off,
                                         thread half4& a, thread half4& b) {
    const half d = *reinterpret_cast<device const half*>(bl);
    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl + 2u + l_off);
    const uint va = uint(q2[0]) | (uint(q2[1]) << 16u);
    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16u);
    a = half4(as_type<char4>(va)) * d;
    b = half4(as_type<char4>(vb)) * d;
}

// ---- Kernel 1: Single-Pass Register-Resident RMSNorm (+ Optional In-Place Residual Write) -> FP16 xn_h ----
// Grid: {rows, 4, 1}, Threads: 256 (8 warps).
template <bool APPLY>
kernel void poly_a10_gr_norm_write_h_kernel(constant GrA10NormArgs& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[8];
    const int n_embd = a.n_embd;
    const uint n4 = uint(n_embd) >> 2u;
    const uint t = tg.x;
    const uint c = tg.y;
    const ulong hc_dim = ulong(n_embd) * 4ul;

    device float* r_row = a.r_io + ulong(t) * hc_dim + ulong(c) * ulong(n_embd);
    device const float* bo_row = APPLY ? (a.block_out + ulong(t) * ulong(n_embd)) : nullptr;
    device const float* wn_c = a.w_norm + ulong(c) * ulong(n_embd);
    device half4* dst4 = reinterpret_cast<device half4*>(
        a.xn_h + (ulong(t) * 4ul + ulong(c)) * ulong(n_embd));

    const float gwt = APPLY ? (2.0f / (1.0f + exp(-a.prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f))) : 0.0f;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    float ss = 0.0f;
    if (n4 <= 1024u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
                *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            }
            cached[k] = v;
            ss += dot(v, v);
        }
        const float wsum = simd_sum(ss);
        if (lane == 0u) s_part[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                             + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
        const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        if (APPLY) {
            const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
            v = fma(b, gwt, v);
            *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
        }
        ss += dot(v, v);
    }
    const float wsum = simd_sum(ss);
    if (lane == 0u) s_part[warp] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3]))
                         + ((s_part[4] + s_part[5]) + (s_part[6] + s_part[7]));
    const float rs = rsqrt(total_ss / float(n_embd) + a.eps);
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
        const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
        dst4[i4] = half4(clamp((v * rs) * wn, float4(-65504.0f), float4(65504.0f)));
    }
}

template [[host_name("poly_a10_gr_norm_write_h_a0")]]
kernel decltype(poly_a10_gr_norm_write_h_kernel<false>) poly_a10_gr_norm_write_h_kernel<false>;
template [[host_name("poly_a10_gr_norm_write_h_a1")]]
kernel decltype(poly_a10_gr_norm_write_h_kernel<true>) poly_a10_gr_norm_write_h_kernel<true>;

#ifdef POLY_GR_A10_MPP

// ---- Kernel 2: Single-Dispatch Atomic Cross-TG Split-K COOP_K4 Q8_0 GR Down (+Inject) -> FP16 lo_h ----
// Handles any rows in 1..16 via a single TM=16 matmul2d tile (tX bounds-checks rows..15, epilogue guards it < rows*16).
// Extending to M=17..32 later needs no kernel redesign: either loop host-side in 16-row chunks or add tg.z row-tile indexing.
// Grid: {ceil(n_out / 16), SK, 1}, Threads: 128 (K_SG = 4 SGs).
kernel void poly_a10_gr_down_q8_0(constant GrA10DownArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 4;
    const int n0 = int(tg.x) * 16;
    const int n_out = a.n_out;
    if (n0 >= n_out) return;

    const int hc_dim = a.hc_dim;
    const int hc_lr = a.hc_lr;
    const int rows = a.rows;
    const int sk = a.sk;
    const ulong row_bytes = a.row_bytes;

    const int n_blks = hc_dim >> 5;
    const int total_splits = sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int b_start = (split_id * n_blks) / total_splits;
    const int b_end = ((split_id + 1) * n_blks) / total_splits;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.xn_h, dextents<int32_t, 2>(hc_dim, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const uchar* w_down = a.w_down;
    device const uchar* w_inj = a.w_inj;

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const uint l0 = uint(ix0[0]);
        const int ncol1 = n0 + ix1[1];
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < n_out);
        const bool v1 = (ncol1 < n_out);
        device const uchar* wrow0 = w_down;
        if (v0) {
            wrow0 = (w_inj != nullptr && ncol0 >= hc_lr)
                        ? (w_inj + ulong(ncol0 - hc_lr) * row_bytes)
                        : (w_down + ulong(ncol0) * row_bytes);
        }
        device const uchar* wrow1 = w_down;
        if (v1) {
            wrow1 = (w_inj != nullptr && ncol1 >= hc_lr)
                        ? (w_inj + ulong(ncol1 - hc_lr) * row_bytes)
                        : (w_down + ulong(ncol1) * row_bytes);
        }

        for (int blk = b_start; blk < b_end; ++blk) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h);
            if (v0) gr_a10_decode_q8_pair(wrow0 + ulong(blk) * 34ul, l0, w0a, w0b);
            if (v1) gr_a10_decode_q8_pair(wrow1 + ulong(blk) * 34ul, l1, w1a, w1b);
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
            auto mA = tX.slice(blk << 5, 0);
            op.run(mA, rw, acc);
        }
    } else {
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_out) {
                    device const uchar* wrow = (w_inj != nullptr && n_col >= hc_lr)
                                                   ? (w_inj + ulong(n_col - hc_lr) * row_bytes)
                                                   : (w_down + ulong(n_col) * row_bytes);
                    gr_a10_decode_q8_pair(wrow + ulong(blk) * 34ul, uint(ix[0]), w0, w1);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup float red[K_SG][256];
    threadgroup uint s_last;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(16, 16));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = rows * 16;
    const int tid = int(sg) * 32 + int(lane);
    if (sk == 1) {
        for (int it = tid; it < tot_el; it += 128) {
            const int t = it >> 4;
            const int f = it & 15;
            const int lr = n0 + f;
            if (lr < n_out) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                if (lr < hc_lr) {
                    const float v = sum * 0.25f;
                    a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                        half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
                } else if (a.out_inj != nullptr) {
                    a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
                }
            }
        }
        return;
    }

    const ulong tile_base = ulong(tg.x) * ulong(sk) * 256ul;
    const ulong my_base = tile_base + ulong(tg.y) * 256ul;
    for (int it = tid; it < tot_el; it += 128) {
        const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        red[0][it] = part_v;
        a.down_part[my_base + ulong(it)] = part_v;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        s_last = (atomic_fetch_add_explicit(&a.down_arrive[tg.x], 1u, memory_order_relaxed) == uint(sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int it = tid; it < tot_el; it += 128) {
        const int t = it >> 4;
        const int f = it & 15;
        const int lr = n0 + f;
        if (lr < n_out) {
            float sum = 0.0f;
            for (int s = 0; s < sk; ++s) {
                sum += (s == int(tg.y)) ? red[0][it] : a.down_part[tile_base + ulong(s) * 256ul + ulong(it)];
            }
            if (lr < hc_lr) {
                const float v = sum * 0.25f;
                a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                    half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
            } else if (a.out_inj != nullptr) {
                a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0) {
        atomic_store_explicit(&a.down_arrive[tg.x], 0u, memory_order_relaxed);
    }
}

// ---- Kernel 3: 4-Stream COOP_K4 Q8_0 GR Up + Gate Mean -> FP32 out_mixed (+ Optional Direct FP16 out_xh) ----
// Grid: {n_embd / 16, 1, 1}, Threads: 128 (4 SGs = 1 SG per HC stream s = 0..3).
kernel void poly_a10_gr_up_q8_0(constant GrA10UpArgs& a [[buffer(0)]],
                                uint tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg) * 16;
    if (c0 >= n_embd) return;

    const int hc_lr = a.hc_lr;
    const int rows = a.rows;
    const int s = int(sg);
    const ulong row_bytes = a.row_bytes;
    const int n_blks = hc_lr >> 5;
    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_h, dextents<int32_t, 2>(hc_lr, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tLo.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = c0 + ix0[1];
        const uint l0 = uint(ix0[0]);
        const int ncol1 = c0 + ix1[1];
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < n_embd);
        const bool v1 = (ncol1 < n_embd);
        device const uchar* wrow0 = v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream;
        device const uchar* wrow1 = v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream;

        for (int blk = 0; blk < n_blks; ++blk) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h);
            if (v0) gr_a10_decode_q8_pair(wrow0 + ulong(blk) * 34ul, l0, w0a, w0b);
            if (v1) gr_a10_decode_q8_pair(wrow1 + ulong(blk) * 34ul, l1, w1a, w1b);
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
            auto mA = tLo.slice(blk << 5, 0);
            op.run(mA, rw, acc);
        }
    } else {
        for (int blk = 0; blk < n_blks; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = c0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_embd) {
                    gr_a10_decode_q8_pair(w_stream + ulong(n_col) * row_bytes + ulong(blk) * 34ul, uint(ix[0]), w0, w1);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tLo.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup float s_gate[4][256];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        s_gate[s], dextents<int32_t, 2>(16, 16));
    acc.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = rows * 16;
    const int tid = s * 32 + int(lane);
    device const half* xn_h = a.xn_h;
    device float* out_mixed = a.out_mixed;
    device half* out_xh = a.out_xh;
    const ulong ne = ulong(n_embd);
    for (int it = tid; it < tot_el; it += 128) {
        const int t = it >> 4;
        const int f = it & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const ulong base = ulong(t) * 4ul * ne + ulong(col);
            const float x0 = float(xn_h[base]);
            const float x1 = float(xn_h[base + ne]);
            const float x2 = float(xn_h[base + 2ul * ne]);
            const float x3 = float(xn_h[base + 3ul * ne]);
            const float g0 = 1.0f / (1.0f + exp(-s_gate[0][it]));
            const float g1 = 1.0f / (1.0f + exp(-s_gate[1][it]));
            const float g2 = 1.0f / (1.0f + exp(-s_gate[2][it]));
            const float g3 = 1.0f / (1.0f + exp(-s_gate[3][it]));
            const float mean = 0.25f * fma(x3, g3, fma(x2, g2, fma(x1, g1, x0 * g0)));
            const ulong out_idx = ulong(t) * ne + ulong(col);
            out_mixed[out_idx] = mean;
            if (out_xh != nullptr) {
                out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}

#endif  // POLY_GR_A10_MPP

// =================================================================================================
// Apple10 GR v3 Kernels (compiled with fast_math=true): single-dispatch high-occupancy, rows=1..32.
// =================================================================================================

struct GrA10MoeCombineSsArgs {
    device float* r_io;              // float[rows, 4, n_embd] (RW)
    device const float* sh_fo;       // float[rows, n_embd]
    device const float* sg;          // float[rows]
    device const float* moe_d;       // float[rows, n_used, n_embd]
    device const float* moe_w;       // float[rows, n_used]
    device const float* prev_inj;    // float[rows, 4]
    device float* tap_dst;           // float[rows, tap_stride] (nullable)
    device float* out_part_ss;       // float[rows, 4, n_tiles] (nullable)
    long tap_stride;
    int n_embd;
    int n_used;
    int rows;
    int n_tiles;
};
static_assert(sizeof(GrA10MoeCombineSsArgs) == 88, "GrA10MoeCombineSsArgs size mismatch");

struct GrA10ApplyNormArgs {
    device const float* r_io;        // float[rows, 4, n_embd]
    device const float* w_norm;      // float[4, n_embd]
    device const float* part_ss;     // float[rows, 4, n_tiles]
    device half* xn_h;               // half[rows, 4, n_embd]
    int n_embd;
    int n_tiles;
    int rows;
    float eps;
};
static_assert(sizeof(GrA10ApplyNormArgs) == 48, "GrA10ApplyNormArgs size mismatch");

// Clamped sigmoid/SiLU safe under MTL::MathModeFast (exp(80) stays finite in FP32).
static inline float gr_a10_fast_sig(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

static inline float4 gr_a10_fast_sig4(float4 x) {
    return 1.0f / (1.0f + exp(clamp(-x, float4(-80.0f), float4(80.0f))));
}

#ifdef POLY_GR_A10_MPP

// ---- v3 Kernel 1: Single-Dispatch Atomic Cross-TG Split-K COOP_K4 Q8_0 GR Down (+Inject) -> FP16 lo_h ----
// Keeps exact v1 high-occupancy grid & warp count: Grid {ceil(n_out / 16), sk, 1}, Threads 128 (K_SG = 4, 544 warps
// on Qwen4 with sk=8), 0 extra dispatch barriers. Adds fast_math=true, hoisted bl += 34ul pointers, peeled 1-block
// software-pipelined Q8_0 decode, and dual-TM rows=17..32 support (zero extra register pressure for TWO_TILES=false).
template <bool TWO_TILES>
kernel void poly_a10_gr_down_v3_fast_q8_0_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                                 uint2 tg [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 4;
    const int n0 = int(tg.x) * 16;
    const int n_out = a.n_out;
    if (n0 >= n_out) return;

    const int hc_dim = a.hc_dim;
    const int hc_lr = a.hc_lr;
    const int rows = a.rows;
    const int sk = a.sk;
    const ulong row_bytes = a.row_bytes;

    const int n_blks = hc_dim >> 5;
    const int total_splits = sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int b_start = (split_id * n_blks) / total_splits;
    const int b_end = ((split_id + 1) * n_blks) / total_splits;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.xn_h, dextents<int32_t, 2>(hc_dim, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
    if constexpr (TWO_TILES) {
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
        }
    }

    device const uchar* w_down = a.w_down;
    device const uchar* w_inj = a.w_inj;

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const uint l0 = uint(ix0[0]);
        const int ncol1 = n0 + ix1[1];
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < n_out);
        const bool v1 = (ncol1 < n_out);
        device const uchar* wrow0 = w_down;
        if (v0) {
            wrow0 = (w_inj != nullptr && ncol0 >= hc_lr)
                        ? (w_inj + ulong(ncol0 - hc_lr) * row_bytes)
                        : (w_down + ulong(ncol0) * row_bytes);
        }
        device const uchar* wrow1 = w_down;
        if (v1) {
            wrow1 = (w_inj != nullptr && ncol1 >= hc_lr)
                        ? (w_inj + ulong(ncol1 - hc_lr) * row_bytes)
                        : (w_down + ulong(ncol1) * row_bytes);
        }
        device const uchar* bl0 = wrow0 + ulong(b_start) * 34ul;
        device const uchar* bl1 = wrow1 + ulong(b_start) * 34ul;

        if (b_start < b_end) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h);
            if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
            if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
            for (int blk = b_start; blk + 1 < b_end; ++blk) {
                rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                bl0 += 34ul;
                bl1 += 34ul;
                if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                {
                    auto mA = tX.slice(blk << 5, 0);
                    op.run(mA, rw, acc0);
                }
                if constexpr (TWO_TILES) {
                    auto mA1 = tX.slice(blk << 5, 16);
                    op.run(mA1, rw, acc1);
                }
            }
            rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
            rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
            rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
            const int last_blk = b_end - 1;
            {
                auto mA = tX.slice(last_blk << 5, 0);
                op.run(mA, rw, acc0);
            }
            if constexpr (TWO_TILES) {
                auto mA1 = tX.slice(last_blk << 5, 16);
                op.run(mA1, rw, acc1);
            }
        }
    } else {
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_out) {
                    device const uchar* wrow = (w_inj != nullptr && n_col >= hc_lr)
                                                   ? (w_inj + ulong(n_col - hc_lr) * row_bytes)
                                                   : (w_down + ulong(n_col) * row_bytes);
                    gr_a10_decode_q8_pair(wrow + ulong(blk) * 34ul, uint(ix[0]), w0, w1);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            {
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc0);
            }
            if constexpr (TWO_TILES) {
                auto mA1 = tX.slice(k0, 16);
                op.run(mA1, rw, acc1);
            }
        }
    }

    threadgroup float red[K_SG][256];
    threadgroup uint s_last;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(16, 16));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int rows0 = min(rows, 16);
    const int tot0 = rows0 * 16;

    if (sk == 1) {
        for (int it = tid; it < tot0; it += 128) {
            const int t = it >> 4;
            const int f = it & 15;
            const int lr = n0 + f;
            if (lr < n_out) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                if (lr < hc_lr) {
                    const float v = sum * 0.25f;
                    a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                        half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
                } else if (a.out_inj != nullptr) {
                    a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
                }
            }
        }
        if constexpr (TWO_TILES) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot1 = (rows - 16) * 16;
            for (int it = tid; it < tot1; it += 128) {
                const int t = 16 + (it >> 4);
                const int f = it & 15;
                const int lr = n0 + f;
                if (lr < n_out) {
                    const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                    if (lr < hc_lr) {
                        const float v = sum * 0.25f;
                        a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                            half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
                    } else if (a.out_inj != nullptr) {
                        a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
                    }
                }
            }
        }
        return;
    }

    constexpr ulong split_stride = TWO_TILES ? 512ul : 256ul;
    const ulong tile_base = ulong(tg.x) * ulong(sk) * split_stride;
    const ulong my_base = tile_base + ulong(tg.y) * split_stride;
    for (int it = tid; it < tot0; it += 128) {
        const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        if constexpr (!TWO_TILES) {
            red[0][it] = part_v;
        }
        a.down_part[my_base + ulong(it)] = part_v;
    }
    if constexpr (TWO_TILES) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int tot1 = (rows - 16) * 16;
        for (int it = tid; it < tot1; it += 128) {
            const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
            red[0][it] = part_v;
            a.down_part[my_base + 256ul + ulong(it)] = part_v;
        }
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        s_last = (atomic_fetch_add_explicit(&a.down_arrive[tg.x], 1u, memory_order_relaxed) == uint(sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int it = tid; it < tot0; it += 128) {
        const int t = it >> 4;
        const int f = it & 15;
        const int lr = n0 + f;
        if (lr < n_out) {
            float sum = 0.0f;
            for (int s = 0; s < sk; ++s) {
                if constexpr (!TWO_TILES) {
                    sum += (s == int(tg.y)) ? red[0][it] : a.down_part[tile_base + ulong(s) * split_stride + ulong(it)];
                } else {
                    sum += a.down_part[tile_base + ulong(s) * split_stride + ulong(it)];
                }
            }
            if (lr < hc_lr) {
                const float v = sum * 0.25f;
                a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                    half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
            } else if (a.out_inj != nullptr) {
                a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
            }
        }
    }
    if constexpr (TWO_TILES) {
        const int tot1 = (rows - 16) * 16;
        for (int it = tid; it < tot1; it += 128) {
            const int t = 16 + (it >> 4);
            const int f = it & 15;
            const int lr = n0 + f;
            if (lr < n_out) {
                float sum = 0.0f;
                for (int s = 0; s < sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.down_part[tile_base + ulong(s) * split_stride + 256ul + ulong(it)];
                }
                if (lr < hc_lr) {
                    const float v = sum * 0.25f;
                    a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                        half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
                } else if (a.out_inj != nullptr) {
                    a.out_inj[ulong(t) * 4ul + ulong(lr - hc_lr)] = sum;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0) {
        atomic_store_explicit(&a.down_arrive[tg.x], 0u, memory_order_relaxed);
    }
}

template [[host_name("poly_a10_gr_down_v3_fast_q8_0_m16")]]
kernel decltype(poly_a10_gr_down_v3_fast_q8_0_kernel<false>) poly_a10_gr_down_v3_fast_q8_0_kernel<false>;
template [[host_name("poly_a10_gr_down_v3_fast_q8_0_m32")]]
kernel decltype(poly_a10_gr_down_v3_fast_q8_0_kernel<true>) poly_a10_gr_down_v3_fast_q8_0_kernel<true>;

// ---- v3 Kernel 2: 1-Dispatch 8-SG (K_SG=2/stream), 8 KiB Aliased TGSM GR Up ----
// Grid: {ceil(n_embd / 16), 1, 1} (128 TGs for n_embd=2048), Threads: 256 (8 SGs: stream=sg>>1, ks=sg&1).
union GrA10UpV3aTgsm {
    half lo[16 * 256];
    half4 lo4[16 * 64];
    float gate[8][256];
    float4 align16;
};
static_assert(sizeof(GrA10UpV3aTgsm) == 8192, "GrA10UpV3aTgsm must be exactly 8 KiB");

kernel void poly_a10_gr_up_v3a_q8_0(constant GrA10UpArgs& a [[buffer(0)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg) * 16;
    if (c0 >= n_embd) return;

    const int hc_lr = a.hc_lr;
    const int rows = a.rows;
    const ulong row_bytes = a.row_bytes;
    const int n_blks = hc_lr >> 5;
    const int n4_lr = hc_lr >> 2;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    const int b_start = (ks * n_blks) / 2;
    const int b_end = ((ks + 1) * n_blks) / 2;

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    threadgroup GrA10UpV3aTgsm tgsm;
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tLo(
        tgsm.lo, dextents<int32_t, 2>(hc_lr, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tLo.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    const uint16_t half_cap = rw.get_capacity() / 2;
    int ncol0 = 0, ncol1 = 0;
    uint l0 = 0u, l1 = 0u;
    bool v0 = false, v1 = false;
    device const uchar* wrow0 = w_stream;
    device const uchar* wrow1 = w_stream;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        ncol0 = c0 + ix0[1];
        l0 = uint(ix0[0]);
        ncol1 = c0 + ix1[1];
        l1 = uint(ix1[0]);
        v0 = (ncol0 < n_embd);
        v1 = (ncol1 < n_embd);
        wrow0 = (v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
        wrow1 = (v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
    }

    device const half* xn_h = a.xn_h;
    device float* out_mixed = a.out_mixed;
    device half* out_xh = a.out_xh;
    const ulong ne = ulong(n_embd);
    const int tot4 = 16 * n4_lr;

    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int rm = min(16, rows - r0);
        const int valid4 = rm * n4_lr;
        device const half4* lo4 = reinterpret_cast<device const half4*>(a.lo_h + ulong(r0) * ulong(hc_lr));
        for (int idx4 = tid; idx4 < tot4; idx4 += 256) {
            tgsm.lo4[idx4] = (idx4 < valid4) ? lo4[idx4] : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        if (half_cap == 8) {
            if (b_start < b_end) {
                device const uchar* bl0 = wrow0;
                device const uchar* bl1 = wrow1;
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                for (int blk = b_start; blk + 1 < b_end; ++blk) {
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    bl0 += 34ul;
                    bl1 += 34ul;
                    if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                    if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                    auto mA = tLo.slice(blk << 5, 0);
                    op.run(mA, rw, acc);
                }
                rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA_last = tLo.slice((b_end - 1) << 5, 0);
                op.run(mA_last, rw, acc);
            }
        } else {
            for (int blk = b_start; blk < b_end; ++blk) {
                const int k0 = blk << 5;
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < half_cap; i += 4) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = c0 + ix[1];
                    half4 w0 = half4(0.0h), w1 = half4(0.0h);
                    if (n_col < n_embd) {
                        gr_a10_decode_q8_pair(w_stream + ulong(n_col) * row_bytes + ulong(blk) * 34ul,
                                              uint(ix[0]), w0, w1);
                    }
                    rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                    const uint16_t j2 = i + half_cap;
                    rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
                }
                auto mA = tLo.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }

        // All SGs must finish reading tgsm.lo before any SG overwrites aliased tgsm.gate.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
            tgsm.gate[sg], dextents<int32_t, 2>(16, 16));
        acc.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        if (tid < tot_el) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(
                    tgsm.gate[0][tid] + tgsm.gate[1][tid],
                    tgsm.gate[2][tid] + tgsm.gate[3][tid],
                    tgsm.gate[4][tid] + tgsm.gate[5][tid],
                    tgsm.gate[6][tid] + tgsm.gate[7][tid]);
                const float4 sig_vec = gr_a10_fast_sig4(g_vec);
                const int r_abs = r0 + t_loc;
                const ulong base = ulong(r_abs) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(
                    float(xn_h[base]),
                    float(xn_h[base + ne]),
                    float(xn_h[base + 2ul * ne]),
                    float(xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r_abs) * ne + ulong(col);
                out_mixed[out_idx] = mean;
                if (out_xh != nullptr) {
                    out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
                }
            }
        }
        if (r0 + 16 < rows) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#endif  // POLY_GR_A10_MPP

// ---- v3 Kernel 3A: Vectorized 1x-Read MoE Combine + GR Residual Write (+HC Mean Tap) + part_ss ----
// Grid: {n_embd / 128, rows, 1} (16*8 = 128 TGs @ M=8), Threads: 32 (1 warp, 0 TG barriers).
// Requires hc == 4, (n_embd % 128) == 0, n_embd <= 4096, n_used <= 32, down_scale == nullptr.
template <bool HAS_TAP>
kernel void poly_a10_moe_combine_gr_write_ss_kernel(constant GrA10MoeCombineSsArgs& a [[buffer(0)]],
                                                    uint2 tg [[threadgroup_position_in_grid]],
                                                    uint lane [[thread_index_in_threadgroup]]) {
    const uint t = tg.y;
    const uint n_embd = uint(a.n_embd);
    const int n_used = a.n_used;
    const uint n_tiles = uint(a.n_tiles);
    const uint col = tg.x * 128u + lane * 4u;

    // Lane 0 computes sh_scale and all 4 GR inject weights once and broadcasts (32x fewer exp calls).
    float sh_scale_l = 0.0f;
    float4 gw_l = float4(0.0f);
    if (lane == 0u) {
        sh_scale_l = gr_a10_fast_sig(a.sg[t]);
        const float4 inj4 = float4(*reinterpret_cast<device const packed_float4*>(a.prev_inj + ulong(t) * 4ul));
        gw_l = 2.0f * gr_a10_fast_sig4(inj4 * 0.25f);
    }
    const float sh_scale = simd_broadcast(sh_scale_l, ushort(0));
    const float4 gw = simd_broadcast(gw_l, ushort(0));

    // Lanes 0..n_used-1 load moe_w into registers once and broadcast per expert.
    const ulong first_exp = ulong(t) * ulong(n_used);
    const float w_lane = (lane < uint(n_used)) ? a.moe_w[first_exp + ulong(lane)] : 0.0f;

    // 1x read of sh_fo and moe_d (zero 4x read amplification).
    const float4 sh = float4(*reinterpret_cast<device const packed_float4*>(
        a.sh_fo + ulong(t) * ulong(n_embd) + ulong(col)));
    float4 ms = float4(0.0f);
    for (int ek = 0; ek < n_used; ++ek) {
        const float wk = simd_broadcast(w_lane, ushort(ek));
        const float4 dv = float4(*reinterpret_cast<device const packed_float4*>(
            a.moe_d + (first_exp + ulong(ek)) * ulong(n_embd) + ulong(col)));
        ms = fma(dv, wk, ms);
    }
    const float4 bo = fma(sh, sh_scale, ms);

    const float gw_arr[4] = {gw.x, gw.y, gw.z, gw.w};
    float4 tap_s = float4(0.0f);
#pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
        const ulong tc = ulong(t) * 4ul + ulong(c);
        device float* rp = a.r_io + tc * ulong(n_embd) + ulong(col);
        const float4 r_old = float4(*reinterpret_cast<device const packed_float4*>(rp));
        const float4 rv = fma(bo, gw_arr[c], r_old);
        *reinterpret_cast<device packed_float4*>(rp) = packed_float4(rv);
        if constexpr (HAS_TAP) {
            tap_s += rv;
        }
        if (a.out_part_ss != nullptr) {
            const float ss_tile = simd_sum(dot(rv, rv));
            if (lane == 0u) {
                a.out_part_ss[tc * ulong(n_tiles) + ulong(tg.x)] = ss_tile;
            }
        }
    }
    if constexpr (HAS_TAP) {
        device float* tp = a.tap_dst + ulong(t) * ulong(a.tap_stride) + ulong(col);
        *reinterpret_cast<device packed_float4*>(tp) = packed_float4(tap_s * 0.25f);
    }
}

template [[host_name("poly_a10_moe_combine_gr_write_ss_0")]]
kernel decltype(poly_a10_moe_combine_gr_write_ss_kernel<false>) poly_a10_moe_combine_gr_write_ss_kernel<false>;
template [[host_name("poly_a10_moe_combine_gr_write_ss_1")]]
kernel decltype(poly_a10_moe_combine_gr_write_ss_kernel<true>) poly_a10_moe_combine_gr_write_ss_kernel<true>;

// ---- v3 Kernel 3B: 512-TG 0-Barrier RMSNorm -> FP16 xn_h consuming cached part_ss ----
// Grid: {n_embd / 128, rows, 4} (16*8*4 = 512 TGs @ M=8), Threads: 32 (1 warp, 0 TG barriers).
kernel void poly_a10_gr_apply_norm_h(constant GrA10ApplyNormArgs& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_threadgroup]]) {
    const uint tile = tg.x;
    const uint t = tg.y;
    const uint c = tg.z;
    const uint n_embd = uint(a.n_embd);
    const uint n_tiles = uint(a.n_tiles);
    const ulong tc = ulong(t) * 4ul + ulong(c);

    const float p = (lane < n_tiles) ? a.part_ss[tc * ulong(n_tiles) + ulong(lane)] : 0.0f;
    const float total_ss = simd_sum(p);
    const float rs = rsqrt(total_ss / float(n_embd) + a.eps);

    const uint col = tile * 128u + lane * 4u;
    const ulong row_off = tc * ulong(n_embd) + ulong(col);
    const float4 r_val = float4(*reinterpret_cast<device const packed_float4*>(a.r_io + row_off));
    const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(
        a.w_norm + ulong(c) * ulong(n_embd) + ulong(col)));
    *reinterpret_cast<device half4*>(a.xn_h + row_off) =
        half4(clamp((r_val * rs) * wn, float4(-65504.0f), float4(65504.0f)));
}

// =================================================================================================
// Apple10 GR v5 Kernels (compiled with fast_math=true): raw Q8_0 & 16B-aligned TileQ8_0_K8.
//   - Keeps 1-dispatch norm unchanged (0 extra ICB barriers).
//   - Splits hc-row inject into a 4-TG pure-SIMT kernel launched FIRST in ParallelScope alongside
//     zero-tail 16-tile Split-K down (128 TGs @ sk=8 or 64 TGs @ sk=4 on Qwen4).
//   - Reads lo_h directly from device half in up (drops tgsm.lo copy -> 1 barrier instead of 3).
// =================================================================================================

struct GrA10InjV5Args {
    device const uchar* w_inj;
    device const half* xn_h;
    device float* out_inj;
    ulong row_bytes;
    int hc_dim;
    int hc;
    int rows;
    int pad;
};
static_assert(sizeof(GrA10InjV5Args) == 48, "GrA10InjV5Args size mismatch");

static inline uint gr_a10_rd32_u16(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

// ---- v5 Kernel 2A: Pure SIMT GR Inject (hc rows) -> FP32 out_inj[rows, hc] ----
// Grid: {hc, 1, 1} (4 TGs for hc=4), Threads: 256 (8 SGs x 32 lanes).
// Zero atomic fences, zero dead columns; runs concurrently FIRST in ParallelScope alongside down_v5.
template <bool IS_K8>
kernel void poly_a10_gr_inj_v5_kernel(constant GrA10InjV5Args& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const int j = int(tg);
    if (j >= a.hc) return;

    const int hc_dim = a.hc_dim;
    const int rows = a.rows;
    const int nsb = hc_dim >> 8;
    const ulong x4_stride = ulong(hc_dim >> 2);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint ix = uint(lane) >> 4u;    // 0..1 (2 superblocks per SG)
    const uint word = uint(lane) & 15u;  // 0..15 (16 uint4 words per superblock)
    const uint p = word >> 2u;           // 0..3 (block pair 2p, 2p+1)
    const uint q = word & 3u;            // 0..3 (4-byte lane within each 16B half-block)

    device const uchar* wrow = a.w_inj + ulong(j) * a.row_bytes;
    device const half4* x4_all = reinterpret_cast<device const half4*>(a.xn_h);

    threadgroup float red[8][16];

    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int rm = min(16, rows - r0);
        float acc[16];
#pragma clang loop unroll(full)
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

        device const half4* x4_base = x4_all + ulong(r0) * x4_stride;

        for (int sb = int(sg) * 2 + int(ix); sb < nsb; sb += 16) {
            uint4 v;
            float d0, d1;
            if constexpr (IS_K8) {
                device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
                v = tile[word];
                const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
                d0 = float(dp.x);
                d1 = float(dp.y);
            } else {
                device const uchar* b0 = wrow + ulong(sb) * 272ul + ulong(2u * p) * 34ul;
                device const uchar* b1 = b0 + 34ul;
                d0 = float(*reinterpret_cast<device const half*>(b0));
                d1 = float(*reinterpret_cast<device const half*>(b1));
                v = uint4(gr_a10_rd32_u16(b0 + 2u + 4u * q),
                          gr_a10_rd32_u16(b0 + 18u + 4u * q),
                          gr_a10_rd32_u16(b1 + 2u + 4u * q),
                          gr_a10_rd32_u16(b1 + 18u + 4u * q));
            }

            const float4 w0a = float4(as_type<char4>(v.x)) * d0;
            const float4 w0b = float4(as_type<char4>(v.y)) * d0;
            const float4 w1a = float4(as_type<char4>(v.z)) * d1;
            const float4 w1b = float4(as_type<char4>(v.w)) * d1;

            const ulong sb_off = ulong(sb) * 64ul + ulong(16u * p);
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) {
                if (r >= rm) break;
                device const half4* xb = x4_base + ulong(r) * x4_stride + sb_off;
                float4 prod = w0a * float4(xb[q]);
                prod = fma(w0b, float4(xb[4u + q]), prod);
                prod = fma(w1a, float4(xb[8u + q]), prod);
                prod = fma(w1b, float4(xb[12u + q]), prod);
                acc[r] += (prod.x + prod.y) + (prod.z + prod.w);
            }
        }

#pragma clang loop unroll(full)
        for (int r = 0; r < 16; ++r) {
            if (r >= rm) break;
            const float sg_sum = simd_sum(acc[r]);
            if (lane == 0u) red[sg][r] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(rm)) {
            const float total = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                              + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
            a.out_inj[ulong(r0 + int(tid)) * ulong(a.hc) + ulong(j)] = total;
        }
        if (r0 + 16 < rows) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("poly_a10_gr_inj_v5_q8_0")]]
kernel decltype(poly_a10_gr_inj_v5_kernel<false>) poly_a10_gr_inj_v5_kernel<false>;
template [[host_name("poly_a10_gr_inj_v5_q8_k8")]]
kernel decltype(poly_a10_gr_inj_v5_kernel<true>) poly_a10_gr_inj_v5_kernel<true>;

#ifdef POLY_GR_A10_MPP

// ---- v5 Kernel 2B: Zero-Tail Split-K COOP_K4 GR Down (w_down ONLY, hc_lr % 16 == 0) -> FP16 lo_h ----
// Grid: {hc_lr / 16, sk, 1} (16 x 8 = 128 TGs or 16 x 4 = 64 TGs on Qwen4), Threads: 128 (K_SG = 4).
// Zero w_inj branch inside hot loop; supports raw Q8_0 and 16B-aligned TileQ8_0_K8.
template <bool TWO_TILES, bool IS_K8>
kernel void poly_a10_gr_down_v5_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 4;
    const int n0 = int(tg.x) * 16;
    const int hc_lr = a.hc_lr;
    if (n0 >= hc_lr) return;

    const int hc_dim = a.hc_dim;
    const int rows = a.rows;
    const int sk = a.sk;
    const ulong row_bytes = a.row_bytes;

    const int total_splits = sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.xn_h, dextents<int32_t, 2>(hc_dim, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
    if constexpr (TWO_TILES) {
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
        }
    }

    device const uchar* w_down = a.w_down;
    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        device const uchar* wrow0 = w_down + ulong(ncol0) * row_bytes;
        device const uchar* wrow1 = w_down + ulong(ncol1) * row_bytes;

        if constexpr (IS_K8) {
            const uint q0 = uint(ix0[0]) >> 2u;
            const uint q1 = uint(ix1[0]) >> 2u;
            const int nsb = hc_dim >> 8;
            const int sb_start = (split_id * nsb) / total_splits;
            const int sb_end = ((split_id + 1) * nsb) / total_splits;

#define GR_A10_V5_DOWN_K8_PAIR(SB, P, D0A, D0B, D1A, D1B) \
            { \
                const uint4 u0 = t0[4u * (P) + q0]; \
                const uint4 u1 = t1[4u * (P) + q1]; \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    const int k_off = ((SB) << 8) + ((2 * (P)) << 5); \
                    { \
                        auto mA = tX.slice(k_off, 0); \
                        op.run(mA, rw, acc0); \
                    } \
                    if constexpr (TWO_TILES) { \
                        auto mA1 = tX.slice(k_off, 16); \
                        op.run(mA1, rw, acc1); \
                    } \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                    const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                    const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                    const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    const int k_off = ((SB) << 8) + ((2 * (P) + 1) << 5); \
                    { \
                        auto mA = tX.slice(k_off, 0); \
                        op.run(mA, rw, acc0); \
                    } \
                    if constexpr (TWO_TILES) { \
                        auto mA1 = tX.slice(k_off, 16); \
                        op.run(mA1, rw, acc1); \
                    } \
                } \
            }

            for (int sb = sb_start; sb < sb_end; ++sb) {
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                const half4 d0_lo = dp0[0];
                const half4 d0_hi = dp0[1];
                const half4 d1_lo = dp1[0];
                const half4 d1_hi = dp1[1];
                GR_A10_V5_DOWN_K8_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                GR_A10_V5_DOWN_K8_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                GR_A10_V5_DOWN_K8_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                GR_A10_V5_DOWN_K8_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
            }
#undef GR_A10_V5_DOWN_K8_PAIR
        } else {
            const uint l0 = uint(ix0[0]);
            const uint l1 = uint(ix1[0]);
            const int n_blks = hc_dim >> 5;
            const int b_start = (split_id * n_blks) / total_splits;
            const int b_end = ((split_id + 1) * n_blks) / total_splits;
            device const uchar* bl0 = wrow0 + ulong(b_start) * 34ul;
            device const uchar* bl1 = wrow1 + ulong(b_start) * 34ul;

            if (b_start < b_end) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                for (int blk = b_start; blk + 1 < b_end; ++blk) {
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    bl0 += 34ul;
                    bl1 += 34ul;
                    gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                    gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                    {
                        auto mA = tX.slice(blk << 5, 0);
                        op.run(mA, rw, acc0);
                    }
                    if constexpr (TWO_TILES) {
                        auto mA1 = tX.slice(blk << 5, 16);
                        op.run(mA1, rw, acc1);
                    }
                }
                rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                const int last_blk = b_end - 1;
                {
                    auto mA = tX.slice(last_blk << 5, 0);
                    op.run(mA, rw, acc0);
                }
                if constexpr (TWO_TILES) {
                    auto mA1 = tX.slice(last_blk << 5, 16);
                    op.run(mA1, rw, acc1);
                }
            }
        }
    } else {
        const int n_blks = hc_dim >> 5;
        const int b_start = (split_id * n_blks) / total_splits;
        const int b_end = ((split_id + 1) * n_blks) / total_splits;
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < hc_lr) {
                    if constexpr (IS_K8) {
                        const int sb = blk >> 3;
                        const uint p = uint(blk & 7) >> 1u;
                        const uint odd = uint(blk) & 1u;
                        device const uint4* tile = reinterpret_cast<device const uint4*>(
                            w_down + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                        const uint q = uint(ix[0]) >> 2u;
                        const uint4 u = tile[4u * p + q];
                        const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                        w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                        w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                    } else {
                        gr_a10_decode_q8_pair(w_down + ulong(n_col) * row_bytes + ulong(blk) * 34ul,
                                              uint(ix[0]), w0, w1);
                    }
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            {
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc0);
            }
            if constexpr (TWO_TILES) {
                auto mA1 = tX.slice(k0, 16);
                op.run(mA1, rw, acc1);
            }
        }
    }

    threadgroup float red[K_SG][256];
    threadgroup uint s_last;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(16, 16));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int rows0 = min(rows, 16);
    const int tot0 = rows0 * 16;

    if (sk == 1) {
        for (int it = tid; it < tot0; it += 128) {
            const int t = it >> 4;
            const int lr = n0 + (it & 15);
            const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
            const float v = sum * 0.25f;
            a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
        }
        if constexpr (TWO_TILES) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot1 = (rows - 16) * 16;
            for (int it = tid; it < tot1; it += 128) {
                const int t = 16 + (it >> 4);
                const int lr = n0 + (it & 15);
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                const float v = sum * 0.25f;
                a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                    half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
            }
        }
        return;
    }

    constexpr ulong split_stride = TWO_TILES ? 512ul : 256ul;
    const ulong tile_base = ulong(tg.x) * ulong(sk) * split_stride;
    const ulong my_base = tile_base + ulong(tg.y) * split_stride;
    for (int it = tid; it < tot0; it += 128) {
        const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        if constexpr (!TWO_TILES) {
            red[0][it] = part_v;
        }
        a.down_part[my_base + ulong(it)] = part_v;
    }
    if constexpr (TWO_TILES) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int tot1 = (rows - 16) * 16;
        for (int it = tid; it < tot1; it += 128) {
            const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
            red[0][it] = part_v;
            a.down_part[my_base + 256ul + ulong(it)] = part_v;
        }
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint arr_idx = uint(tg.x) * a.arrive_stride;
    if (tid == 0) {
        s_last = (atomic_fetch_add_explicit(&a.down_arrive[arr_idx], 1u, memory_order_relaxed) == uint(sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int it = tid; it < tot0; it += 128) {
        const int t = it >> 4;
        const int lr = n0 + (it & 15);
        float sum = 0.0f;
        for (int s = 0; s < sk; ++s) {
            if constexpr (!TWO_TILES) {
                sum += (s == int(tg.y)) ? red[0][it] : a.down_part[tile_base + ulong(s) * split_stride + ulong(it)];
            } else {
                sum += a.down_part[tile_base + ulong(s) * split_stride + ulong(it)];
            }
        }
        const float v = sum * 0.25f;
        a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
            half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
    }
    if constexpr (TWO_TILES) {
        const int tot1 = (rows - 16) * 16;
        for (int it = tid; it < tot1; it += 128) {
            const int t = 16 + (it >> 4);
            const int lr = n0 + (it & 15);
            float sum = 0.0f;
            for (int s = 0; s < sk; ++s) {
                sum += (s == int(tg.y))
                           ? red[0][it]
                           : a.down_part[tile_base + ulong(s) * split_stride + 256ul + ulong(it)];
            }
            const float v = sum * 0.25f;
            a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        atomic_store_explicit(&a.down_arrive[arr_idx], 0u, memory_order_relaxed);
    }
}

template [[host_name("poly_a10_gr_down_v5_q8_0_m16")]]
kernel decltype(poly_a10_gr_down_v5_kernel<false, false>) poly_a10_gr_down_v5_kernel<false, false>;
template [[host_name("poly_a10_gr_down_v5_q8_0_m32")]]
kernel decltype(poly_a10_gr_down_v5_kernel<true, false>) poly_a10_gr_down_v5_kernel<true, false>;
template [[host_name("poly_a10_gr_down_v5_q8_k8_m16")]]
kernel decltype(poly_a10_gr_down_v5_kernel<false, true>) poly_a10_gr_down_v5_kernel<false, true>;
template [[host_name("poly_a10_gr_down_v5_q8_k8_m32")]]
kernel decltype(poly_a10_gr_down_v5_kernel<true, true>) poly_a10_gr_down_v5_kernel<true, true>;

// ---- v5 Kernel 3: 1-Dispatch 8-SG Direct Device-Half GR Up (1 Barrier) -> out_mixed (+out_xh) ----
// Grid: {ceil(n_embd / 16), 1, 1} (128 TGs = hc_dim / 64 for Qwen4), Threads: 256 (4 streams x K_SG = 2).
// Drops tgsm.lo copy: reads lo_h directly from device half (cuts TG barriers from 3 down to 1 for rows <= 16).
template <bool IS_K8>
kernel void poly_a10_gr_up_v5_kernel(constant GrA10UpArgs& a [[buffer(0)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg) * 16;
    if (c0 >= n_embd) return;

    const int hc_lr = a.hc_lr;
    const int rows = a.rows;
    const ulong row_bytes = a.row_bytes;
    const int n_blks = hc_lr >> 5;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    const int b_start = (ks * n_blks) / 2;
    const int b_end = ((ks + 1) * n_blks) / 2;

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    threadgroup float gate[8][256];
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_h, dextents<int32_t, 2>(hc_lr, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tLo.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    const uint16_t half_cap = rw.get_capacity() / 2;
    int ncol0 = 0, ncol1 = 0;
    uint l0 = 0u, l1 = 0u;
    bool v0 = false, v1 = false;
    device const uchar* wrow0 = w_stream;
    device const uchar* wrow1 = w_stream;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        ncol0 = c0 + ix0[1];
        l0 = uint(ix0[0]);
        ncol1 = c0 + ix1[1];
        l1 = uint(ix1[0]);
        v0 = (ncol0 < n_embd);
        v1 = (ncol1 < n_embd);
        if constexpr (IS_K8) {
            wrow0 = v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream;
            wrow1 = v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream;
        } else {
            wrow0 = (v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
            wrow1 = (v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
        }
    }

    device const half* xn_h = a.xn_h;
    device float* out_mixed = a.out_mixed;
    device half* out_xh = a.out_xh;
    const ulong ne = ulong(n_embd);

    for (int r0 = 0; r0 < rows; r0 += 16) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        if (half_cap == 8) {
            if constexpr (IS_K8) {
                const uint q0 = l0 >> 2u;
                const uint q1 = l1 >> 2u;
                const int nsb = hc_lr >> 8;

#define GR_A10_V5_UP_K8_PAIR(SB, P, D0A, D0B, D1A, D1B) \
                { \
                    const uint4 u0 = v0 ? t0[4u * (P) + q0] : uint4(0u); \
                    const uint4 u1 = v1 ? t1[4u * (P) + q1] : uint4(0u); \
                    { \
                        const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                        const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                        const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                        const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        auto mA = tLo.slice(((SB) << 8) + ((2 * (P)) << 5), r0); \
                        op.run(mA, rw, acc); \
                    } \
                    { \
                        const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                        const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                        const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                        const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        auto mA = tLo.slice(((SB) << 8) + ((2 * (P) + 1) << 5), r0); \
                        op.run(mA, rw, acc); \
                    } \
                }

                if (nsb == 1) {
                    device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0);
                    device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1);
                    if (ks == 0) {
                        const half4 d0_lo = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[0] : half4(0.0h);
                        const half4 d1_lo = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[0] : half4(0.0h);
                        GR_A10_V5_UP_K8_PAIR(0, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                        GR_A10_V5_UP_K8_PAIR(0, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                    } else {
                        const half4 d0_hi = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[1] : half4(0.0h);
                        const half4 d1_hi = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[1] : half4(0.0h);
                        GR_A10_V5_UP_K8_PAIR(0, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                        GR_A10_V5_UP_K8_PAIR(0, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                    }
                } else {
                    const int sb_start = (ks * nsb) / 2;
                    const int sb_end = ((ks + 1) * nsb) / 2;
                    for (int sb = sb_start; sb < sb_end; ++sb) {
                        device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                        device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                        half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h);
                        half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h);
                        if (v0) {
                            device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                            d0_lo = dp0[0]; d0_hi = dp0[1];
                        }
                        if (v1) {
                            device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                            d1_lo = dp1[0]; d1_hi = dp1[1];
                        }
                        GR_A10_V5_UP_K8_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                        GR_A10_V5_UP_K8_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                        GR_A10_V5_UP_K8_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                        GR_A10_V5_UP_K8_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                    }
                }
#undef GR_A10_V5_UP_K8_PAIR
            } else {
                if (b_start < b_end) {
                    device const uchar* bl0 = wrow0;
                    device const uchar* bl1 = wrow1;
                    half4 w0a = half4(0.0h), w0b = half4(0.0h);
                    half4 w1a = half4(0.0h), w1b = half4(0.0h);
                    if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                    if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                    for (int blk = b_start; blk + 1 < b_end; ++blk) {
                        rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                        rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                        rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                        bl0 += 34ul;
                        bl1 += 34ul;
                        if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                        if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                        auto mA = tLo.slice(blk << 5, r0);
                        op.run(mA, rw, acc);
                    }
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA_last = tLo.slice((b_end - 1) << 5, r0);
                    op.run(mA_last, rw, acc);
                }
            }
        } else {
            for (int blk = b_start; blk < b_end; ++blk) {
                const int k0 = blk << 5;
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < half_cap; i += 4) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = c0 + ix[1];
                    half4 w0 = half4(0.0h), w1 = half4(0.0h);
                    if (n_col < n_embd) {
                        if constexpr (IS_K8) {
                            const int sb = blk >> 3;
                            const uint p = uint(blk & 7) >> 1u;
                            const uint odd = uint(blk) & 1u;
                            device const uint4* tile = reinterpret_cast<device const uint4*>(
                                w_stream + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                            const uint q = uint(ix[0]) >> 2u;
                            const uint4 u = tile[4u * p + q];
                            const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                            w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                            w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                        } else {
                            gr_a10_decode_q8_pair(w_stream + ulong(n_col) * row_bytes + ulong(blk) * 34ul,
                                                  uint(ix[0]), w0, w1);
                        }
                    }
                    rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                    const uint16_t j2 = i + half_cap;
                    rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
                }
                auto mA = tLo.slice(k0, r0);
                op.run(mA, rw, acc);
            }
        }

        if (r0 > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
            gate[sg], dextents<int32_t, 2>(16, 16));
        acc.store(tGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int rm = min(16, rows - r0);
        const int tot_el = rm * 16;
        if (tid < tot_el) {
            const int t_loc = tid >> 4;
            const int f = tid & 15;
            const int col = c0 + f;
            if (col < n_embd) {
                const float4 g_vec = float4(
                    gate[0][tid] + gate[1][tid],
                    gate[2][tid] + gate[3][tid],
                    gate[4][tid] + gate[5][tid],
                    gate[6][tid] + gate[7][tid]);
                const float4 sig_vec = gr_a10_fast_sig4(g_vec);
                const int r_abs = r0 + t_loc;
                const ulong base = ulong(r_abs) * 4ul * ne + ulong(col);
                const float4 x_vec = float4(
                    float(xn_h[base]),
                    float(xn_h[base + ne]),
                    float(xn_h[base + 2ul * ne]),
                    float(xn_h[base + 3ul * ne]));
                const float mean = 0.25f * dot(x_vec, sig_vec);
                const ulong out_idx = ulong(r_abs) * ne + ulong(col);
                out_mixed[out_idx] = mean;
                if (out_xh != nullptr) {
                    out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
                }
            }
        }
    }
}

template [[host_name("poly_a10_gr_up_v5_q8_0")]]
kernel decltype(poly_a10_gr_up_v5_kernel<false>) poly_a10_gr_up_v5_kernel<false>;
template [[host_name("poly_a10_gr_up_v5_q8_k8")]]
kernel decltype(poly_a10_gr_up_v5_kernel<true>) poly_a10_gr_up_v5_kernel<true>;

#endif  // POLY_GR_A10_MPP

// =================================================================================================
// Apple10 GR v5 GZ2 Kernels (opt-in STRATA_METAL_GR_A10_V5_GZ2=1, fast_math=true, rows=17..32):
//   - poly_a10_gr_inj_v5_{q8_0,q8_k8}_r4: Grid {hc, ceil(rows/4), 1}, 256 threads (4 rows/TG, 1 pass).
//   - poly_a10_gr_down_v5_{q8_0,q8_k8}_gz2: Grid {hc_lr/16, sk, 2}, 128 threads (single acc0/TG).
//   - poly_a10_gr_up_v5_{q8_0,q8_k8}_gz2: Grid {ceil(n_embd/16), 1, 2}, 256 threads (1 tile, 1 barrier).
// =================================================================================================

template <bool IS_K8>
kernel void poly_a10_gr_inj_v5_r4_kernel(constant GrA10InjV5Args& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const int j = int(tg.x);
    if (j >= a.hc) return;

    const int r0 = int(tg.y) * 4;
    const int rm = min(4, a.rows - r0);
    if (rm <= 0) return;

    const int hc_dim = a.hc_dim;
    const int nsb = hc_dim >> 8;
    const ulong x4_stride = ulong(hc_dim >> 2);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint ix = uint(lane) >> 4u;
    const uint word = uint(lane) & 15u;
    const uint p = word >> 2u;
    const uint q = word & 3u;

    device const uchar* wrow = a.w_inj + ulong(j) * a.row_bytes;
    device const half4* x4_base = reinterpret_cast<device const half4*>(a.xn_h) + ulong(r0) * x4_stride;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = int(sg) * 2 + int(ix); sb < nsb; sb += 16) {
        uint4 v;
        float d0, d1;
        if constexpr (IS_K8) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
            v = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            d0 = float(dp.x);
            d1 = float(dp.y);
        } else {
            device const uchar* b0 = wrow + ulong(sb) * 272ul + ulong(2u * p) * 34ul;
            device const uchar* b1 = b0 + 34ul;
            d0 = float(*reinterpret_cast<device const half*>(b0));
            d1 = float(*reinterpret_cast<device const half*>(b1));
            v = uint4(gr_a10_rd32_u16(b0 + 2u + 4u * q),
                      gr_a10_rd32_u16(b0 + 18u + 4u * q),
                      gr_a10_rd32_u16(b1 + 2u + 4u * q),
                      gr_a10_rd32_u16(b1 + 18u + 4u * q));
        }

        const float4 w0a = float4(as_type<char4>(v.x)) * d0;
        const float4 w0b = float4(as_type<char4>(v.y)) * d0;
        const float4 w1a = float4(as_type<char4>(v.z)) * d1;
        const float4 w1b = float4(as_type<char4>(v.w)) * d1;

        const ulong sb_off = ulong(sb) * 64ul + ulong(16u * p);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            if (r >= rm) break;
            device const half4* xb = x4_base + ulong(r) * x4_stride + sb_off;
            float4 prod = w0a * float4(xb[q]);
            prod = fma(w0b, float4(xb[4u + q]), prod);
            prod = fma(w1a, float4(xb[8u + q]), prod);
            prod = fma(w1b, float4(xb[12u + q]), prod);
            acc[r] += (prod.x + prod.y) + (prod.z + prod.w);
        }
    }

    threadgroup float red[8][4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        if (r >= rm) break;
        const float sg_sum = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(rm)) {
        const float total = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                          + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
        a.out_inj[ulong(r0 + int(tid)) * ulong(a.hc) + ulong(j)] = total;
    }
}

template [[host_name("poly_a10_gr_inj_v5_q8_0_r4")]]
kernel decltype(poly_a10_gr_inj_v5_r4_kernel<false>) poly_a10_gr_inj_v5_r4_kernel<false>;
template [[host_name("poly_a10_gr_inj_v5_q8_k8_r4")]]
kernel decltype(poly_a10_gr_inj_v5_r4_kernel<true>) poly_a10_gr_inj_v5_r4_kernel<true>;

#ifdef POLY_GR_A10_MPP

template <bool IS_K8>
kernel void poly_a10_gr_down_v5_gz2_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 4;
    const int n0 = int(tg.x) * 16;
    const int hc_lr = a.hc_lr;
    if (n0 >= hc_lr) return;

    const int r0 = int(tg.z) * 16;
    const int rm = min(16, a.rows - r0);
    if (rm <= 0) return;

    const int hc_dim = a.hc_dim;
    const int sk = a.sk;
    const ulong row_bytes = a.row_bytes;

    const int total_splits = sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.xn_h + ulong(r0) * ulong(hc_dim), dextents<int32_t, 2>(hc_dim, rm));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    device const uchar* w_down = a.w_down;
    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        device const uchar* wrow0 = w_down + ulong(ncol0) * row_bytes;
        device const uchar* wrow1 = w_down + ulong(ncol1) * row_bytes;

        if constexpr (IS_K8) {
            const uint q0 = uint(ix0[0]) >> 2u;
            const uint q1 = uint(ix1[0]) >> 2u;
            const int nsb = hc_dim >> 8;
            const int sb_start = (split_id * nsb) / total_splits;
            const int sb_end = ((split_id + 1) * nsb) / total_splits;

#define GR_A10_V5_GZ2_DOWN_K8_PAIR(SB, P, D0A, D0B, D1A, D1B) \
            { \
                const uint4 u0 = t0[4u * (P) + q0]; \
                const uint4 u1 = t1[4u * (P) + q1]; \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    auto mA = tX.slice(((SB) << 8) + ((2 * (P)) << 5), 0); \
                    op.run(mA, rw, acc0); \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                    const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                    const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                    const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    auto mA = tX.slice(((SB) << 8) + ((2 * (P) + 1) << 5), 0); \
                    op.run(mA, rw, acc0); \
                } \
            }

            for (int sb = sb_start; sb < sb_end; ++sb) {
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                const half4 d0_lo = dp0[0];
                const half4 d0_hi = dp0[1];
                const half4 d1_lo = dp1[0];
                const half4 d1_hi = dp1[1];
                GR_A10_V5_GZ2_DOWN_K8_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                GR_A10_V5_GZ2_DOWN_K8_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                GR_A10_V5_GZ2_DOWN_K8_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                GR_A10_V5_GZ2_DOWN_K8_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
            }
#undef GR_A10_V5_GZ2_DOWN_K8_PAIR
        } else {
            const uint l0 = uint(ix0[0]);
            const uint l1 = uint(ix1[0]);
            const int n_blks = hc_dim >> 5;
            const int b_start = (split_id * n_blks) / total_splits;
            const int b_end = ((split_id + 1) * n_blks) / total_splits;
            device const uchar* bl0 = wrow0 + ulong(b_start) * 34ul;
            device const uchar* bl1 = wrow1 + ulong(b_start) * 34ul;

            if (b_start < b_end) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                for (int blk = b_start; blk + 1 < b_end; ++blk) {
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    bl0 += 34ul;
                    bl1 += 34ul;
                    gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                    gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                    auto mA = tX.slice(blk << 5, 0);
                    op.run(mA, rw, acc0);
                }
                rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA_last = tX.slice((b_end - 1) << 5, 0);
                op.run(mA_last, rw, acc0);
            }
        }
    } else {
        const int n_blks = hc_dim >> 5;
        const int b_start = (split_id * n_blks) / total_splits;
        const int b_end = ((split_id + 1) * n_blks) / total_splits;
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < hc_lr) {
                    if constexpr (IS_K8) {
                        const int sb = blk >> 3;
                        const uint p = uint(blk & 7) >> 1u;
                        const uint odd = uint(blk) & 1u;
                        device const uint4* tile = reinterpret_cast<device const uint4*>(
                            w_down + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                        const uint q = uint(ix[0]) >> 2u;
                        const uint4 u = tile[4u * p + q];
                        const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                        w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                        w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                    } else {
                        gr_a10_decode_q8_pair(w_down + ulong(n_col) * row_bytes + ulong(blk) * 34ul,
                                              uint(ix[0]), w0, w1);
                    }
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc0);
        }
    }

    threadgroup float red[K_SG][256];
    threadgroup uint s_last;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(16, 16));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = rm * 16;

    if (sk == 1) {
        for (int it = tid; it < tot; it += 128) {
            const int t = r0 + (it >> 4);
            const int lr = n0 + (it & 15);
            const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
            const float v = sum * 0.25f;
            a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
                half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
        }
        return;
    }

    const uint flat_tile = uint(tg.z) * uint(hc_lr >> 4) + uint(tg.x);
    const ulong tile_base = ulong(flat_tile) * ulong(sk) * 256ul;
    const ulong my_base = tile_base + ulong(tg.y) * 256ul;
    for (int it = tid; it < tot; it += 128) {
        const float part_v = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        red[0][it] = part_v;
        a.down_part[my_base + ulong(it)] = part_v;
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint arr_idx = flat_tile * a.arrive_stride;
    if (tid == 0) {
        s_last = (atomic_fetch_add_explicit(&a.down_arrive[arr_idx], 1u, memory_order_relaxed) == uint(sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (int it = tid; it < tot; it += 128) {
        const int t = r0 + (it >> 4);
        const int lr = n0 + (it & 15);
        float sum = 0.0f;
        for (int s = 0; s < sk; ++s) {
            sum += (s == int(tg.y)) ? red[0][it] : a.down_part[tile_base + ulong(s) * 256ul + ulong(it)];
        }
        const float v = sum * 0.25f;
        a.lo_h[ulong(t) * ulong(hc_lr) + ulong(lr)] =
            half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        atomic_store_explicit(&a.down_arrive[arr_idx], 0u, memory_order_relaxed);
    }
}

template [[host_name("poly_a10_gr_down_v5_q8_0_gz2")]]
kernel decltype(poly_a10_gr_down_v5_gz2_kernel<false>) poly_a10_gr_down_v5_gz2_kernel<false>;
template [[host_name("poly_a10_gr_down_v5_q8_k8_gz2")]]
kernel decltype(poly_a10_gr_down_v5_gz2_kernel<true>) poly_a10_gr_down_v5_gz2_kernel<true>;

template <bool IS_K8>
kernel void poly_a10_gr_up_v5_gz2_kernel(constant GrA10UpArgs& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n_embd;
    const int c0 = int(tg.x) * 16;
    if (c0 >= n_embd) return;

    const int r0 = int(tg.z) * 16;
    const int rm = min(16, a.rows - r0);
    if (rm <= 0) return;

    const int hc_lr = a.hc_lr;
    const ulong row_bytes = a.row_bytes;
    const int n_blks = hc_lr >> 5;
    const int s = int(sg) >> 1;
    const int ks = int(sg) & 1;
    const int tid = int(sg) * 32 + int(lane);

    const int b_start = (ks * n_blks) / 2;
    const int b_end = ((ks + 1) * n_blks) / 2;

    device const uchar* w_stream = a.w_up + ulong(s) * ulong(n_embd) * row_bytes;

    threadgroup float gate[8][256];
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        a.lo_h + ulong(r0) * ulong(hc_lr), dextents<int32_t, 2>(hc_lr, rm));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tLo.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = c0 + ix0[1];
        const uint l0 = uint(ix0[0]);
        const int ncol1 = c0 + ix1[1];
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < n_embd);
        const bool v1 = (ncol1 < n_embd);
        if constexpr (IS_K8) {
            device const uchar* wrow0 = v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream;
            device const uchar* wrow1 = v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream;
            const uint q0 = l0 >> 2u;
            const uint q1 = l1 >> 2u;
            const int nsb = hc_lr >> 8;

#define GR_A10_V5_GZ2_UP_K8_PAIR(SB, P, D0A, D0B, D1A, D1B) \
            { \
                const uint4 u0 = v0 ? t0[4u * (P) + q0] : uint4(0u); \
                const uint4 u1 = v1 ? t1[4u * (P) + q1] : uint4(0u); \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    auto mA = tLo.slice(((SB) << 8) + ((2 * (P)) << 5), 0); \
                    op.run(mA, rw, acc); \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                    const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                    const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                    const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w; \
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    auto mA = tLo.slice(((SB) << 8) + ((2 * (P) + 1) << 5), 0); \
                    op.run(mA, rw, acc); \
                } \
            }

            if (nsb == 1) {
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0);
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1);
                if (ks == 0) {
                    const half4 d0_lo = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[0] : half4(0.0h);
                    const half4 d1_lo = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[0] : half4(0.0h);
                    GR_A10_V5_GZ2_UP_K8_PAIR(0, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                    GR_A10_V5_GZ2_UP_K8_PAIR(0, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                } else {
                    const half4 d0_hi = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[1] : half4(0.0h);
                    const half4 d1_hi = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[1] : half4(0.0h);
                    GR_A10_V5_GZ2_UP_K8_PAIR(0, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                    GR_A10_V5_GZ2_UP_K8_PAIR(0, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                }
            } else {
                const int sb_start = (ks * nsb) / 2;
                const int sb_end = ((ks + 1) * nsb) / 2;
                for (int sb = sb_start; sb < sb_end; ++sb) {
                    device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                    device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                    half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h);
                    half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h);
                    if (v0) {
                        device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                        d0_lo = dp0[0]; d0_hi = dp0[1];
                    }
                    if (v1) {
                        device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                        d1_lo = dp1[0]; d1_hi = dp1[1];
                    }
                    GR_A10_V5_GZ2_UP_K8_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                    GR_A10_V5_GZ2_UP_K8_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                    GR_A10_V5_GZ2_UP_K8_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                    GR_A10_V5_GZ2_UP_K8_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                }
            }
#undef GR_A10_V5_GZ2_UP_K8_PAIR
        } else {
            device const uchar* bl0 = (v0 ? (w_stream + ulong(ncol0) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
            device const uchar* bl1 = (v1 ? (w_stream + ulong(ncol1) * row_bytes) : w_stream) + ulong(b_start) * 34ul;
            if (b_start < b_end) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                for (int blk = b_start; blk + 1 < b_end; ++blk) {
                    rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                    rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    bl0 += 34ul;
                    bl1 += 34ul;
                    if (v0) gr_a10_decode_q8_pair(bl0, l0, w0a, w0b);
                    if (v1) gr_a10_decode_q8_pair(bl1, l1, w1a, w1b);
                    auto mA = tLo.slice(blk << 5, 0);
                    op.run(mA, rw, acc);
                }
                rw[0] = w0a.x;  rw[1] = w0a.y;  rw[2] = w0a.z;  rw[3] = w0a.w;
                rw[8] = w0b.x;  rw[9] = w0b.y;  rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x;  rw[5] = w1a.y;  rw[6] = w1a.z;  rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA_last = tLo.slice((b_end - 1) << 5, 0);
                op.run(mA_last, rw, acc);
            }
        }
    } else {
        for (int blk = b_start; blk < b_end; ++blk) {
            const int k0 = blk << 5;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = c0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < n_embd) {
                    if constexpr (IS_K8) {
                        const int sb = blk >> 3;
                        const uint p = uint(blk & 7) >> 1u;
                        const uint odd = uint(blk) & 1u;
                        device const uint4* tile = reinterpret_cast<device const uint4*>(
                            w_stream + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                        const uint q = uint(ix[0]) >> 2u;
                        const uint4 u = tile[4u * p + q];
                        const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                        w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                        w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                    } else {
                        gr_a10_decode_q8_pair(w_stream + ulong(n_col) * row_bytes + ulong(blk) * 34ul,
                                              uint(ix[0]), w0, w1);
                    }
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tLo.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGate(
        gate[sg], dextents<int32_t, 2>(16, 16));
    acc.store(tGate);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = rm * 16;
    if (tid < tot_el) {
        const int t_loc = tid >> 4;
        const int f = tid & 15;
        const int col = c0 + f;
        if (col < n_embd) {
            const float4 g_vec = float4(
                gate[0][tid] + gate[1][tid],
                gate[2][tid] + gate[3][tid],
                gate[4][tid] + gate[5][tid],
                gate[6][tid] + gate[7][tid]);
            const float4 sig_vec = gr_a10_fast_sig4(g_vec);
            const int r_abs = r0 + t_loc;
            const ulong ne = ulong(n_embd);
            const ulong base = ulong(r_abs) * 4ul * ne + ulong(col);
            const float4 x_vec = float4(
                float(a.xn_h[base]),
                float(a.xn_h[base + ne]),
                float(a.xn_h[base + 2ul * ne]),
                float(a.xn_h[base + 3ul * ne]));
            const float mean = 0.25f * dot(x_vec, sig_vec);
            const ulong out_idx = ulong(r_abs) * ne + ulong(col);
            a.out_mixed[out_idx] = mean;
            if (a.out_xh != nullptr) {
                a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
            }
        }
    }
}

template [[host_name("poly_a10_gr_up_v5_q8_0_gz2")]]
kernel decltype(poly_a10_gr_up_v5_gz2_kernel<false>) poly_a10_gr_up_v5_gz2_kernel<false>;
template [[host_name("poly_a10_gr_up_v5_q8_k8_gz2")]]
kernel decltype(poly_a10_gr_up_v5_gz2_kernel<true>) poly_a10_gr_up_v5_gz2_kernel<true>;

#endif  // POLY_GR_A10_MPP

// =================================================================================================
// Line 32B: Fused Single-Dispatch TG-Local Pure-SIMT TileQ8_0_K8 GR Down+Inject (sk=1, 0 atomics)
//           & 0-TGSM 0-Barrier Pure-SIMT TileQ8_0_K8 GR Up (compiled with fast_math=true).
// =================================================================================================

static inline void gr_a10_simt_down_inj_store(constant GrA10DownArgs& a, int col, int row_abs, float sum) {
    const int hc_lr = a.hc_lr;
    if (col < hc_lr) {
        const float v = sum * 0.25f;
        a.lo_h[ulong(row_abs) * ulong(hc_lr) + ulong(col)] =
            half(clamp(v * gr_a10_fast_sig(v), -65504.0f, 65504.0f));
    } else if (a.out_inj != nullptr) {
        const int hc = a.n_out - hc_lr;
        const int j = col - hc_lr;
        a.out_inj[ulong(row_abs) * ulong(hc) + ulong(j)] = sum;
    }
}

// Grid: {n_out, 1, 1}, Threads: K_SG * 32. Exact ROWS specialization for rows in 1..8 (FP16-FMA inner loop).
template <int K_SG, int ROWS>
kernel void poly_a10_gr_down_inj_simt_k8_r_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                                  uint tg [[threadgroup_position_in_grid]],
                                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                                  ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 4 || K_SG == 8, "r_kernel only supports K_SG == 4 or 8");
    const int col = int(tg);
    if (col >= a.n_out) return;

    const int hc_lr = a.hc_lr;
    device const uchar* wrow = (col >= hc_lr && a.w_inj != nullptr)
                                   ? (a.w_inj + ulong(col - hc_lr) * a.row_bytes)
                                   : (a.w_down + ulong(col) * a.row_bytes);

    const int nsb = a.hc_dim >> 8;
    const ulong x4_stride = ulong(a.hc_dim >> 2);
    const uint sb_l = uint(lane) >> 4u;
    const uint word = uint(lane) & 15u;
    const uint p = word >> 2u;
    const uint q = word & 3u;
    device const half4* x4 = reinterpret_cast<device const half4*>(a.xn_h);

    float acc[ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int sb = int(sg) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
        const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
        half4 xa[ROWS], xb[ROWS], xc[ROWS], xd[ROWS];
#pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
            xa[r] = xp[0];
            xb[r] = xp[4];
            xc[r] = xp[8];
            xd[r] = xp[12];
        }
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
        const uint4 u = tile[word];
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
        const half d0_h = dp.x, d1_h = dp.y;
        const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
        const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
        const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
        const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
#pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            half4 pr = wa * xa[r];
            pr = fma(wb, xb[r], pr);
            pr = fma(wc, xc[r], pr);
            pr = fma(wd, xd[r], pr);
            acc[r] += float(pr.x + pr.y) + float(pr.z + pr.w);
        }
    }

    threadgroup float red[K_SG][ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && int(lane) < ROWS) {
        float sum;
        if constexpr (K_SG == 8) {
            sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                  ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        } else {
            sum = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        }
        gr_a10_simt_down_inj_store(a, col, int(lane), sum);
    }
}

// Grid: {n_out, (rows + 3) / 4, 1}, Threads: K_SG * 32.
// Low-register high-occupancy 4 rows/TG tile (branchless fast path for rm==4, FP16-FMA inner loop).
template <int K_SG>
kernel void poly_a10_gr_down_inj_simt_k8_m4_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                                   uint2 tg [[threadgroup_position_in_grid]],
                                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 2, "m4_kernel only supports K_SG == 2");
    const int col = int(tg.x);
    if (col >= a.n_out) return;

    const int r0 = int(tg.y) * 4;
    const int rm = min(4, a.rows - r0);
    if (rm <= 0) return;

    const int hc_lr = a.hc_lr;
    device const uchar* wrow = (col >= hc_lr && a.w_inj != nullptr)
                                   ? (a.w_inj + ulong(col - hc_lr) * a.row_bytes)
                                   : (a.w_down + ulong(col) * a.row_bytes);

    const int nsb = a.hc_dim >> 8;
    const ulong x4_stride = ulong(a.hc_dim >> 2);
    const uint sb_l = uint(lane) >> 4u;
    const uint word = uint(lane) & 15u;
    const uint p = word >> 2u;
    const uint q = word & 3u;
    device const half4* x4 = reinterpret_cast<device const half4*>(a.xn_h) + ulong(r0) * x4_stride;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (rm == 4) {
        for (int sb = int(sg) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
            const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
            half4 xa[4], xb[4], xc[4], xd[4];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
                xa[r] = xp[0];
                xb[r] = xp[4];
                xc[r] = xp[8];
                xd[r] = xp[12];
            }
            device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            const half d0_h = dp.x, d1_h = dp.y;
            const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
            const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
            const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
            const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                half4 pr = wa * xa[r];
                pr = fma(wb, xb[r], pr);
                pr = fma(wc, xc[r], pr);
                pr = fma(wd, xd[r], pr);
                acc[r] += float(pr.x + pr.y) + float(pr.z + pr.w);
            }
        }
    } else {
        for (int sb = int(sg) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            const half d0_h = dp.x, d1_h = dp.y;
            const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
            const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
            const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
            const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
            const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                if (r >= rm) break;
                device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
                half4 pr = wa * xp[0];
                pr = fma(wb, xp[4], pr);
                pr = fma(wc, xp[8], pr);
                pr = fma(wd, xp[12], pr);
                acc[r] += float(pr.x + pr.y) + float(pr.z + pr.w);
            }
        }
    }

    threadgroup float red[K_SG][4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        if (r >= rm) break;
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && int(lane) < rm) {
        const float sum = red[0][lane] + red[1][lane];
        gr_a10_simt_down_inj_store(a, col, r0 + int(lane), sum);
    }
}

// Grid: {n_out, (rows + 7) / 8, 1}, Threads: K_SG * 32. 8 rows/TG tile (branchless fast path for rm==8, FP16-FMA).
template <int K_SG>
kernel void poly_a10_gr_down_inj_simt_k8_m8_kernel(constant GrA10DownArgs& a [[buffer(0)]],
                                                   uint2 tg [[threadgroup_position_in_grid]],
                                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 4, "m8_kernel only supports K_SG == 4");
    const int col = int(tg.x);
    if (col >= a.n_out) return;

    const int r0 = int(tg.y) * 8;
    const int rm = min(8, a.rows - r0);
    if (rm <= 0) return;

    const int hc_lr = a.hc_lr;
    device const uchar* wrow = (col >= hc_lr && a.w_inj != nullptr)
                                   ? (a.w_inj + ulong(col - hc_lr) * a.row_bytes)
                                   : (a.w_down + ulong(col) * a.row_bytes);

    const int nsb = a.hc_dim >> 8;
    const ulong x4_stride = ulong(a.hc_dim >> 2);
    const uint sb_l = uint(lane) >> 4u;
    const uint word = uint(lane) & 15u;
    const uint p = word >> 2u;
    const uint q = word & 3u;
    device const half4* x4 = reinterpret_cast<device const half4*>(a.xn_h) + ulong(r0) * x4_stride;

    float acc[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (rm == 8) {
        for (int sb = int(sg) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
            const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
            half4 xa[8], xb[8], xc[8], xd[8];
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
                xa[r] = xp[0];
                xb[r] = xp[4];
                xc[r] = xp[8];
                xd[r] = xp[12];
            }
            device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            const half d0_h = dp.x, d1_h = dp.y;
            const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
            const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
            const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
            const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                half4 pr = wa * xa[r];
                pr = fma(wb, xb[r], pr);
                pr = fma(wc, xc[r], pr);
                pr = fma(wd, xd[r], pr);
                acc[r] += float(pr.x + pr.y) + float(pr.z + pr.w);
            }
        }
    } else {
        for (int sb = int(sg) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            const half d0_h = dp.x, d1_h = dp.y;
            const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
            const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
            const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
            const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
            const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                if (r >= rm) break;
                device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
                half4 pr = wa * xp[0];
                pr = fma(wb, xp[4], pr);
                pr = fma(wc, xp[8], pr);
                pr = fma(wd, xp[12], pr);
                acc[r] += float(pr.x + pr.y) + float(pr.z + pr.w);
            }
        }
    }

    threadgroup float red[K_SG][8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
        if (r >= rm) break;
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && int(lane) < rm) {
        const float sum = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        gr_a10_simt_down_inj_store(a, col, r0 + int(lane), sum);
    }
}

#define GR_A10_INST_DOWN_INJ_SIMT_R(KSG, R) \
    template [[host_name("poly_a10_gr_down_inj_simt_k8_ksg" #KSG "_r" #R)]] \
    kernel decltype(poly_a10_gr_down_inj_simt_k8_r_kernel<KSG, R>) poly_a10_gr_down_inj_simt_k8_r_kernel<KSG, R>;

GR_A10_INST_DOWN_INJ_SIMT_R(4, 1)
GR_A10_INST_DOWN_INJ_SIMT_R(4, 2)
GR_A10_INST_DOWN_INJ_SIMT_R(4, 3)
GR_A10_INST_DOWN_INJ_SIMT_R(4, 4)
GR_A10_INST_DOWN_INJ_SIMT_R(4, 5)
GR_A10_INST_DOWN_INJ_SIMT_R(4, 6)
GR_A10_INST_DOWN_INJ_SIMT_R(8, 7)
GR_A10_INST_DOWN_INJ_SIMT_R(8, 8)

#undef GR_A10_INST_DOWN_INJ_SIMT_R

template [[host_name("poly_a10_gr_down_inj_simt_k8_ksg2_m4")]]
kernel decltype(poly_a10_gr_down_inj_simt_k8_m4_kernel<2>) poly_a10_gr_down_inj_simt_k8_m4_kernel<2>;
template [[host_name("poly_a10_gr_down_inj_simt_k8_ksg4_m8")]]
kernel decltype(poly_a10_gr_down_inj_simt_k8_m8_kernel<4>) poly_a10_gr_down_inj_simt_k8_m8_kernel<4>;

// ---- 0-TGSM 0-Barrier Pure-SIMT TileQ8_0_K8 GR Up + Gate Mean (FP16-FMA inner loop, rows=1..8) ----
// Grid: {(n_embd + 15) / 16, 1, 1}, Threads: 256 (16 half-warps).
template <int ROWS>
static inline void gr_a10_up_simt_k8_fixed(constant GrA10UpArgs& a, int col, uint word, uint p, uint q) {
    const int nsb = a.hc_lr >> 8;
    const ulong lo4_stride = ulong(a.hc_lr >> 2);
    device const half4* lo4 = reinterpret_cast<device const half4*>(a.lo_h);
    const ulong stream_stride = ulong(a.n_embd) * a.row_bytes;
    device const uchar* w0 = a.w_up + ulong(col) * a.row_bytes;

    float acc0[ROWS], acc1[ROWS], acc2[ROWS], acc3[ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        acc2[r] = 0.0f;
        acc3[r] = 0.0f;
    }

    if (nsb == 1) {
        const ulong off = ulong(16u * p) + ulong(q);
        half4 xa[ROWS], xb[ROWS], xc[ROWS], xd[ROWS];
#pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            device const half4* lp = lo4 + ulong(r) * lo4_stride + off;
            xa[r] = lp[0];
            xb[r] = lp[4];
            xc[r] = lp[8];
            xd[r] = lp[12];
        }
#pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(w0 + ulong(s) * stream_stride);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            const half d0_h = dp.x, d1_h = dp.y;
            const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
            const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
            const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
            const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
#pragma clang loop unroll(full)
            for (int r = 0; r < ROWS; ++r) {
                half4 pr = wa * xa[r];
                pr = fma(wb, xb[r], pr);
                pr = fma(wc, xc[r], pr);
                pr = fma(wd, xd[r], pr);
                const float v = float(pr.x + pr.y) + float(pr.z + pr.w);
                if (s == 0) acc0[r] = v;
                else if (s == 1) acc1[r] = v;
                else if (s == 2) acc2[r] = v;
                else acc3[r] = v;
            }
        }
    } else {
        for (int sb = 0; sb < nsb; ++sb) {
            const ulong off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
            half4 xa[ROWS], xb[ROWS], xc[ROWS], xd[ROWS];
#pragma clang loop unroll(full)
            for (int r = 0; r < ROWS; ++r) {
                device const half4* lp = lo4 + ulong(r) * lo4_stride + off;
                xa[r] = lp[0];
                xb[r] = lp[4];
                xc[r] = lp[8];
                xd[r] = lp[12];
            }
#pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                device const uint4* tile = reinterpret_cast<device const uint4*>(
                    w0 + ulong(s) * stream_stride + ulong(sb) * 272ul);
                const uint4 u = tile[word];
                const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
                const half d0_h = dp.x, d1_h = dp.y;
                const half4 wa = half4(as_type<char4>(u.x)) * d0_h;
                const half4 wb = half4(as_type<char4>(u.y)) * d0_h;
                const half4 wc = half4(as_type<char4>(u.z)) * d1_h;
                const half4 wd = half4(as_type<char4>(u.w)) * d1_h;
#pragma clang loop unroll(full)
                for (int r = 0; r < ROWS; ++r) {
                    half4 pr = wa * xa[r];
                    pr = fma(wb, xb[r], pr);
                    pr = fma(wc, xc[r], pr);
                    pr = fma(wd, xd[r], pr);
                    const float v = float(pr.x + pr.y) + float(pr.z + pr.w);
                    if (s == 0) acc0[r] += v;
                    else if (s == 1) acc1[r] += v;
                    else if (s == 2) acc2[r] += v;
                    else acc3[r] += v;
                }
            }
        }
    }

    // 4-step half-warp butterfly reduction (0 TGSM, 0 barriers): lane word==r collects float4(g0..g3).
    float4 my_g = float4(0.0f);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        float g0 = acc0[r];
        float g1 = acc1[r];
        float g2 = acc2[r];
        float g3 = acc3[r];
        g0 += simd_shuffle_xor(g0, 8u); g0 += simd_shuffle_xor(g0, 4u);
        g0 += simd_shuffle_xor(g0, 2u); g0 += simd_shuffle_xor(g0, 1u);
        g1 += simd_shuffle_xor(g1, 8u); g1 += simd_shuffle_xor(g1, 4u);
        g1 += simd_shuffle_xor(g1, 2u); g1 += simd_shuffle_xor(g1, 1u);
        g2 += simd_shuffle_xor(g2, 8u); g2 += simd_shuffle_xor(g2, 4u);
        g2 += simd_shuffle_xor(g2, 2u); g2 += simd_shuffle_xor(g2, 1u);
        g3 += simd_shuffle_xor(g3, 8u); g3 += simd_shuffle_xor(g3, 4u);
        g3 += simd_shuffle_xor(g3, 2u); g3 += simd_shuffle_xor(g3, 1u);
        if (int(word) == r) {
            my_g = float4(g0, g1, g2, g3);
        }
    }

    if (int(word) < ROWS) {
        const float4 sig_vec = gr_a10_fast_sig4(my_g);
        const ulong ne = ulong(a.n_embd);
        const int r_abs = int(word);
        const ulong base = ulong(r_abs) * 4ul * ne + ulong(col);
        const float4 x_vec = float4(
            float(a.xn_h[base]),
            float(a.xn_h[base + ne]),
            float(a.xn_h[base + 2ul * ne]),
            float(a.xn_h[base + 3ul * ne]));
        const float mean = 0.25f * dot(x_vec, sig_vec);
        const ulong out_idx = ulong(r_abs) * ne + ulong(col);
        a.out_mixed[out_idx] = mean;
        if (a.out_xh != nullptr) {
            a.out_xh[out_idx] = half(clamp(mean, -65504.0f, 65504.0f));
        }
    }
}

template <int ROWS>
kernel void poly_a10_gr_up_simt_k8_r_kernel(constant GrA10UpArgs& a [[buffer(0)]],
                                            uint tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    const uint half_id = tid >> 4u;
    const uint word = tid & 15u;
    const int col = int(tg) * 16 + int(half_id);
    if (col >= a.n_embd) return;
    gr_a10_up_simt_k8_fixed<ROWS>(a, col, word, word >> 2u, word & 3u);
}

#define GR_A10_INST_UP_SIMT_R(R) \
    template [[host_name("poly_a10_gr_up_simt_k8_r" #R)]] \
    kernel decltype(poly_a10_gr_up_simt_k8_r_kernel<R>) poly_a10_gr_up_simt_k8_r_kernel<R>;

GR_A10_INST_UP_SIMT_R(1)
GR_A10_INST_UP_SIMT_R(2)
GR_A10_INST_UP_SIMT_R(3)
GR_A10_INST_UP_SIMT_R(4)
GR_A10_INST_UP_SIMT_R(5)
GR_A10_INST_UP_SIMT_R(6)
GR_A10_INST_UP_SIMT_R(7)
GR_A10_INST_UP_SIMT_R(8)

#undef GR_A10_INST_UP_SIMT_R
