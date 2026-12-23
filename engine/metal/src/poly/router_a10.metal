// metal/src/poly/router_a10.metal - Apple10 Metal 4 Router + Shared-Expert Gate and Fused Route+Group:
//   - poly_a10_router_shgate_{bf16,f32}: COOP_K4 matmul2d<16, 16, 32> (K_SG=4, 128 threads/TG)
//     BF16/F32 router with single-dispatch atomic Cross-TG Split-K (coherent(device) part_sk +
//     tile_arrive) and optional fused FP32 shared-expert gate dot in 1 dispatch.
//   - poly_a10_route_group_desc: 1-TG 256-thread (8-warp) fused top-K softmax routing +
//     descending-m MmvqIdsGroup builder (ascending expert_id tie-break) with zero DRAM read of d_ids.
//   - poly_a10_route_group_desc_v2: O(1)-per-thread 3-barrier bitmap counting-sort variant of
//     poly_a10_route_group_desc (bit-for-bit identical output, zero O(N^2) loops on normal path).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct RouterA10Args {
    device const void* w_gate;               // BF16 (ushort) or F32 (float) [n_expert, n_embd]
    device const float* w_sh_gate;           // F32 [n_embd], nullable
    device half* x_h;                        // FP16 [rows, n_embd]
    device const float* xn;                  // F32 [rows, n_embd], nullable (used for w_sh_gate)
    device float* rl_out;                    // F32 [rows, n_expert]
    device float* sg_out;                    // F32 [rows], nullable
    coherent(device) device float* part_sk;  // F32 [n_tiles, sk, 256], nullable when sk == 1
    device atomic_uint* tile_arrive;         // uint32 [n_tiles], nullable when sk == 1
    int n_embd;
    int n_expert;
    int rows;
    int sk;
};
static_assert(sizeof(RouterA10Args) == 80, "RouterA10Args size mismatch");

struct RouterA10RouteGroupArgs {
    device const float* logits;              // F32 [rows, experts]
    device int* ids;                         // int32 [rows, used]
    device float* weights;                   // F32 [rows, used]
    device MmvqIdsGroup* grp;                // 3080-byte MmvqIdsGroup
    int experts;
    int used;
    int rows;
    float in_scale;
    float w_scale;
    int pad;
};
static_assert(sizeof(RouterA10RouteGroupArgs) == 56, "RouterA10RouteGroupArgs size mismatch");

static inline half4 router_a10_load_h4_bf16(device const ushort* row_ptr, int k) {
    const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(row_ptr + k));
    const float4 f = as_type<float4>(uint4(u) << 16u);
    return half4(clamp(f, -65504.0f, 65504.0f));
}

static inline half4 router_a10_load_h4_f32(device const float* row_ptr, int k) {
    const float4 f = float4(*reinterpret_cast<device const packed_float4*>(row_ptr + k));
    return half4(clamp(f, -65504.0f, 65504.0f));
}

template <bool IS_BF16>
static inline half4 router_a10_load_h4(device const void* w_gate, int n_embd, int n_col, int k) {
    if constexpr (IS_BF16) {
        device const ushort* row_ptr = static_cast<device const ushort*>(w_gate) + ulong(n_col) * ulong(n_embd);
        return router_a10_load_h4_bf16(row_ptr, k);
    } else {
        device const float* row_ptr = static_cast<device const float*>(w_gate) + ulong(n_col) * ulong(n_embd);
        return router_a10_load_h4_f32(row_ptr, k);
    }
}

// ---- Kernel 1: COOP_K4 matmul2d<16, 16, 32> BF16/F32 Router + Atomic Split-K + Shared-Expert Gate ----
// Grid: {ceil(n_expert / 16) + (has_sh ? 1 : 0), sk, 1}, Threads: 128 (K_SG = 4).
template <bool IS_BF16>
kernel void poly_a10_router_shgate(constant RouterA10Args& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 4;

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint last_arrived;

    const uint tid = uint(sg) * 32u + uint(lane);
    const int n_tiles = (a.n_expert + TN - 1) >> 4;

    // Extra TG (tg.x == n_tiles, tg.y == 0, tg.z == 0) computes the shared-expert scalar gate dot across all rows.
    if (int(tg.x) == n_tiles) {
        if (tg.y != 0u || tg.z != 0u || a.w_sh_gate == nullptr || a.sg_out == nullptr) return;
        const int n4 = a.n_embd >> 2;
        device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(a.w_sh_gate);
        for (int r0 = 0; r0 < a.rows; r0 += 16) {
            const int rm = min(16, a.rows - r0);
            if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            float acc[16];
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            if (a.xn != nullptr) {
                device const packed_float4* x4 =
                    reinterpret_cast<device const packed_float4*>(a.xn) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            } else {
                device const half4* x4h =
                    reinterpret_cast<device const half4*>(a.x_h) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4h[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            }

            for (int r = 0; r < rm; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u) red[0][r * 4 + int(sg)] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < rm) {
                const int base = int(tid) * 4;
                a.sg_out[r0 + int(tid)] =
                    (red[0][base] + red[0][base + 1]) + (red[0][base + 2] + red[0][base + 3]);
            }
        }
        return;
    }

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.n_expert) return;

    const int m_tile = int(tg.z);
    const int r0 = m_tile * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    const int total_splits = a.sk * K_SG;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int n_k32 = a.n_embd >> 5;
    const int k_start = ((split_id * n_k32) / total_splits) << 5;
    const int k_end = (((split_id + 1) * n_k32) / total_splits) << 5;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.x_h + ulong(r0) * ulong(a.n_embd), dextents<int32_t, 2>(a.n_embd, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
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
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < a.n_expert);
        const bool v1 = (ncol1 < a.n_expert);

        if constexpr (IS_BF16) {
            device const ushort* w_base = static_cast<device const ushort*>(a.w_gate);
            device const ushort* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const ushort* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        } else {
            device const float* w_base = static_cast<device const float*>(a.w_gate);
            device const float* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const float* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < a.n_expert) {
                    w0 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0]);
                    w1 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0] + 16);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el = tile_rows * TN;
    if (a.sk == 1) {
        for (int it = int(tid); it < tot_el; it += 128) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.n_expert) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                a.rl_out[ulong(r0 + r) * ulong(a.n_expert) + ulong(n0 + f)] = sum;
            }
        }
        return;
    }

    // Single-dispatch Cross-TG Split-K reduction via coherent(device) part_sk and atomic tile_arrive.
    const uint sk_tile_idx = tg.z * uint(n_tiles) + tg.x;
    const ulong tile_base = ulong(sk_tile_idx) * ulong(a.sk) * 256ul;
    const ulong my_part = tile_base + ulong(tg.y) * 256ul;
    for (int it = int(tid); it < tot_el; it += 128) {
        const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
        a.part_sk[my_part + ulong(it)] = sum;
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&a.tile_arrive[sk_tile_idx], 1u, memory_order_relaxed);
        last_arrived = (prev == uint(a.sk - 1)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last_arrived == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int it = int(tid); it < tot_el; it += 128) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.n_expert) {
            float tot = a.part_sk[tile_base + ulong(it)];
            for (int s = 1; s < a.sk; ++s) {
                tot += a.part_sk[tile_base + ulong(s) * 256ul + ulong(it)];
            }
            a.rl_out[ulong(r0 + r) * ulong(a.n_expert) + ulong(n0 + f)] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0u) {
        atomic_store_explicit(&a.tile_arrive[sk_tile_idx], 0u, memory_order_relaxed);
    }
}

template [[host_name("poly_a10_router_shgate_bf16")]]
kernel decltype(poly_a10_router_shgate<true>) poly_a10_router_shgate<true>;
template [[host_name("poly_a10_router_shgate_f32")]]
kernel decltype(poly_a10_router_shgate<false>) poly_a10_router_shgate<false>;

// ---- Kernel 1b: V2 Router + Shared-Expert Gate (opt-in STRATA_METAL_ROUTER_A10_V2=1, fast_math=true) ----
// Primary (USE_SK=false, sk=1, K_SG=8, 256 threads/TG, red[8][256]=8 KiB TGSM):
//   - Zero part_sk, zero tile_arrive, zero coherent(device), zero seq_cst fences.
//   - TM32=false (rows <= 16): grid = {n_tiles + (has_sh ? 1 : 0), 1, 1}.
//   - TM32=true  (rows in [17, 32]): dual acc0/acc1 sharing ONE BF16/F32 weight load (reusing red sequentially ->
//     0 extra TGSM, 1x w_gate read) + 2 parallel sh_gate TGs (tg.x == n_tiles for rows 0..15, n_tiles+1 for 16..rows-1).
// Split-K A/B (USE_SK=true, sk in {2,4}, K_SG=4, 128 threads/TG, TM32 for rows > 16):
//   - 128B cache-line padded tile_arrive (stride 32 uint32s -> zero false sharing across tiles).
//   - Last-arriving TG reuses its own reduced partial sum in registers (skips coherent readback of its own slice).
template <bool IS_BF16, int K_SG, bool TM32, bool USE_SK>
kernel void poly_a10_router_shgate_v2(constant RouterA10Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int THREADS = K_SG * 32;
    constexpr uint kTileArriveStrideU32 = 32u;  // 128 B per tile

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint last_arrived;

    const uint tid = uint(sg) * 32u + uint(lane);
    const int n_tiles = (a.n_expert + TN - 1) >> 4;

    // Extra TG(s) (tg.x >= n_tiles, tg.y == 0) compute shared-expert scalar gate dot in parallel across 16-row tiles.
    // Runs identical 128-thread (sg < 4) reduction for both K_SG=4 and K_SG=8 so sg_out matches across K_SG & TM32.
    if (int(tg.x) >= n_tiles) {
        if (tg.y != 0u || a.w_sh_gate == nullptr || a.sg_out == nullptr) return;
        const int sh_tile = int(tg.x) - n_tiles;
        if (!TM32 && sh_tile != 0) return;
        const int r0 = TM32 ? (sh_tile * 16) : 0;
        const int rm = min(16, a.rows - r0);
        if (rm <= 0) return;

        if (sg < 4u) {
            const int n4 = a.n_embd >> 2;
            device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(a.w_sh_gate);
            float acc[16];
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            if (a.xn != nullptr) {
                device const packed_float4* x4 =
                    reinterpret_cast<device const packed_float4*>(a.xn) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            } else {
                device const half4* x4h =
                    reinterpret_cast<device const half4*>(a.x_h) + ulong(r0) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rm; ++r) {
                        acc[r] += dot(wf, float4(x4h[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            }

            for (int r = 0; r < rm; ++r) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u) red[0][r * 4 + int(sg)] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < rm) {
            const int base = int(tid) * 4;
            a.sg_out[r0 + int(tid)] =
                (red[0][base] + red[0][base + 1]) + (red[0][base + 2] + red[0][base + 3]);
        }
        return;
    }

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.n_expert) return;

    const int rows0 = min(TM, a.rows);
    const int rows1 = TM32 ? min(TM, a.rows - TM) : 0;
    if (rows0 <= 0 || (TM32 && rows1 <= 0)) return;

    const int eff_sk = USE_SK ? a.sk : 1;
    const int total_splits = eff_sk * K_SG;
    const int split_id = (USE_SK ? int(tg.y) * K_SG : 0) + int(sg);
    const int n_k32 = a.n_embd >> 5;
    const int k_start = ((split_id * n_k32) / total_splits) << 5;
    const int k_end = (((split_id + 1) * n_k32) / total_splits) << 5;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        a.x_h, dextents<int32_t, 2>(a.n_embd, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        a.x_h + (TM32 ? ulong(TM) * ulong(a.n_embd) : 0ul),
        dextents<int32_t, 2>(a.n_embd, TM32 ? rows1 : 1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (TM32) acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < a.n_expert);
        const bool v1 = (ncol1 < a.n_expert);

        if constexpr (IS_BF16) {
            device const ushort* w_base = static_cast<device const ushort*>(a.w_gate);
            device const ushort* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const ushort* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_bf16(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_bf16(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA0 = tX0.slice(k0, 0);
                op.run(mA0, rw, acc0);
                if constexpr (TM32) {
                    auto mA1 = tX1.slice(k0, 0);
                    op.run(mA1, rw, acc1);
                }
            }
        } else {
            device const float* w_base = static_cast<device const float*>(a.w_gate);
            device const float* wrow0 = v0 ? (w_base + ulong(ncol0) * ulong(a.n_embd)) : w_base;
            device const float* wrow1 = v1 ? (w_base + ulong(ncol1) * ulong(a.n_embd)) : w_base;
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                const half4 w0a = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0) : half4(0.0h);
                const half4 w0b = v0 ? router_a10_load_h4_f32(wrow0, k0 + l0 + 16) : half4(0.0h);
                const half4 w1a = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1) : half4(0.0h);
                const half4 w1b = v1 ? router_a10_load_h4_f32(wrow1, k0 + l1 + 16) : half4(0.0h);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA0 = tX0.slice(k0, 0);
                op.run(mA0, rw, acc0);
                if constexpr (TM32) {
                    auto mA1 = tX1.slice(k0, 0);
                    op.run(mA1, rw, acc1);
                }
            }
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < a.n_expert) {
                    w0 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0]);
                    w1 = router_a10_load_h4<IS_BF16>(a.w_gate, a.n_embd, n_col, k0 + ix[0] + 16);
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tX0.slice(k0, 0);
            op.run(mA0, rw, acc0);
            if constexpr (TM32) {
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot_el0 = rows0 * TN;
    if constexpr (!USE_SK) {
        // Zero-atomic sk=1 epilogue (K_SG=8 or K_SG=4): reduce directly in TGSM and write rl_out.
        for (int it = int(tid); it < tot_el0; it += THREADS) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.n_expert) {
                float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                if constexpr (K_SG == 8) {
                    sum += (red[4][it] + red[5][it]) + (red[6][it] + red[7][it]);
                }
                a.rl_out[ulong(r) * ulong(a.n_expert) + ulong(n0 + f)] = sum;
            }
        }
        if constexpr (TM32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot_el1 = rows1 * TN;
            for (int it = int(tid); it < tot_el1; it += THREADS) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.n_expert) {
                    float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                    if constexpr (K_SG == 8) {
                        sum += (red[4][it] + red[5][it]) + (red[6][it] + red[7][it]);
                    }
                    a.rl_out[ulong(TM + r) * ulong(a.n_expert) + ulong(n0 + f)] = sum;
                }
            }
        }
        return;
    } else {
        // Split-K A/B epilogue (K_SG=4, 128 threads/TG, 128B-padded tile_arrive).
        const uint sk_tile_idx = tg.x;
        const ulong tile_base0 = ulong(sk_tile_idx) * ulong(a.sk) * 256ul;
        const ulong tile_base1 = ulong(uint(n_tiles) + sk_tile_idx) * ulong(a.sk) * 256ul;
        const ulong my_part0 = tile_base0 + ulong(tg.y) * 256ul;
        const ulong my_part1 = tile_base1 + ulong(tg.y) * 256ul;

        float my0[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            const int it = int(tid) + q * 128;
            if (it < tot_el0) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                my0[q] = sum;
                a.part_sk[my_part0 + ulong(it)] = sum;
            }
        }

        const int tot_el1 = TM32 ? (rows1 * TN) : 0;
        float my1[2] = {0.0f, 0.0f};
        if constexpr (TM32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                const int it = int(tid) + q * 128;
                if (it < tot_el1) {
                    const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                    my1[q] = sum;
                    a.part_sk[my_part1 + ulong(it)] = sum;
                }
            }
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            const uint prev = atomic_fetch_add_explicit(
                &a.tile_arrive[sk_tile_idx * kTileArriveStrideU32], 1u, memory_order_relaxed);
            last_arrived = (prev == uint(a.sk - 1)) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last_arrived == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            const int it = int(tid) + q * 128;
            if (it < tot_el0) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.n_expert) {
                    float tot = (tg.y == 0u) ? my0[q] : a.part_sk[tile_base0 + ulong(it)];
                    for (int s = 1; s < a.sk; ++s) {
                        tot += (s == int(tg.y)) ? my0[q] : a.part_sk[tile_base0 + ulong(s) * 256ul + ulong(it)];
                    }
                    a.rl_out[ulong(r) * ulong(a.n_expert) + ulong(n0 + f)] = tot;
                }
            }
        }
        if constexpr (TM32) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                const int it = int(tid) + q * 128;
                if (it < tot_el1) {
                    const int r = it >> 4;
                    const int f = it & 15;
                    if (n0 + f < a.n_expert) {
                        float tot = (tg.y == 0u) ? my1[q] : a.part_sk[tile_base1 + ulong(it)];
                        for (int s = 1; s < a.sk; ++s) {
                            tot += (s == int(tg.y)) ? my1[q] : a.part_sk[tile_base1 + ulong(s) * 256ul + ulong(it)];
                        }
                        a.rl_out[ulong(TM + r) * ulong(a.n_expert) + ulong(n0 + f)] = tot;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0u) {
            atomic_store_explicit(&a.tile_arrive[sk_tile_idx * kTileArriveStrideU32], 0u, memory_order_relaxed);
        }
    }
}

template [[host_name("poly_a10_router_shgate_v2_bf16_k8_r16")]]
kernel decltype(poly_a10_router_shgate_v2<true, 8, false, false>) poly_a10_router_shgate_v2<true, 8, false, false>;
template [[host_name("poly_a10_router_shgate_v2_f32_k8_r16")]]
kernel decltype(poly_a10_router_shgate_v2<false, 8, false, false>) poly_a10_router_shgate_v2<false, 8, false, false>;
template [[host_name("poly_a10_router_shgate_v2_bf16_k8_r32")]]
kernel decltype(poly_a10_router_shgate_v2<true, 8, true, false>) poly_a10_router_shgate_v2<true, 8, true, false>;
template [[host_name("poly_a10_router_shgate_v2_f32_k8_r32")]]
kernel decltype(poly_a10_router_shgate_v2<false, 8, true, false>) poly_a10_router_shgate_v2<false, 8, true, false>;
template [[host_name("poly_a10_router_shgate_v2_bf16_k4_r16")]]
kernel decltype(poly_a10_router_shgate_v2<true, 4, false, false>) poly_a10_router_shgate_v2<true, 4, false, false>;
template [[host_name("poly_a10_router_shgate_v2_f32_k4_r16")]]
kernel decltype(poly_a10_router_shgate_v2<false, 4, false, false>) poly_a10_router_shgate_v2<false, 4, false, false>;
template [[host_name("poly_a10_router_shgate_v2_bf16_k4_r32")]]
kernel decltype(poly_a10_router_shgate_v2<true, 4, true, false>) poly_a10_router_shgate_v2<true, 4, true, false>;
template [[host_name("poly_a10_router_shgate_v2_f32_k4_r32")]]
kernel decltype(poly_a10_router_shgate_v2<false, 4, true, false>) poly_a10_router_shgate_v2<false, 4, true, false>;
template [[host_name("poly_a10_router_shgate_v2_bf16_k4_r16_sk")]]
kernel decltype(poly_a10_router_shgate_v2<true, 4, false, true>) poly_a10_router_shgate_v2<true, 4, false, true>;
template [[host_name("poly_a10_router_shgate_v2_f32_k4_r16_sk")]]
kernel decltype(poly_a10_router_shgate_v2<false, 4, false, true>) poly_a10_router_shgate_v2<false, 4, false, true>;
template [[host_name("poly_a10_router_shgate_v2_bf16_k4_r32_sk")]]
kernel decltype(poly_a10_router_shgate_v2<true, 4, true, true>) poly_a10_router_shgate_v2<true, 4, true, true>;
template [[host_name("poly_a10_router_shgate_v2_f32_k4_r32_sk")]]
kernel decltype(poly_a10_router_shgate_v2<false, 4, true, true>) poly_a10_router_shgate_v2<false, 4, true, true>;

// Bitwise finiteness check immune to Metal fast_math.
static inline bool router_a10_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

// ---- Kernel 2: 1-TG 256-Thread Fused Top-K Softmax Routing + Descending-m MmvqIdsGroup Builder ----
// Eliminates separate route + barrier + group_sort DRAM round-trip.
// Supports experts <= 256, used in [1, 32], rows in [1, 32], rows * used <= 256.
kernel void poly_a10_route_group_desc(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_ids[256];
    threadgroup int s_gid[256];
    threadgroup int s_cnt[256];
    threadgroup int s_pos[256];
    threadgroup int s_rep_id[256];
    threadgroup int s_rep_cnt[256];
    threadgroup int s_rep_first[256];
    threadgroup int s_sg[8];

    // Phase A: 8 warps route rows [0..rows-1] in parallel, writing d_ids, d_wts, and TGSM s_ids.
    for (int row = int(sg); row < a.rows; row += 8) {
        float p[8], pick[8];
        float mx = -INFINITY;
        device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
            mx = max(mx, p[k]);
        }
        bool bad = false;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
        }

        if (!simd_any(bad)) {
            mx = simd_max(mx);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                const float d = (e < a.experts) ? (p[k] - mx) : -INFINITY;
                p[k] = d;
                pick[k] = (e < a.experts) ? max(d, -104.0f) : -INFINITY;
            }
            float mine = -INFINITY;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = -INFINITY;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = -INFINITY;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts;
            const float w = ok ? exp(mine) : 0.0f;
            const float sum_w = simd_sum(w);
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = w / max(sum_w, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                s_ids[slot] = out_id;
            }
        } else {
            // Non-finite fallback matching poly_route_32_8 (gate == 0, norm != 0, no bias/escale).
            mx = simd_max(mx);
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] *= inv;
                pick[k] = e < a.experts ? p[k] : -INFINITY;
                if (e < a.experts && !(pick[k] > -INFINITY)) {
                    pick[k] = -FLT_MAX;
                    p[k] = 0.0f;
                }
            }
            float wsum = 0.0f, mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = 0.0f;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = 0.0f;
                } else if (!isfinite(bp)) {
                    bp = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                wsum += bp;
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = mine / max(wsum, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                s_ids[slot] = out_id;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: descending-m MmvqIdsGroup builder directly on TGSM s_ids[0..count-1].
    const int count = a.rows * a.used;
    const int my_id = (int(tid) < count) ? s_ids[tid] : -1;
    const bool valid = int(tid) < count && my_id >= 0;
    int first_idx = int(tid), rank = 0, gsize = 0;
    if (valid) {
        for (int j = 0; j < count; ++j) {
            if (s_ids[j] == my_id) {
                if (j < int(tid)) {
                    if (first_idx == int(tid)) first_idx = j;
                    ++rank;
                } else {
                    ++gsize;
                }
            }
        }
    }
    const int is_rep = (valid && first_idx == int(tid)) ? 1 : 0;
    const int rep_pre = simd_prefix_exclusive_sum(is_rep);
    const int rep_tot = simd_sum(is_rep);
    if (lane == 0u) s_sg[sg] = rep_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ng = 0, sg_rep_base = 0;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_rep_base += s_sg[s];
        ng += s_sg[s];
    }
    if (is_rep) {
        const int u = sg_rep_base + rep_pre;
        s_rep_id[u] = my_id;
        s_rep_cnt[u] = gsize;
        s_rep_first[u] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device MmvqIdsGroup* g = a.grp;
    if (int(tid) < ng) {
        const int my_c = s_rep_cnt[tid];
        const int my_e = s_rep_id[tid];
        int sorted_g = 0;
        for (int v = 0; v < ng; ++v) {
            const int vc = s_rep_cnt[v];
            if (vc > my_c || (vc == my_c && s_rep_id[v] < my_e)) ++sorted_g;
        }
        s_gid[s_rep_first[tid]] = sorted_g;
        s_cnt[sorted_g] = my_c;
        g->expert_id[sorted_g] = my_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c0 = (int(tid) < ng) ? s_cnt[tid] : 0;
    const int p0 = simd_prefix_exclusive_sum(c0);
    const int tot0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = tot0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_pos_base = 0;
    for (uint s = 0u; s < sg; ++s) sg_pos_base += s_sg[s];
    if (int(tid) < ng) {
        const int base_off = sg_pos_base + p0;
        s_pos[tid] = base_off;
        g->start[tid] = base_off;
    }
    if (tid == 0u) {
        g->n_groups = ng;
        int tot = 0;
        for (uint s = 0u; s < 8u; ++s) tot += s_sg[s];
        g->start[ng] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        const int my_g = s_gid[first_idx];
        g->member[s_pos[my_g] + rank] = int(tid);
    }
}

// ---- Kernel 3: O(1)-Per-Thread 3-Barrier Bitmap Counting-Sort Fused Route + Descending-m Group ----
// Grid: {1, 1, 1}, Threads: 256 (8 warps).
// Supports experts in [1, 256], used in [1, 32], rows in [1, 32], rows * used <= 256.
// Zero O(N^2) loops on normal path; exact overflow fallback if any expert multiplicity exceeds 32.
kernel void poly_a10_route_group_desc_v2(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint s_e_slots[256][8];  // 8192 B: bit (slot & 31) in word (slot >> 5) for expert e
    threadgroup atomic_uint s_bit[33][8];       // 1056 B: bit (e & 31) in word (e >> 5) for multiplicity c in [1..32]
    threadgroup int s_grp_off[33];              //  132 B
    threadgroup int s_mem_off[33];              //  132 B
    threadgroup atomic_uint s_overflow;         //    4 B

    // Init TGSM bitmaps (100% coalesced across all 256 threads).
#pragma clang loop unroll(full)
    for (int w = 0; w < 8; ++w) {
        atomic_store_explicit(&s_e_slots[tid][w], 0u, memory_order_relaxed);
    }
    atomic_store_explicit(&s_bit[tid >> 3][tid & 7u], 0u, memory_order_relaxed);
    if (tid < 8u) {
        atomic_store_explicit(&s_bit[32][tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_overflow, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 0

    // Phase A: 8 warps route rows [0..rows-1] in parallel, writing d_ids, d_wts, and setting s_e_slots bits.
    for (int row = int(sg); row < a.rows; row += 8) {
        float p[8], pick[8];
        float mx = -INFINITY;
        device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
            mx = max(mx, p[k]);
        }
        bool bad = false;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
        }

        if (!simd_any(bad)) {
            mx = simd_max(mx);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                const float d = (e < a.experts) ? (p[k] - mx) : -INFINITY;
                p[k] = d;
                pick[k] = (e < a.experts) ? max(d, -104.0f) : -INFINITY;
            }
            float mine = -INFINITY;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = -INFINITY;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = -INFINITY;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts;
            const float w = ok ? exp(mine) : 0.0f;
            const float sum_w = simd_sum(w);
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = w / max(sum_w, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        } else {
            // Non-finite fallback matching poly_route_32_8 (gate == 0, norm != 0, no bias/escale).
            mx = simd_max(mx);
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] *= inv;
                pick[k] = e < a.experts ? p[k] : -INFINITY;
                if (e < a.experts && !(pick[k] > -INFINITY)) {
                    pick[k] = -FLT_MAX;
                    p[k] = 0.0f;
                }
            }
            float wsum = 0.0f, mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = 0.0f;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = 0.0f;
                } else if (!isfinite(bp)) {
                    bp = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                wsum += bp;
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = mine / max(wsum, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 1

    // Phase B1: 1 thread per expert e = tid computes exact multiplicity c via 8 popcounts.
    uint m[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    int c = 0;
    if (int(tid) < a.experts) {
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            m[w] = atomic_load_explicit(&s_e_slots[tid][w], memory_order_relaxed);
            c += int(popcount(m[w]));
        }
        if (c > 32) {
            atomic_store_explicit(&s_overflow, 1u, memory_order_relaxed);
        } else if (c > 0) {
            atomic_fetch_or_explicit(&s_bit[c][sg], 1u << lane, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 2

    // Safety fallback for pathological c > 32: exact descending-c, ascending-e rank directly from m[0..7].
    if (atomic_load_explicit(&s_overflow, memory_order_relaxed) != 0u) {
        atomic_store_explicit(&s_e_slots[tid][0], uint(c), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device MmvqIdsGroup* g = a.grp;
        if (tid == 0u) {
            int ng = 0;
            int tot = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > 0) {
                    ++ng;
                    tot += c2;
                }
            }
            g->n_groups = ng;
            g->start[ng] = tot;
        }
        if (c > 0) {
            int rank = 0;
            int mem_off = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > c || (c2 == c && e2 < int(tid))) {
                    ++rank;
                    mem_off += c2;
                }
            }
            g->expert_id[rank] = int(tid);
            g->start[rank] = mem_off;
            int out_p = mem_off;
#pragma clang loop unroll(full)
            for (int w = 0; w < 8; ++w) {
                uint bits = m[w];
                while (bits != 0u) {
                    const uint b = ctz(bits);
                    g->member[out_p++] = (w << 5) + int(b);
                    bits &= (bits - 1u);
                }
            }
        }
        return;
    }

    // Phase B2 (Warp 0 only): prefix sums over descending multiplicity mc = 32..1 (lane 0..31).
    if (sg == 0u) {
        const int mc = 32 - int(lane);
        int cnt_g = 0;
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            cnt_g += int(popcount(atomic_load_explicit(&s_bit[mc][w], memory_order_relaxed)));
        }
        const int cnt_m = cnt_g * mc;
        const int g_off = simd_prefix_exclusive_sum(cnt_g);
        const int m_off = simd_prefix_exclusive_sum(cnt_m);
        s_grp_off[mc] = g_off;
        s_mem_off[mc] = m_off;
        if (lane == 31u) {
            a.grp->n_groups = g_off + cnt_g;
            a.grp->start[g_off + cnt_g] = m_off + cnt_m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 3

    // Phase B3: 1 thread per active expert e = tid computes exact rank within multiplicity c and emits ascending slots.
    if (c > 0) {
        const uint my_word = atomic_load_explicit(&s_bit[c][sg], memory_order_relaxed);
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        int rank_c = int(popcount(my_word & low_mask));
        for (uint s0 = 0u; s0 < sg; ++s0) {
            rank_c += int(popcount(atomic_load_explicit(&s_bit[c][s0], memory_order_relaxed)));
        }
        const int sorted_g = s_grp_off[c] + rank_c;
        const int base_off = s_mem_off[c] + rank_c * c;
        device MmvqIdsGroup* g = a.grp;
        g->expert_id[sorted_g] = int(tid);
        g->start[sorted_g] = base_off;
        int out_p = base_off;
#pragma clang loop unroll(full)
        for (int w = 0; w < 8; ++w) {
            uint bits = m[w];
            while (bits != 0u) {
                const uint b = ctz(bits);
                g->member[out_p++] = (w << 5) + int(b);
                bits &= (bits - 1u);
            }
        }
    }
}

// ---- Kernel 4: 1-Warp-Per-Row Bitmap Counting-Sort Fused Route + Descending-m Group (v3, opt-in) ----
// Grid: {1, 1, 1}, Threads: MAX_C * 32 (512 for r16 / 1024 for r32).
// Bit-exact with poly_a10_route_group_desc_v2; eliminates row loop and 5-step shuffle_xor.
template <int NW, int MAX_C>
kernel void poly_a10_route_group_desc_v3(constant RouterA10RouteGroupArgs& a [[buffer(0)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = MAX_C * 32;
    threadgroup atomic_uint s_e_slots[256][NW];   // 4096 B (r16) / 8192 B (r32)
    threadgroup atomic_uint s_bit[MAX_C + 1][8];  //  544 B (r16) / 1056 B (r32)
    threadgroup int s_grp_off[MAX_C + 1];         //   68 B (r16) /  132 B (r32)
    threadgroup int s_mem_off[MAX_C + 1];         //   68 B (r16) /  132 B (r32)
    threadgroup atomic_uint s_overflow;           //    4 B

    // Init TGSM bitmaps: 2 coalesced stores per thread for both (NW=4, NTH=512) and (NW=8, NTH=1024).
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const uint idx = tid + uint(i * NTH);
        atomic_store_explicit(&s_e_slots[idx / uint(NW)][idx % uint(NW)], 0u, memory_order_relaxed);
    }
    if (tid < uint((MAX_C + 1) * 8)) {
        atomic_store_explicit(&s_bit[tid >> 3][tid & 7u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_overflow, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 0

    // Phase A: 1 warp per row (no row loop).
    if (int(sg) < a.rows) {
        const int row = int(sg);
        float p[8], pick[8];
        float mx = -INFINITY;
        device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
            mx = max(mx, p[k]);
        }
        bool bad = false;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            if (e < a.experts && !router_a10_is_finite_bits(p[k])) bad = true;
        }

        if (!simd_any(bad)) {
            mx = simd_max(mx);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                const float d = (e < a.experts) ? (p[k] - mx) : -INFINITY;
                p[k] = d;
                pick[k] = (e < a.experts) ? max(d, -104.0f) : -INFINITY;
            }
            float best_v = -INFINITY, best_p = -INFINITY;
            int best_e = a.experts;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                if (pick[k] > best_v) {
                    best_v = pick[k];
                    best_e = int(lane) + 32 * k;
                    best_p = p[k];
                }
            }
            float mine = -INFINITY;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                const float gmax = simd_max(best_v);
                const int gid = simd_min(best_v == gmax ? best_e : a.experts);
                int at = gid;
                float bp = -INFINITY;
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = -INFINITY;
                } else {
                    bp = simd_broadcast(best_p, ushort(at & 31));
                }
                if (best_e == at) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 8; ++k) {
                        if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                    }
                    best_v = -INFINITY;
                    best_p = -INFINITY;
                    best_e = a.experts;
#pragma clang loop unroll(full)
                    for (int k = 0; k < 8; ++k) {
                        if (pick[k] > best_v) {
                            best_v = pick[k];
                            best_e = int(lane) + 32 * k;
                            best_p = p[k];
                        }
                    }
                }
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts;
            const float w = ok ? exp(mine) : 0.0f;
            const float sum_w = simd_sum(w);
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = w / max(sum_w, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        } else {
            // Non-finite fallback matching poly_a10_route_group_desc_v2 verbatim.
            mx = simd_max(mx);
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / simd_sum(sum);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const int e = int(lane) + 32 * k;
                p[k] *= inv;
                pick[k] = e < a.experts ? p[k] : -INFINITY;
                if (e < a.experts && !(pick[k] > -INFINITY)) {
                    pick[k] = -FLT_MAX;
                    p[k] = 0.0f;
                }
            }
            float wsum = 0.0f, mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < a.used; ++j) {
                float best = -INFINITY, bp = 0.0f;
                int at = a.experts;
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (pick[k] > best) {
                        best = pick[k];
                        at = int(lane) + 32 * k;
                        bp = p[k];
                    }
                }
                for (int o = 16; o; o >>= 1) {
                    const float b = simd_shuffle_xor(best, o);
                    const int id = simd_shuffle_xor(at, o);
                    const float wv = simd_shuffle_xor(bp, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
                }
                if (at >= a.experts) {
                    at = j < a.experts ? j : 0;
                    bp = 0.0f;
                } else if (!isfinite(bp)) {
                    bp = 0.0f;
                }
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
                }
                wsum += bp;
                if (int(lane) == j) { mine = bp; my_id = at; }
            }
            if (int(lane) < a.used) {
                int out_id = my_id;
                float out_w = 0.0f;
                if (my_id < 0 || my_id >= a.experts) {
                    out_id = 0;
                    out_w = 0.0f;
                } else {
                    out_w = mine / max(wsum, 6.103515625e-5f);
                    if (a.w_scale != 0.0f) out_w *= a.w_scale;
                }
                const int slot = row * a.used + int(lane);
                a.ids[slot] = out_id;
                a.weights[slot] = out_w;
                atomic_fetch_or_explicit(&s_e_slots[out_id][slot >> 5],
                                         1u << (uint(slot) & 31u),
                                         memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 1

    // Phase B1: 1 thread per expert e = tid computes exact multiplicity c via NW popcounts.
    uint m[NW];
#pragma clang loop unroll(full)
    for (int w = 0; w < NW; ++w) m[w] = 0u;
    int c = 0;
    if (int(tid) < a.experts) {
#pragma clang loop unroll(full)
        for (int w = 0; w < NW; ++w) {
            m[w] = atomic_load_explicit(&s_e_slots[tid][w], memory_order_relaxed);
            c += int(popcount(m[w]));
        }
        if (c > MAX_C) {
            atomic_store_explicit(&s_overflow, 1u, memory_order_relaxed);
        } else if (c > 0) {
            atomic_fetch_or_explicit(&s_bit[c][sg], 1u << lane, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 2

    // Safety fallback for pathological c > MAX_C: exact descending-c, ascending-e rank directly from m[0..NW-1].
    if (atomic_load_explicit(&s_overflow, memory_order_relaxed) != 0u) {
        if (int(tid) < a.experts) {
            atomic_store_explicit(&s_e_slots[tid][0], uint(c), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device MmvqIdsGroup* g = a.grp;
        if (tid == 0u) {
            int ng = 0;
            int tot = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > 0) {
                    ++ng;
                    tot += c2;
                }
            }
            g->n_groups = ng;
            g->start[ng] = tot;
        }
        if (c > 0) {
            int rank = 0;
            int mem_off = 0;
            for (int e2 = 0; e2 < a.experts; ++e2) {
                const int c2 = int(atomic_load_explicit(&s_e_slots[e2][0], memory_order_relaxed));
                if (c2 > c || (c2 == c && e2 < int(tid))) {
                    ++rank;
                    mem_off += c2;
                }
            }
            g->expert_id[rank] = int(tid);
            g->start[rank] = mem_off;
            int out_p = mem_off;
#pragma clang loop unroll(full)
            for (int w = 0; w < NW; ++w) {
                uint bits = m[w];
                while (bits != 0u) {
                    const uint b = ctz(bits);
                    g->member[out_p++] = (w << 5) + int(b);
                    bits &= (bits - 1u);
                }
            }
        }
        return;
    }

    // Phase B2 (Warp 0 only): prefix sums over descending multiplicity mc = MAX_C..1.
    if (sg == 0u) {
        const int mc = MAX_C - int(lane);
        int cnt_g = 0;
        if (mc >= 1) {
#pragma clang loop unroll(full)
            for (int w = 0; w < 8; ++w) {
                cnt_g += int(popcount(atomic_load_explicit(&s_bit[mc][w], memory_order_relaxed)));
            }
        }
        const int cnt_m = cnt_g * max(mc, 0);
        const int g_off = simd_prefix_exclusive_sum(cnt_g);
        const int m_off = simd_prefix_exclusive_sum(cnt_m);
        if (mc >= 1) {
            s_grp_off[mc] = g_off;
            s_mem_off[mc] = m_off;
            if (int(lane) == MAX_C - 1) {
                a.grp->n_groups = g_off + cnt_g;
                a.grp->start[g_off + cnt_g] = m_off + cnt_m;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier 3

    // Phase B3: 1 thread per active expert e = tid computes exact rank within multiplicity c and emits ascending slots.
    if (c > 0) {
        const uint my_word = atomic_load_explicit(&s_bit[c][sg], memory_order_relaxed);
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        int rank_c = int(popcount(my_word & low_mask));
        for (uint s0 = 0u; s0 < sg; ++s0) {
            rank_c += int(popcount(atomic_load_explicit(&s_bit[c][s0], memory_order_relaxed)));
        }
        const int sorted_g = s_grp_off[c] + rank_c;
        const int base_off = s_mem_off[c] + rank_c * c;
        device MmvqIdsGroup* g = a.grp;
        g->expert_id[sorted_g] = int(tid);
        g->start[sorted_g] = base_off;
        int out_p = base_off;
#pragma clang loop unroll(full)
        for (int w = 0; w < NW; ++w) {
            uint bits = m[w];
            while (bits != 0u) {
                const uint b = ctz(bits);
                g->member[out_p++] = (w << 5) + int(b);
                bits &= (bits - 1u);
            }
        }
    }
}

template [[host_name("poly_a10_route_group_desc_v3_r16")]]
kernel decltype(poly_a10_route_group_desc_v3<4, 16>) poly_a10_route_group_desc_v3<4, 16>;
template [[host_name("poly_a10_route_group_desc_v3_r32")]]
kernel decltype(poly_a10_route_group_desc_v3<8, 32>) poly_a10_route_group_desc_v3<8, 32>;
