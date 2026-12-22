// engine/metal/src/poly/epilogue_fused.metal - Fused Qwen4 Metal epilogue kernels:
//   1) q4_router_plus_shgate_kernel: fused router logits [n_expert] + shared-expert scalar gate [1] in 1 dispatch.
//   2) q4_moe_combine_gr_write_kernel: fused shared-gate scale + routed MoE sum + GR residual write (+ optional DF2 tap).
// Note: GR fused read (q4_gr_fused_down/up) stays strictly single-source in qwen4.metal (no duplicate GR copy).

#include <metal_stdlib>
using namespace metal;

struct Q4EpilogueArgs {
    const device void* p[10];
    long tap_stride;
    int n[6];
};
static_assert(sizeof(Q4EpilogueArgs) == 112, "Q4EpilogueArgs size mismatch");

static inline float q4_ep_sig(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float q4_ep_block_sum_128(float v, threadgroup float* part, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) part[tid >> 5u] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (part[0] + part[1]) + (part[2] + part[3]);
}

// Fused Router GEMV (n_expert rows, F32 or BF16) + Shared-Expert Gate dot (1 row, F32).
// Grid: {n_expert + 1, 1, 1} for rows=2..8 (reads w_gate ONCE across all rows, 128 threads = 4 warps/TG for full M5 occupancy!),
// or {n_expert + 1, rows, 1} for rows==1 or rows>8. Threads: 128.
// a.p[0] = w_gate (F32 if kind==0 else BF16), a.p[1] = w_sh_gate (F32), a.p[2] = xn (F32),
// a.p[3] = rl_out (F32 [rows, n_expert]), a.p[4] = sg_out (F32 [rows]).
// a.n[0] = n_embd, a.n[1] = n_expert, a.n[2] = rows, a.n[3] = gate_is_bf16.
kernel void q4_router_plus_shgate_kernel(constant Q4EpilogueArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[4];
    const int n_embd = a.n[0];
    const int n_expert = a.n[1];
    const int rows = a.n[2];
    const int o = int(tg.x);
    const bool is_sh = (o == n_expert);
    const bool bf16 = (!is_sh) && (a.n[3] != 0);

    if (rows >= 2 && rows <= 8) {
        threadgroup float part_r[8][4];
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if ((n_embd & 3) == 0) {
            const int n4 = n_embd >> 2;
            device const packed_float4* x_base = reinterpret_cast<device const packed_float4*>(a.p[2]);
            if (bf16) {
                device const packed_ushort4* w4 =
                    reinterpret_cast<device const packed_ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = as_type<float4>(uint4(ushort4(w4[i])) << 16u);
                    for (int r = 0; r < rows; ++r) {
                        acc[r] += dot(wf, float4(x_base[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            } else {
                device const float* w_base = is_sh
                    ? static_cast<device const float*>(a.p[1])
                    : (static_cast<device const float*>(a.p[0]) + ulong(o) * ulong(n_embd));
                device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(w_base);
                for (int i = int(tid); i < n4; i += 128) {
                    const float4 wf = float4(w4[i]);
                    for (int r = 0; r < rows; ++r) {
                        acc[r] += dot(wf, float4(x_base[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            }
        } else {
            device const float* x_base = static_cast<device const float*>(a.p[2]);
            if (bf16) {
                device const ushort* wb = static_cast<device const ushort*>(a.p[0]) + ulong(o) * ulong(n_embd);
                for (int i = int(tid); i < n_embd; i += 128) {
                    const float wf = as_type<float>(uint(wb[i]) << 16u);
                    for (int r = 0; r < rows; ++r) acc[r] = fma(wf, x_base[ulong(r) * ulong(n_embd) + ulong(i)], acc[r]);
                }
            } else {
                device const float* w_base = is_sh
                    ? static_cast<device const float*>(a.p[1])
                    : (static_cast<device const float*>(a.p[0]) + ulong(o) * ulong(n_embd));
                for (int i = int(tid); i < n_embd; i += 128) {
                    const float wf = w_base[i];
                    for (int r = 0; r < rows; ++r) acc[r] = fma(wf, x_base[ulong(r) * ulong(n_embd) + ulong(i)], acc[r]);
                }
            }
        }
        const uint sg = tid >> 5u, lane = tid & 31u;
        for (int r = 0; r < rows; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) part_r[r][sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < rows) {
            const float tot = (part_r[tid][0] + part_r[tid][1]) + (part_r[tid][2] + part_r[tid][3]);
            if (is_sh) static_cast<device float*>(const_cast<device void*>(a.p[4]))[tid] = tot;
            else       static_cast<device float*>(const_cast<device void*>(a.p[3]))[ulong(tid) * ulong(n_expert) + ulong(o)] = tot;
        }
        return;
    }

    const int row = int(tg.y);
    device const float* xn = static_cast<device const float*>(a.p[2]) + ulong(row) * ulong(n_embd);
    float acc = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        device const packed_float4* x4 = reinterpret_cast<device const packed_float4*>(xn);
        if (bf16) {
            device const packed_ushort4* w4 =
                reinterpret_cast<device const packed_ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
            for (int i = int(tid); i < n4; i += 128) {
                acc += dot(as_type<float4>(uint4(ushort4(w4[i])) << 16u), float4(x4[i]));
            }
        } else {
            device const float* w_base = is_sh
                ? static_cast<device const float*>(a.p[1])
                : (static_cast<device const float*>(a.p[0]) + ulong(o) * ulong(n_embd));
            device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(w_base);
            for (int i = int(tid); i < n4; i += 128) acc += dot(float4(w4[i]), float4(x4[i]));
        }
    } else {
        if (bf16) {
            device const ushort* wb = static_cast<device const ushort*>(a.p[0]) + ulong(o) * ulong(n_embd);
            for (int i = int(tid); i < n_embd; i += 128) acc = fma(as_type<float>(uint(wb[i]) << 16u), xn[i], acc);
        } else {
            device const float* w_base = is_sh
                ? static_cast<device const float*>(a.p[1])
                : (static_cast<device const float*>(a.p[0]) + ulong(o) * ulong(n_embd));
            for (int i = int(tid); i < n_embd; i += 128) acc = fma(w_base[i], xn[i], acc);
        }
    }
    const float tot = q4_ep_block_sum_128(acc, part, tid);
    if (tid == 0u) {
        if (is_sh) static_cast<device float*>(const_cast<device void*>(a.p[4]))[row] = tot;
        else       static_cast<device float*>(const_cast<device void*>(a.p[3]))[ulong(row) * ulong(n_expert) + ulong(o)] = tot;
    }
}

// Fused MoE Combine (shared-expert sigmoid gate + routed expert weighted sum) + GR residual write (+ optional DF2 tap).
// Grid: {ceil(n_embd / 32), rows, 1}, Threads: 32 (64 TGs for n_embd=2048 -> full 64-core M5 Ultra occupancy, 0 TG barrier).
// a.p[0] = r (RW), a.p[1] = sh_fo (R), a.p[2] = sg (R), a.p[3] = d (R), a.p[4] = w (R),
// a.p[5] = down_scale (R, nullable), a.p[6] = ids (R, nullable), a.p[7] = inject (R), a.p[8] = tap_out (W, nullable).
// a.n[0] = n_embd, a.n[1] = n_used, a.n[2] = hc, a.n[3] = rows.
template <bool HAS_TAP>
kernel void q4_moe_combine_gr_write_kernel(constant Q4EpilogueArgs& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int i = int(tg.x) * 32 + int(tid);
    if (i >= n_embd) return;
    const int n_used = a.n[1];
    const int hc = a.n[2];
    const int t = int(tg.y);
    const ulong first = ulong(t) * ulong(n_used);

    device float* r = static_cast<device float*>(const_cast<device void*>(a.p[0]));
    device const float* sh_fo = static_cast<device const float*>(a.p[1]);
    device const float* sg = static_cast<device const float*>(a.p[2]);
    device const float* d = static_cast<device const float*>(a.p[3]);
    device const float* w = static_cast<device const float*>(a.p[4]);
    device const float* down_scale = static_cast<device const float*>(a.p[5]);
    device const int* ids = static_cast<device const int*>(a.p[6]);
    device const float* inject = static_cast<device const float*>(a.p[7]);

    float fo_i = sh_fo[ulong(t) * ulong(n_embd) + ulong(i)] * q4_ep_sig(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + ulong(k)];
        if (down_scale != nullptr) wk *= down_scale[ids[first + ulong(k)]];
        s = fma(wk, d[(first + ulong(k)) * ulong(n_embd) + ulong(i)], s);
    }
    fo_i += s;

    const float inv_hc = 1.0f / float(hc);
    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_ep_sig(inject[ulong(t) * ulong(hc) + ulong(c)] * inv_hc);
        device float* rp = r + (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd) + ulong(i);
        const float rv = fma(fo_i, gw, *rp);
        *rp = rv;
        if (HAS_TAP) tap_s += rv;
    }
    if (HAS_TAP) {
        device float* tap_out = static_cast<device float*>(const_cast<device void*>(a.p[8]));
        tap_out[ulong(t) * ulong(a.tap_stride) + ulong(i)] = tap_s * inv_hc;
    }
}

template [[host_name("q4_moe_combine_gr_write_0")]] kernel decltype(q4_moe_combine_gr_write_kernel<false>) q4_moe_combine_gr_write_kernel<false>;
template [[host_name("q4_moe_combine_gr_write_1")]] kernel decltype(q4_moe_combine_gr_write_kernel<true>)  q4_moe_combine_gr_write_kernel<true>;
