// Metal 4 matmul2d fused Gated-Residual up-projection + sigmoid + stream mean for Apple10 (M5).
// Eliminates the [rows, 4 * n_embd] FP32 gr_gate_ DRAM round-trip during prefill (rows >= 32):
// 1) q4_gr_pack_lo: packs float gr_lo[rows, 256] -> zero-padded half gr_lo_h[rows_pad64, 256].
// 2) q4_gr_up_mean_mpp_{f16,bf16}: fuses w_up[4 * n_embd, 256] @ gr_lo_h^T + sigmoid +
//    per-stream (r * gr_inv) * w_norm weighted mean (64x64, SG=8, 0 B TG memory, 0 barriers).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q4Args {
    device void* p[15];
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pad;
};

constant float kGrHalfMax = 65504.0f;

// ---- 1. Pack float gr_lo[rows, 256] -> zero-padded half gr_lo_h[rows_pad64, 256] ----
// Grid: {rows_pad64 / 4, 1, 1}, Threads: 256 (each thread packs one float4 -> half4).
kernel void q4_gr_pack_lo(constant Q4Args& a [[buffer(0)]],
                          uint tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const int rows = a.n[1];
    const int rows_pad64 = a.n[2];
    const int r_loc = int(tid >> 6u);
    const int c4 = int(tid & 63u);
    const int t = int(tg) * 4 + r_loc;
    if (t >= rows_pad64) return;

    half4 hv = half4(0.0h);
    if (t < rows) {
        device const float* src = static_cast<device const float*>(a.p[0]) + ulong(t) * 256ul;
        const float4 v = *reinterpret_cast<device const float4*>(src + c4 * 4);
        hv = half4(clamp(v, float4(-kGrHalfMax), float4(kGrHalfMax)));
    }
    device half* dst = static_cast<device half*>(a.p[1]) + ulong(t) * 256ul;
    *reinterpret_cast<device half4*>(dst + c4 * 4) = hv;
}

// ---- 2. Zero-TG-Memory, Zero-Barrier Fused GR Up-Projection + Sigmoid + 4-Stream Mean ----
// Geometry: hc == 4, hc_lr == 256, n_embd % 64 == 0, rows_pad64 == ((rows + 63) & ~63).
// Grid: {n_embd / 64, (rows + 63) / 64, 1}, Threads: 256 (8 simdgroups, 32 float regs/thread for cGate+cAcc).
template <typename WType>
kernel void q4_gr_up_mean_mpp_kernel(constant Q4Args& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
    const int n_embd = a.n[0];
    const int rows = a.n[1];
    const int d0 = int(tg.x) * 64;
    const int t0 = int(tg.y) * 64;
    if (d0 >= n_embd || t0 >= rows) return;

    device half* gr_lo_h = static_cast<device half*>(a.p[0]);
    device WType* w_up_w = static_cast<device WType*>(a.p[1]);
    device const float* r = static_cast<device const float*>(a.p[2]);
    device const float* gr_inv = static_cast<device const float*>(a.p[3]);
    device const float* w_norm = static_cast<device const float*>(a.p[4]);
    device float* out_mixed = static_cast<device float*>(a.p[5]);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tLo(
        gr_lo_h + ulong(t0) * 256ul, dextents<int32_t, 2>(256, 64));
    tensor<device WType, dextents<int32_t, 2>, tensor_inline> tW0(
        w_up_w + ulong(d0) * 256ul, dextents<int32_t, 2>(256, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tLo), decltype(tW0), float>();
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tLo), decltype(tW0), float>();

#pragma clang loop unroll(full)
    for (int s = 0; s < 4; ++s) {
        tensor<device WType, dextents<int32_t, 2>, tensor_inline> tW_s(
            w_up_w + (ulong(s) * ulong(n_embd) + ulong(d0)) * 256ul, dextents<int32_t, 2>(256, 64));
        op.run(tLo, tW_s, cGate);
        device const float* wn_s = w_norm + ulong(s) * ulong(n_embd);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                const auto ids = cGate.get_multidimensional_index(i);
                const int d = d0 + int(ids[0]);
                const int t = t0 + int(ids[1]);
                if (t < rows && d < n_embd) {
                    const float rv = r[(ulong(t) * 4ul + ulong(s)) * ulong(n_embd) + ulong(d)];
                    const float inv = gr_inv[ulong(t) * 4ul + ulong(s)];
                    const float x = (rv * inv) * wn_s[d];
                    const float g = 1.0f / (1.0f + exp(-cGate[i]));
                    cAcc[i] = (s == 0) ? (x * g) : fma(x, g, cAcc[i]);
                } else if (s == 0) {
                    cAcc[i] = 0.0f;
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            const auto ids = cAcc.get_multidimensional_index(i);
            const int d = d0 + int(ids[0]);
            const int t = t0 + int(ids[1]);
            if (t < rows && d < n_embd) {
                out_mixed[ulong(t) * ulong(n_embd) + ulong(d)] = cAcc[i] * 0.25f;
            }
        }
    }
}

template [[host_name("q4_gr_up_mean_mpp_f16")]]
kernel decltype(q4_gr_up_mean_mpp_kernel<half>) q4_gr_up_mean_mpp_kernel<half>;
template [[host_name("q4_gr_up_mean_mpp_bf16")]]
kernel decltype(q4_gr_up_mean_mpp_kernel<bfloat>) q4_gr_up_mean_mpp_kernel<bfloat>;
