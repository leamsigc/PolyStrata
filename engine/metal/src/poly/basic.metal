#include <metal_stdlib>
using namespace metal;

// Mirrors BasicArgs in basic.cpp; device pointers are Metal gpuAddress values.
struct BasicArgs {
    device float* p[4];
    ulong count;
    int n, rows, stride, kind;
    float scale, eps;
};

inline float block_sum(float v, threadgroup float* partial, uint tid, uint nt) {
    for (uint k = 16; k; k >>= 1) v += simd_shuffle_xor(v, k);
    if ((tid & 31) == 0) partial[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < nt / 32; ++i) sum += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

kernel void poly_norm(constant BasicArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial[32];
    device const float* x = a.p[0] + ulong(row) * a.n;
    device float* y = a.p[2] + ulong(row) * (a.stride ? a.stride : a.n);
    float mean = 0;
    if (a.kind) {
        float s = 0;
        for (int i = tid; i < a.n; i += nt) s += x[i];
        mean = block_sum(s, partial, tid, nt) / a.n;
    }
    float ss = 0;
    for (int i = tid; i < a.n; i += nt) { float z = x[i] - mean; ss += z * z; }
    float inv = rsqrt(block_sum(ss, partial, tid, nt) / a.n + a.eps);
    for (int i = tid; i < a.n; i += nt)
        y[i] = (x[i] - mean) * inv * (a.p[1] ? a.p[1][i] : 1.0f) + (a.p[3] ? a.p[3][i] : 0.0f);
}

kernel void poly_gemv(constant BasicArgs& a [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    const uint nt = shape.x;
    threadgroup float partial[32];
    const ulong o = group.x, token = group.y;
    device const float* x = a.p[1] + (token * (a.rows / a.stride) + o / a.stride) * a.n;
    float acc = 0;
    if (a.kind) {
        device const ushort* w = reinterpret_cast<device const ushort*>(a.p[0]) + o * a.n;
        for (int i = tid; i < a.n; i += nt) acc += as_type<float>(uint(w[i]) << 16) * x[i];
    } else {
        device const float* w = a.p[0] + o * a.n;
        for (int i = tid; i < a.n; i += nt) acc += w[i] * x[i];
    }
    for (uint k = 16; k; k >>= 1) acc += simd_shuffle_xor(acc, k);
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        for (uint i = 0; i < nt / 32; ++i) sum += partial[i];
        a.p[2][token * a.rows + o] = sum;
    }
}

kernel void poly_gemv_v4_1(constant BasicArgs& a [[buffer(0)]], uint o [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    const int n4 = a.n >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[1]);
    float acc = 0.0f;
    if (a.kind) {
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const ushort4 u = w4[i];
            const float4 wf = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                     as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            acc += dot(wf, x4[i]);
        }
    } else {
        device const float4* w4 = reinterpret_cast<device const float4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) acc += dot(w4[i], x4[i]);
    }
    const float ws = simd_sum(acc);
    if (lane == 0u) partial[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) a.p[2][o] = partial[0] + partial[1] + partial[2] + partial[3];
}

template<int MAXR>
kernel void poly_gemv_v4_r_t(constant BasicArgs& a [[buffer(0)]], uint o [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[MAXR][4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    const int n4 = a.n >> 2;
    const int ntok = int(a.count);
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[1]);
    float acc[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;
    if (a.kind) {
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const ushort4 u = w4[i];
            const float4 wf = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                     as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, x4[ulong(t) * ulong(n4) + uint(i)]);
            }
        }
    } else {
        device const float4* w4 = reinterpret_cast<device const float4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const float4 wf = w4[i];
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, x4[ulong(t) * ulong(n4) + uint(i)]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR == 2 || t < ntok) {
            const float ws = simd_sum(acc[t]);
            if (lane == 0u) partial[t][warp] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(ntok)) {
        a.p[2][ulong(tid) * ulong(a.rows) + o] =
            partial[tid][0] + partial[tid][1] + partial[tid][2] + partial[tid][3];
    }
}
template [[host_name("poly_gemv_v4_r2")]] kernel decltype(poly_gemv_v4_r_t<2>) poly_gemv_v4_r_t<2>;
template [[host_name("poly_gemv_v4_r4")]] kernel decltype(poly_gemv_v4_r_t<4>) poly_gemv_v4_r_t<4>;
template [[host_name("poly_gemv_v4_r8")]] kernel decltype(poly_gemv_v4_r_t<8>) poly_gemv_v4_r_t<8>;

// Barrier-free 4-SG multi-row BF16/F32 GEMV (1 SG = 32 lanes per output row, 4 outputs/TG, zero TG memory).
kernel void poly_gemv_v4_sg_1(constant BasicArgs& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint warp = tid >> 5u, lane = tid & 31u;
    const uint o = grp * 4u + warp;
    if (o >= uint(a.rows)) return;
    const int n4 = a.n >> 2;
    device const packed_float4* x4 = reinterpret_cast<device const packed_float4*>(a.p[1]);
    float acc = 0.0f;
    if (a.kind) {
        device const packed_ushort4* w4 = reinterpret_cast<device const packed_ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
#pragma clang loop unroll_count(2)
        for (int i = int(lane); i < n4; i += 32) {
            const float4 wf = as_type<float4>(uint4(ushort4(w4[i])) << 16u);
            acc += dot(wf, float4(x4[i]));
        }
    } else {
        device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(a.p[0]) + ulong(o) * ulong(n4);
#pragma clang loop unroll_count(2)
        for (int i = int(lane); i < n4; i += 32) acc += dot(float4(w4[i]), float4(x4[i]));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) a.p[2][o] = sum;
}

template<int MAXR>
kernel void poly_gemv_v4_sg_r_t(constant BasicArgs& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint warp = tid >> 5u, lane = tid & 31u;
    const uint o = grp * 4u + warp;
    if (o >= uint(a.rows)) return;
    const int n4 = a.n >> 2;
    const int ntok = int(a.count);
    device const packed_float4* x4 = reinterpret_cast<device const packed_float4*>(a.p[1]);
    float acc[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;
    if (a.kind) {
        device const packed_ushort4* w4 = reinterpret_cast<device const packed_ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(lane); i < n4; i += 32) {
            const float4 wf = as_type<float4>(uint4(ushort4(w4[i])) << 16u);
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, float4(x4[ulong(t) * ulong(n4) + uint(i)]));
            }
        }
    } else {
        device const packed_float4* w4 = reinterpret_cast<device const packed_float4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(lane); i < n4; i += 32) {
            const float4 wf = float4(w4[i]);
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, float4(x4[ulong(t) * ulong(n4) + uint(i)]));
            }
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR == 2 || t < ntok) {
            const float sum = simd_sum(acc[t]);
            if (lane == 0u) a.p[2][ulong(t) * ulong(a.rows) + o] = sum;
        }
    }
}
template [[host_name("poly_gemv_v4_sg_r2")]] kernel decltype(poly_gemv_v4_sg_r_t<2>) poly_gemv_v4_sg_r_t<2>;
template [[host_name("poly_gemv_v4_sg_r4")]] kernel decltype(poly_gemv_v4_sg_r_t<4>) poly_gemv_v4_sg_r_t<4>;
template [[host_name("poly_gemv_v4_sg_r8")]] kernel decltype(poly_gemv_v4_sg_r_t<8>) poly_gemv_v4_sg_r_t<8>;

kernel void poly_moe_sum_v4(constant BasicArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    const uint n4 = uint(a.n);
    const ulong row = ulong(i) / ulong(n4);
    const ulong col4 = ulong(i) - row * ulong(n4);
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[0]);
    device const float* w = a.p[1] + row * ulong(a.stride);
    device float4* acc4 = reinterpret_cast<device float4*>(a.p[2]);
    float4 sum = float4(0.0f);
    if (a.stride == 8) {
        const ulong base = row * 8ul * ulong(n4) + col4;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const float wk = w[k];
            if (wk != 0.0f) sum = fma(float4(wk), x4[base + ulong(k) * ulong(n4)], sum);
        }
    } else {
        const ulong base = row * ulong(a.stride) * ulong(n4) + col4;
        for (int k = 0; k < a.stride; ++k) {
            const float wk = w[k];
            if (wk != 0.0f) sum = fma(float4(wk), x4[base + ulong(k) * ulong(n4)], sum);
        }
    }
    acc4[i] += sum;
}

// Fast vectorized 4-row-per-TG GEMV for ni % 4 == 0 && ni >= 256 (128 threads = 4 SIMD groups, 1 SG per output row,
// float4/ushort4 loads, zero threadgroup_barrier).
kernel void poly_gemv_v4(constant BasicArgs& a [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong o = ulong(group.x) * 4 + ulong(sg);
    if (o >= ulong(a.rows)) return;
    const ulong token = group.y;
    const int n4 = a.n >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(
        a.p[1] + (token * ulong(a.rows / a.stride) + o / ulong(a.stride)) * ulong(a.n));
    float acc = 0.0f;
    if (a.kind) {
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(a.p[0]) + o * ulong(n4);
        for (int i = int(lane); i < n4; i += 32) {
            acc += dot(as_type<float4>(uint4(w4[i]) << 16), x4[i]);
        }
    } else {
        device const float4* w4 = reinterpret_cast<device const float4*>(a.p[0]) + o * ulong(n4);
        for (int i = int(lane); i < n4; i += 32) {
            acc += dot(w4[i], x4[i]);
        }
    }
    const float sum = simd_sum(acc);
    if (!lane) a.p[2][token * ulong(a.rows) + o] = sum;
}

// Mirrors GatherAddArgs in basic.cpp; unique tok_ids[i] guarantees zero write races and zero atomics.
struct GatherAddArgs {
    device const float* dx;
    device const int* tok_ids;
    device const int* tok_off;
    device const int* row_idx;
    device const float* row_w;
    device float* acc;
    int n;
    int n_tok;
    ulong count;
};

kernel void poly_moe_gather_add_v4(constant GatherAddArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= a.count) return;
    const ulong n4 = ulong(a.n);
    const ulong i = ulong(gid) / n4;
    const ulong c4 = ulong(gid) - i * n4;
    const int p0 = a.tok_off[i];
    const int p1 = a.tok_off[i + 1];
    if (p0 >= p1) return;
    const ulong t = ulong(a.tok_ids[i]);
    device const float4* dx4 = reinterpret_cast<device const float4*>(a.dx);
    device float4* acc4 = reinterpret_cast<device float4*>(a.acc);
    float4 sum = float4(0.0f);
    for (int p = p0; p < p1; ++p) {
        sum = fma(float4(a.row_w[p]), dx4[ulong(a.row_idx[p]) * n4 + c4], sum);
    }
    acc4[t * n4 + c4] += sum;
}

kernel void poly_moe_gather_add_f32(constant GatherAddArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= a.count) return;
    const ulong n = ulong(a.n);
    const ulong i = ulong(gid) / n;
    const ulong c = ulong(gid) - i * n;
    const int p0 = a.tok_off[i];
    const int p1 = a.tok_off[i + 1];
    if (p0 >= p1) return;
    const ulong t = ulong(a.tok_ids[i]);
    float sum = 0.0f;
    for (int p = p0; p < p1; ++p) {
        sum = fma(a.row_w[p], a.dx[ulong(a.row_idx[p]) * n + c], sum);
    }
    a.acc[t * n + c] += sum;
}

struct GatherHalfArgs {
    device const half* src;
    device const int* row_ids;
    device half* dst;
    int n;
    int n_rows;
    ulong count;
};

kernel void poly_gather_half_v8(constant GatherHalfArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= a.count) return;
    const ulong n8 = ulong(a.n);
    const ulong r = ulong(gid) / n8;
    const ulong c8 = ulong(gid) - r * n8;
    const ulong src_row = ulong(a.row_ids[r]);
    device const uint4* src8 = reinterpret_cast<device const uint4*>(a.src);
    device uint4* dst8 = reinterpret_cast<device uint4*>(a.dst);
    dst8[r * n8 + c8] = src8[src_row * n8 + c8];
}

kernel void poly_gather_half_f16(constant GatherHalfArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= a.count) return;
    const ulong n = ulong(a.n);
    const ulong r = ulong(gid) / n;
    const ulong c = ulong(gid) - r * n;
    const ulong src_row = ulong(a.row_ids[r]);
    a.dst[r * n + c] = a.src[src_row * n + c];
}

kernel void poly_elementwise(constant BasicArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    if (a.kind == 0) a.p[1][i] = as_type<float>(uint(reinterpret_cast<device ushort*>(a.p[0])[i]) << 16);
    else if (a.kind == 1) a.p[1][i] = a.p[0][i] * a.scale;
    else if (a.kind == 2) a.p[1][i] += a.p[0][i] * a.scale;
    // precise::tanh in both: the library's tanh is the fast one even under MathModeSafe, and it gave nan where GELU's
    // gate was large (14 of the 63 rows of Gemma 4's first layer in a prompt batch), where CUDA's tanhf gives 1
    else if (a.kind == 3) a.p[0][i] = a.scale * precise::tanh(a.p[0][i] / a.scale);
    else if (a.kind == 4) a.p[1][i] += a.p[0][i % a.n];
    else if (a.kind == 5 || a.kind == 6 || a.kind == 15 || a.kind == 16) {
        ulong at = a.p[1] ? i : (i / a.n) * 2 * a.n + i % a.n;
        float g = a.p[0][at], u = a.p[1] ? a.p[1][i] : a.p[0][at+a.n];
        float res;
        if (a.kind == 5 || a.kind == 15) { g=min(g,a.scale); u=clamp(u,-a.scale,a.scale); res=g/(1.0f+exp(-g))*u; }
        else res=0.5f*g*(1.0f+precise::tanh(0.7978845608028654f*g*(1.0f+0.044715f*g*g)))*u;
        if (a.kind >= 15) reinterpret_cast<device half*>(a.p[2])[i] = half(res);
        else a.p[2][i] = res;
    } else if (a.kind == 7) {
        ulong row=i/a.n, col=i%a.n; float sum=0;
        for (int k=0;k<a.stride;++k) {
            const float w = a.p[1][row*a.stride+k];
            if (w == 0.0f) continue;
            sum += w * a.p[0][(row*a.stride+k)*a.n+col];
        }
        a.p[2][i]+=sum;
    } else if (a.kind == 8) a.p[0][i] /= 1.0f+exp(-a.p[1][(i/a.n)*a.stride+(a.rows?0:i%a.n)]);
    else if (a.kind == 9) {
        int pair = i < uint(a.n) ? 0 : 2; ulong j = i < uint(a.n) ? i : i-a.n;
        reinterpret_cast<device uint*>(a.p[pair+1])[j]=reinterpret_cast<device uint*>(a.p[pair])[j];
    } else if (a.kind == 10) {
        a.p[1][i] = float(reinterpret_cast<device const half*>(a.p[0])[i]);
    }

}

inline ushort basic_snap_pack_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
inline ushort basic_snap_pack_f16(float v, thread bool& ovf) {
    if (!(v >= -65504.0f && v <= 65504.0f)) {
        ovf = true;
        v = isnan(v) ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    }
    return as_type<ushort>(half(v));
}

struct ConvArgs {
    device const float* x;
    device float* state;
    device const float* w;
    device float* out;
    device void* snap;
    device void* snap_ovf;
    ulong stride;
    int channels, rows, kind;
    uint snaps;
    int snap_fmt, x_stride;
};
// A channel's input at row r: B * x (kind 0) or x (kind 1); before the call's first row, the state's (it holds the
// `past` values before row 0, oldest first)
inline float conv_in(constant ConvArgs& a, uint c, int r, int past) {
    if (r < 0) return a.state[ulong(c) * past + past + r];
    if (a.kind) {
        const ulong x_str = ulong(a.x_stride > 0 ? a.x_stride : a.channels);
        return (a.x + ulong(r) * x_str)[c];
    }
    device const float* x = a.x + ulong(r) * ulong(a.channels) * 3ul;
    return x[c] * x[2 * a.channels + c];
}
// A thread to each channel of each row: a row reads the inputs of the `past` rows before it, so the rows need not
// go in order.  poly_conv_state then moves the state on (here a row's thread could still read the old one).
kernel void poly_conv(constant ConvArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    const uint c = tg.x * shape.x + tid;
    const int row = int(tg.y);
    if (c >= uint(a.channels)) return;
    const int past = a.kind ? 3 : 2;
    device const float* w = a.w + ulong(c) * (past + 1);
    const float s0 = conv_in(a, c, row - past, past), s1 = conv_in(a, c, row - past + 1, past);
    const float s2 = a.kind ? conv_in(a, c, row - 1, past) : 0, v = conv_in(a, c, row, past);
    float y;
    if (a.kind) {
        y = s0*w[0] + s1*w[1] + s2*w[2] + v*w[3];
        y = y / (1.0f + exp(-y));
    } else {
        y = (s0*w[0] + s1*w[1] + v*w[2]) * a.x[ulong(row) * a.channels * 3 + a.channels + c];
    }
    a.out[ulong(row)*a.channels+c]=y;
    if (a.snap && row < 32 && ((a.snaps >> row) & 1u)) {   // the state after this row
        const ulong off = ulong(popcount(a.snaps & ((1u << row)-1u))) * a.stride + ulong(c)*past;
        if (a.snap_fmt == 0) {
            device float* dst = static_cast<device float*>(a.snap) + off;
            if (a.kind) { dst[0]=s1; dst[1]=s2; dst[2]=v; }
            else { dst[0]=s1; dst[1]=v; }
        } else if (a.snap_fmt == 1) {
            device ushort* dst = static_cast<device ushort*>(a.snap) + off;
            bool ovf = false;
            if (a.kind) {
                dst[0] = basic_snap_pack_f16(s1, ovf);
                dst[1] = basic_snap_pack_f16(s2, ovf);
                dst[2] = basic_snap_pack_f16(v, ovf);
            } else {
                dst[0] = basic_snap_pack_f16(s1, ovf);
                dst[1] = basic_snap_pack_f16(v, ovf);
            }
            if (ovf && a.snap_ovf)
                atomic_fetch_or_explicit(static_cast<device atomic_uint*>(a.snap_ovf), 1u, memory_order_relaxed);
        } else {
            device ushort* dst = static_cast<device ushort*>(a.snap) + off;
            if (a.kind) {
                dst[0] = basic_snap_pack_bf16(s1);
                dst[1] = basic_snap_pack_bf16(s2);
                dst[2] = basic_snap_pack_bf16(v);
            } else {
                dst[0] = basic_snap_pack_bf16(s1);
                dst[1] = basic_snap_pack_bf16(v);
            }
        }
    }
}
// The state after the call's last row: the last `past` inputs, the old state's where the call has fewer rows (read
// before they are written over: state[i] takes old state[rows + i])
kernel void poly_conv_state(constant ConvArgs& a [[buffer(0)]], uint c [[thread_position_in_grid]]) {
    if (c >= uint(a.channels)) return;
    const int past = a.kind ? 3 : 2;
    for (int i = 0; i < past; ++i) a.state[ulong(c) * past + i] = conv_in(a, c, a.rows - past + i, past);
}

struct RouteArgs {
    device const float* logits;
    device const float* bias;
    device const float* escale;
    device int* ids;
    device float* weights;
    device atomic_uint* skip_cnt;
    int experts, used, rows, gate;
    float in_scale, w_scale;
    int norm, route_top;
    float skip_weight;
    int skip_min, tail_renorm, bias_from_rank;
};
// Inkling validation (gate 5). Reduce modulo ln(2) before the Metal
// exponential so conversion to base 2 loses fewer bits. The low part
// compensates for rounding ln(2) to float. A one-ulp change in a sigmoid
// weight can move the next pass across a Q8_1 rounding boundary.
inline float ink_exp(float x) {
    if (!(abs(x) <= 80.0f)) return exp(x);
    float k = rint(x * 1.4426950408889634f);
    float r = fma(k, -0.6931471805599453f, x);
    r = fma(k, 1.904654323148236e-9f, r);
    return ldexp(exp(r), int(k));
}
kernel void poly_route(constant RouteArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float p[16], pick[16], mx=-INFINITY;
    const int per = a.experts <= 64 ? 2 : a.experts <= 128 ? 4 : a.experts <= 256 ? 8 : 16;
    for(int k=0;k<per;++k) {
        int e=lane+32*k;
        p[k]=e<a.experts ? a.logits[ulong(row)*a.experts+e]*a.in_scale : -INFINITY;
        mx=max(mx,p[k]);
    }
    if(a.gate==0) {
        for(int o=16;o;o>>=1) mx=max(mx,simd_shuffle_xor(mx,o));
        float sum=0;
        for(int k=0;k<per;++k) { p[k]=int(lane)+32*k<a.experts ? exp(p[k]-mx):0; sum+=p[k]; }
        for(int o=16;o;o>>=1) sum+=simd_shuffle_xor(sum,o);
        const float inv=1.0f/sum;
        for(int k=0;k<per;++k) p[k]*=inv;
    } else if(a.gate==3) {
        // sigmoid_logit_add (Kolibri 1): the weights are the sigmoid of the scores, but the pick is on the scores and
        // the bias, so it is taken before the scores turn to weights
        for(int k=0;k<per;++k) {
            int e=lane+32*k;
            pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0): -INFINITY;
            p[k]=e<a.experts ? 1.0f/(1.0f+exp(-p[k])) : -INFINITY;
        }
    } else if(a.gate==4) {
        // softmax_logit_add (--cache-bias): pick on scaled raw logits + bias; final weights are softmax over only the
        // chosen n_used unbiased scaled logits, matching CPU Engine::route_cached()
        for(int k=0;k<per;++k) {
            int e=lane+32*k;
            pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0.0f) : -INFINITY;
        }
    } else {
        for(int k=0;k<per;++k) {
            float x=p[k];
            if (a.gate == 5) p[k] = 1.0f / (1.0f + ink_exp(-x));
            else p[k]=a.gate==1 ? 1.0f/(1.0f+exp(-x)) : sqrt(x>20 ? x:log(1.0f+exp(x)));
        }
    }
    if(a.gate!=3 && a.gate!=4) for(int k=0;k<per;++k) {
        int e=lane+32*k;
        pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0): -INFINITY;
    }
    // Guard against non-finite or -inf router scores: keep every valid expert strictly above -INFINITY so the
    // selection loop below always picks distinct valid expert IDs in [0, a.experts) instead of leaving `at == a.experts`.
    // Clamp +INFINITY logits under gate == 4 to FLT_MAX so softmax exp(mine - mx_c) produces 1.0 instead of 0/NaN.
    // Finite scores are untouched, keeping the normal path bit-identical.
    for (int k = 0; k < per; ++k) {
        int e = int(lane) + 32 * k;
        if (e < a.experts) {
            if (!(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                p[k] = a.gate == 4 ? -INFINITY : 0.0f;
            } else if (a.gate == 4 && !isfinite(p[k])) {
                p[k] = FLT_MAX;
            }
        }
    }
    float sum=0, mine=0; int my_id=0;
    const int k0 = (a.gate == 4 && a.bias_from_rank > 0) ? min(a.bias_from_rank, a.used) : 0;
    if (k0 > 0) {
        float raw_pick[16];
        for (int k = 0; k < per; ++k) {
            int e = int(lane) + 32 * k;
            raw_pick[k] = e < a.experts ? (p[k] > -INFINITY ? p[k] : -FLT_MAX) : -INFINITY;
        }
        for (int j = 0; j < a.used; ++j) {
            float best = -INFINITY; int at = a.experts;
            if (j < k0) {
                for (int k = 0; k < per; ++k) if (raw_pick[k] > best) { best = raw_pick[k]; at = int(lane) + 32 * k; }
            } else {
                for (int k = 0; k < per; ++k) if (pick[k] > best) { best = pick[k]; at = int(lane) + 32 * k; }
            }
            for (int o = 16; o; o >>= 1) {
                float b = simd_shuffle_xor(best, o); int id = simd_shuffle_xor(at, o);
                if (b > best || (b == best && id < at)) { best = b; at = id; }
            }
            if (at >= a.experts) at = j < a.experts ? j : 0;
            float pw = -INFINITY;
            if (at < a.experts) {
                for (int k = 0; k < per; ++k) if (int(lane) + 32 * k == at) { pw = p[k]; raw_pick[k] = -INFINITY; pick[k] = -INFINITY; }
                pw = simd_shuffle(pw, at % 32);
            }
            sum += pw;
            if (int(lane) == j) { mine = pw; my_id = at; }
        }
        // Re-sort tail [k0, used) descending by unbiased raw scaled logit (ties: lower expert id).
        if (k0 < a.used) {
            float rem_v = (int(lane) >= k0 && int(lane) < a.used) ? mine : -INFINITY;
            int rem_id = (int(lane) >= k0 && int(lane) < a.used) ? my_id : a.experts;
            float out_v = mine;
            int out_id = my_id;
            for (int s = k0; s < a.used; ++s) {
                float best = rem_v;
                int at = rem_id;
                for (int o = 16; o; o >>= 1) {
                    float b = simd_shuffle_xor(best, o);
                    int id = simd_shuffle_xor(at, o);
                    if (b > best || (b == best && id < at)) { best = b; at = id; }
                }
                if (int(lane) == s) { out_v = best; out_id = at; }
                if (rem_id == at) { rem_v = -INFINITY; rem_id = a.experts; }
            }
            mine = out_v;
            my_id = out_id;
        }
    } else {
        for(int j=0;j<a.used;++j) {
            float best=-INFINITY; int at=a.experts;
            for(int k=0;k<per;++k) if(pick[k]>best) {best=pick[k];at=lane+32*k;}
            for(int o=16;o;o>>=1) {
                float b=simd_shuffle_xor(best,o); int id=simd_shuffle_xor(at,o);
                if(b>best || (b==best && id<at)) {best=b;at=id;}
            }
            if (at >= a.experts) at = j < a.experts ? j : 0;
            float pw = a.gate == 4 ? -INFINITY : 0.0f;
            if(at<a.experts) {
                for(int k=0;k<per;++k) if(int(lane)+32*k==at) {pw=p[k];pick[k]=-INFINITY;}
                pw=simd_shuffle(pw,at%32);
                if (a.gate != 4 && !isfinite(pw)) pw = 0.0f;
            }
            sum+=pw;
            if(int(lane)==j) {mine=pw;my_id=at;}
        }
    }
    if (a.gate == 4) {
        const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts && isfinite(mine);
        float mx_c = ok ? mine : -INFINITY;
        mx_c = simd_max(mx_c);
        float wc = (ok && isfinite(mx_c)) ? exp(mine - mx_c) : 0.0f;
        float sum_c = simd_sum(wc);
        mine = wc;
        sum = sum_c;
    }
    if (a.route_top <= 0 && a.skip_weight <= 0.0f) {
        if (int(lane) >= a.used) return;
        if (my_id < 0 || my_id >= a.experts) {
            a.ids[ulong(row) * a.used + lane] = 0;
            a.weights[ulong(row) * a.used + lane] = 0.0f;
            return;
        }
        if (a.norm) mine /= a.gate == 5 ? sum + 1e-20f : max(sum, 6.103515625e-5f);
        if (a.escale) mine *= a.escale[my_id];
        if (a.w_scale != 0) mine *= a.w_scale;
        a.ids[ulong(row) * a.used + lane] = my_id;
        a.weights[ulong(row) * a.used + lane] = mine;
        return;
    }
    // Opt-in GPU-native pruning: lanes 0..used-1 are already sorted in descending order of `pick`.
    const bool active = int(lane) < a.used;
    const float denom_all = max(sum, 6.103515625e-5f);
    const float rel = active ? (mine / denom_all) : 0.0f;
    bool keep = active;
    if (keep && a.route_top > 0 && int(lane) >= a.route_top) keep = false;
    if (keep && a.skip_weight > 0.0f && int(lane) >= a.skip_min && rel < a.skip_weight) keep = false;
    const float sum_kept = simd_sum(keep ? mine : 0.0f);
    const uint n_skipped = simd_sum((active && !keep) ? 1u : 0u);
    if (lane == 0 && a.skip_cnt) {
        atomic_fetch_add_explicit(&a.skip_cnt[0], n_skipped, memory_order_relaxed);
        atomic_fetch_add_explicit(&a.skip_cnt[1], uint(a.used), memory_order_relaxed);
    }
    if (!active) return;
    if (keep) {
        if (my_id < 0 || my_id >= a.experts) {
            a.ids[ulong(row) * a.used + lane] = 0;
            a.weights[ulong(row) * a.used + lane] = 0.0f;
            return;
        }
        if (a.norm) {
            mine /= max(a.tail_renorm ? sum_kept : sum, 6.103515625e-5f);
        } else if (a.tail_renorm && sum_kept > 0.0f) {
            mine *= sum / max(sum_kept, 6.103515625e-5f);
        }
        if (a.escale) mine *= a.escale[my_id];
        if (a.w_scale != 0) mine *= a.w_scale;
        a.ids[ulong(row) * a.used + lane] = my_id;
        a.weights[ulong(row) * a.used + lane] = mine;
    } else {
        a.ids[ulong(row) * a.used + lane] = -1;
        a.weights[ulong(row) * a.used + lane] = 0.0f;
    }
}

struct RouteConsensusArgs {
    device const float* logits;
    device const ulong* slots;
    device int* ids;
    device float* weights;
    int experts, used, rows, bias_from_rank;
    float in_scale, vram_bias, consensus_bias, w_scale;
    int norm;
    int pad;
};
kernel void poly_route_consensus(constant RouteConsensusArgs& a [[buffer(0)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint s_forced[16];
    if (tid < 16u) atomic_store_explicit(&s_forced[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = int(sg);
    const int k0 = clamp(a.bias_from_rank, 0, a.used);
    const int per = a.experts <= 64 ? 2 : a.experts <= 128 ? 4 : a.experts <= 256 ? 8 : 16;
    float p[16], raw_p[16];
    uint picked_bits = 0u;
    for (int k = 0; k < per; ++k) {
        int e = int(lane) + 32 * k;
        float v = (row < a.rows && e < a.experts) ? a.logits[ulong(row) * a.experts + e] * a.in_scale : -INFINITY;
        float rp = v;
        // Guard against non-finite or -inf logits: keep valid experts strictly above -INFINITY in p[] so Pass 1/2
        // never emit `at == a.experts`, keep raw_p[] at -INFINITY for NaN/-inf so degenerate rows get zero weight,
        // and clamp +INFINITY to FLT_MAX so final softmax produces 1.0 instead of 0/NaN. Finite inputs are untouched.
        if (row < a.rows && e < a.experts) {
            if (!(v > -INFINITY)) {
                v = -FLT_MAX;
                rp = -INFINITY;
            } else if (!isfinite(v)) {
                v = FLT_MAX;
                rp = FLT_MAX;
            }
        }
        p[k] = v;
        raw_p[k] = rp;
    }

    // Pass 1: unbiased Top-k0 per row; union all cold misses (slots[e] == 0) into s_forced.
    float mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < k0; ++j) {
        float best = -INFINITY;
        int at = a.experts;
        for (int k = 0; k < per; ++k) if (p[k] > best) { best = p[k]; at = int(lane) + 32 * k; }
        for (int o = 16; o; o >>= 1) {
            float b = simd_shuffle_xor(best, o);
            int id = simd_shuffle_xor(at, o);
            if (b > best || (b == best && id < at)) { best = b; at = id; }
        }
        if (at >= a.experts) at = j < a.experts ? j : 0;
        float pw = -INFINITY;
        if (at < a.experts) {
            for (int k = 0; k < per; ++k) {
                if (int(lane) + 32 * k == at) {
                    pw = raw_p[k];
                    p[k] = -INFINITY;
                    picked_bits |= (1u << k);
                }
            }
            pw = simd_shuffle(pw, at & 31);
        }
        if (int(lane) == j) { mine = pw; my_id = at; }
        if (lane == 0u && row < a.rows && at < a.experts) {
            bool in_vram = a.slots != nullptr && a.slots[at] != 0ul;
            if (!in_vram) atomic_fetch_or_explicit(&s_forced[at >> 5], 1u << (at & 31), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: select remaining tail slots [k0, used) using VRAM (+vram_bias) U C_forced (+consensus_bias).
    float pick[16];
    for (int k = 0; k < per; ++k) {
        int e = int(lane) + 32 * k;
        if (row < a.rows && e < a.experts && !(picked_bits & (1u << k))) {
            bool in_vram = a.slots != nullptr && a.slots[e] != 0ul;
            float bonus = 0.0f;
            if (in_vram) {
                bonus = a.vram_bias;
            } else {
                uint mask = atomic_load_explicit(&s_forced[e >> 5], memory_order_relaxed);
                if ((mask >> (e & 31)) & 1u) bonus = a.consensus_bias;
            }
            float pk = raw_p[k] + bonus;
            if (!(pk > -INFINITY)) pk = -FLT_MAX;
            pick[k] = pk;
        } else {
            pick[k] = -INFINITY;
        }
    }
    for (int j = k0; j < a.used; ++j) {
        float best = -INFINITY;
        int at = a.experts;
        for (int k = 0; k < per; ++k) if (pick[k] > best) { best = pick[k]; at = int(lane) + 32 * k; }
        for (int o = 16; o; o >>= 1) {
            float b = simd_shuffle_xor(best, o);
            int id = simd_shuffle_xor(at, o);
            if (b > best || (b == best && id < at)) { best = b; at = id; }
        }
        if (at >= a.experts) at = j < a.experts ? j : 0;
        float pw = -INFINITY;
        if (at < a.experts) {
            for (int k = 0; k < per; ++k) if (int(lane) + 32 * k == at) { pw = raw_p[k]; pick[k] = -INFINITY; }
            pw = simd_shuffle(pw, at & 31);
        }
        if (int(lane) == j) { mine = pw; my_id = at; }
    }

    // Re-sort tail [k0, used) descending by unbiased raw scaled logit (ties: lower expert id).
    if (k0 < a.used) {
        float rem_v = (int(lane) >= k0 && int(lane) < a.used) ? mine : -INFINITY;
        int rem_id = (int(lane) >= k0 && int(lane) < a.used) ? my_id : a.experts;
        float out_v = mine;
        int out_id = my_id;
        for (int s = k0; s < a.used; ++s) {
            float best = rem_v;
            int at = rem_id;
            for (int o = 16; o; o >>= 1) {
                float b = simd_shuffle_xor(best, o);
                int id = simd_shuffle_xor(at, o);
                if (b > best || (b == best && id < at)) { best = b; at = id; }
            }
            if (int(lane) == s) { out_v = best; out_id = at; }
            if (rem_id == at) { rem_v = -INFINITY; rem_id = a.experts; }
        }
        mine = out_v;
        my_id = out_id;
    }

    if (row >= a.rows) return;
    const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts && isfinite(mine);
    float mx_c = ok ? mine : -INFINITY;
    mx_c = simd_max(mx_c);
    float wc = (ok && isfinite(mx_c)) ? exp(mine - mx_c) : 0.0f;
    float sum_c = simd_sum(wc);
    if (int(lane) >= a.used) return;
    if (my_id < 0 || my_id >= a.experts) {
        a.ids[ulong(row) * a.used + lane] = 0;
        a.weights[ulong(row) * a.used + lane] = 0.0f;
        return;
    }
    if (a.norm) wc /= max(sum_c, 6.103515625e-5f);
    if (a.w_scale != 0.0f) wc *= a.w_scale;
    a.ids[ulong(row) * a.used + lane] = my_id;
    a.weights[ulong(row) * a.used + lane] = wc;
}

// Parallel 8-SG (256 threads/row) MoE router for experts in [64, 512] (unpruned): PER=1 (<=256) or PER=2 (257..512).
// Preserves exact tie-breaking (lowest expert index) and parity with poly_route across gates 0..4 and non-finite logits.
template<int PER>
kernel void poly_route_256_t(constant RouteArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_mx[8], s_sum[8], s_best[8], s_pw[8];
    threadgroup int s_id[8];

    float p[PER], pick[PER];
    float mx = -INFINITY;
#pragma clang loop unroll(full)
    for (int k = 0; k < PER; ++k) {
        const int e = int(tid) + 256 * k;
        p[k] = e < a.experts ? a.logits[ulong(row) * ulong(a.experts) + ulong(e)] * a.in_scale : -INFINITY;
        mx = max(mx, p[k]);
    }
    if (a.gate == 0) {
        mx = simd_max(mx);
        if (lane == 0u) s_mx[sg] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mx = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                 max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            const int e = int(tid) + 256 * k;
            p[k] = e < a.experts ? exp(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        sum = simd_sum(sum);
        if (lane == 0u) s_sum[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = ((s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3])) +
              ((s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]));
        const float inv = 1.0f / sum;
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) p[k] *= inv;
    } else if (a.gate == 3) {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            const int e = int(tid) + 256 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
            p[k] = e < a.experts ? 1.0f / (1.0f + exp(-p[k])) : -INFINITY;
        }
    } else if (a.gate == 4) {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            const int e = int(tid) + 256 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
        }
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            const float x = p[k];
            p[k] = a.gate == 1 ? 1.0f / (1.0f + exp(-x)) : sqrt(x > 20.0f ? x : log(1.0f + exp(x)));
        }
    }
    if (a.gate != 3 && a.gate != 4) {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            const int e = int(tid) + 256 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
        }
    }
    // Guard against non-finite or -inf router scores: keep every valid expert strictly above -INFINITY so the
    // selection loop below always picks distinct valid expert IDs in [0, a.experts) instead of leaving `g_at == a.experts`.
    // Clamp +INFINITY logits under gate == 4 to FLT_MAX so softmax exp(mine - mx_c) produces 1.0 instead of 0/NaN.
    // Finite scores are untouched, keeping the normal path bit-identical.
#pragma clang loop unroll(full)
    for (int k = 0; k < PER; ++k) {
        const int e = int(tid) + 256 * k;
        if (e < a.experts) {
            if (!(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                p[k] = a.gate == 4 ? -INFINITY : 0.0f;
            } else if (a.gate == 4 && !isfinite(p[k])) {
                p[k] = FLT_MAX;
            }
        }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < a.used; ++j) {
        float best = -INFINITY, bp = a.gate == 4 ? -INFINITY : 0.0f;
        int at = a.experts;
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            if (pick[k] > best) {
                best = pick[k];
                at = int(tid) + 256 * k;
                bp = p[k];
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float b = simd_shuffle_xor(best, o);
            const int id = simd_shuffle_xor(at, o);
            const float wv = simd_shuffle_xor(bp, o);
            if (b > best || (b == best && id < at)) { best = b; at = id; bp = wv; }
        }
        if (lane == 0u) { s_best[sg] = best; s_id[sg] = at; s_pw[sg] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_best = s_best[0], g_pw = s_pw[0];
        int g_at = s_id[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (s_best[s] > g_best || (s_best[s] == g_best && s_id[s] < g_at)) {
                g_best = s_best[s]; g_at = s_id[s]; g_pw = s_pw[s];
            }
        }
        if (g_at >= a.experts) {
            g_at = j < a.experts ? j : 0;
            g_pw = a.gate == 4 ? -INFINITY : 0.0f;
        } else if (a.gate != 4 && !isfinite(g_pw)) {
            g_pw = 0.0f;
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < PER; ++k) {
            if (int(tid) + 256 * k == g_at) pick[k] = -INFINITY;
        }
        sum += g_pw;
        if (int(tid) == j) { mine = g_pw; my_id = g_at; }
        if (j + 1 < a.used) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0u) return;
    if (a.gate == 4) {
        const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts && isfinite(mine);
        float mx_c = ok ? mine : -INFINITY;
        mx_c = simd_max(mx_c);
        const float wc = (ok && isfinite(mx_c)) ? exp(mine - mx_c) : 0.0f;
        const float sum_c = simd_sum(wc);
        mine = wc;
        sum = sum_c;
    }
    if (int(lane) >= a.used) return;
    if (my_id < 0 || my_id >= a.experts) {
        a.ids[ulong(row) * ulong(a.used) + lane] = 0;
        a.weights[ulong(row) * ulong(a.used) + lane] = 0.0f;
        return;
    }
    if (a.norm) mine /= max(sum, 6.103515625e-5f);
    if (a.escale) mine *= a.escale[my_id];
    if (a.w_scale != 0.0f) mine *= a.w_scale;
    a.ids[ulong(row) * ulong(a.used) + lane] = my_id;
    a.weights[ulong(row) * ulong(a.used) + lane] = mine;
}
template [[host_name("poly_route_256_1")]] kernel decltype(poly_route_256_t<1>) poly_route_256_t<1>;
template [[host_name("poly_route_256_2")]] kernel decltype(poly_route_256_t<2>) poly_route_256_t<2>;

// Bitwise finiteness check immune to Metal fast_math.
inline bool poly_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

// Zero-barrier 1-warp (32-lane) top-K router for experts <= 256 (compile-time PER=8 in registers, 0 TG barriers).
kernel void poly_route_32_8(constant RouteArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    float p[8], pick[8];
    float mx = -INFINITY;
    device const float* row_logits = a.logits + ulong(row) * ulong(a.experts);
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int e = int(lane) + 32 * k;
        p[k] = e < a.experts ? row_logits[e] * a.in_scale : -INFINITY;
        mx = max(mx, p[k]);
    }
    // Fast path for normalized softmax routing without bias/escale: run top-K directly on finite
    // raw logits and evaluate exp() only on the selected winners (32x fewer exp() calls for 256->8).
    if (a.gate == 0 && a.norm != 0 && a.bias == nullptr && a.escale == nullptr) {
        bool bad = false;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            if (e < a.experts && !poly_is_finite_bits(p[k])) bad = true;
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
            if (int(lane) >= a.used) return;
            if (my_id < 0 || my_id >= a.experts) {
                a.ids[ulong(row) * ulong(a.used) + lane] = 0;
                a.weights[ulong(row) * ulong(a.used) + lane] = 0.0f;
                return;
            }
            float out_w = w / max(sum_w, 6.103515625e-5f);
            if (a.w_scale != 0.0f) out_w *= a.w_scale;
            a.ids[ulong(row) * ulong(a.used) + lane] = my_id;
            a.weights[ulong(row) * ulong(a.used) + lane] = out_w;
            return;
        }
    }
    if (a.gate == 0) {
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
        for (int k = 0; k < 8; ++k) p[k] *= inv;
    } else if (a.gate == 3) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
            p[k] = e < a.experts ? 1.0f / (1.0f + exp(-p[k])) : -INFINITY;
        }
    } else if (a.gate == 4) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
        }
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const float x = p[k];
            p[k] = a.gate == 1 ? 1.0f / (1.0f + exp(-x)) : sqrt(x > 20.0f ? x : log(1.0f + exp(x)));
        }
    }
    if (a.gate != 3 && a.gate != 4) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = int(lane) + 32 * k;
            pick[k] = e < a.experts ? p[k] + (a.bias ? a.bias[e] : 0.0f) : -INFINITY;
        }
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int e = int(lane) + 32 * k;
        if (e < a.experts) {
            if (!(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                p[k] = a.gate == 4 ? -INFINITY : 0.0f;
            } else if (a.gate == 4 && !isfinite(p[k])) {
                p[k] = FLT_MAX;
            }
        }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < a.used; ++j) {
        float best = -INFINITY, bp = a.gate == 4 ? -INFINITY : 0.0f;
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
            bp = a.gate == 4 ? -INFINITY : 0.0f;
        } else if (a.gate != 4 && !isfinite(bp)) {
            bp = 0.0f;
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            if (int(lane) + 32 * k == at) pick[k] = -INFINITY;
        }
        sum += bp;
        if (int(lane) == j) { mine = bp; my_id = at; }
    }
    if (a.gate == 4) {
        const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts && isfinite(mine);
        const float mx_c = simd_max(ok ? mine : -INFINITY);
        const float wc = (ok && isfinite(mx_c)) ? exp(mine - mx_c) : 0.0f;
        mine = wc;
        sum = simd_sum(wc);
    }
    if (int(lane) >= a.used) return;
    if (my_id < 0 || my_id >= a.experts) {
        a.ids[ulong(row) * ulong(a.used) + lane] = 0;
        a.weights[ulong(row) * ulong(a.used) + lane] = 0.0f;
        return;
    }
    if (a.norm) mine /= max(sum, 6.103515625e-5f);
    if (a.escale) mine *= a.escale[my_id];
    if (a.w_scale != 0.0f) mine *= a.w_scale;
    a.ids[ulong(row) * ulong(a.used) + lane] = my_id;
    a.weights[ulong(row) * ulong(a.used) + lane] = mine;
}

struct ScaledArgs { device const float* x[32]; device float* acc[32]; float w[32]; int count,n; };
kernel void poly_scaled(constant ScaledArgs& a [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    if(i>=uint(a.n)) return;
    for(int k=0;k<a.count;++k) a.acc[k][i]+=a.x[k][i]*a.w[k];
}
// The likeliest token and its probability: one threadgroup per row (up to 1,024 threads), its SIMD groups' results
// joined through threadgroup memory; a vocabulary of 248K was 1.8 ms on 32 threads.
kernel void poly_likeliest(constant BasicArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[32], ts[32];
    threadgroup int ta[32];
    device const float* x = a.p[0] + ulong(row) * a.n;
    device float* out = a.p[1] + ulong(row) * 2;
    const uint groups = (nt + 31) / 32;
    float m = -INFINITY;
    for (int i = tid; i < a.n; i += nt) m = fmax(m, x[i]);
    m = simd_max(m);
    if (!lane) tm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = tm[0];
    for (uint g = 1; g < groups; ++g) m = fmax(m, tm[g]);
    float sum = 0;
    int at = a.n;
    for (int i = tid; i < a.n; i += nt) {
        float v = x[i];
        if (v == m) at = min(at, i);
        if (v - m > -20.0f) sum += exp(v - m);
    }
    sum = simd_sum(sum);
    at = simd_min(at);
    if (!lane) { ts[sg] = sum; ta[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    sum = 0;
    at = a.n;
    for (uint g = 0; g < groups; ++g) { sum += ts[g]; at = min(at, ta[g]); }
    reinterpret_cast<device int*>(out)[0] = at < a.n ? at : 0;
    out[1] = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
}

// --draft-vocab-file: a result's index into the curated rows back to its token (likeliest_remap_ids())
kernel void poly_likeliest_remap(constant BasicArgs& a [[buffer(0)]], uint row [[thread_position_in_grid]]) {
    if (row >= a.count) return;
    device int* out = reinterpret_cast<device int*>(a.p[0]) + ulong(row) * 2;
    const int at = out[0];
    out[0] = at >= 0 && at < a.n ? reinterpret_cast<device const int*>(a.p[1])[at] : 0;
}
kernel void poly_likeliest_v4(constant BasicArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[32], ts[32];
    threadgroup int ta[32];
    device const float* x = a.p[0] + ulong(row) * a.n;
    device float* out = a.p[1] + ulong(row) * 2;
    const uint groups = (nt + 31) / 32;
    const int n4 = a.n >> 2;
    const int tail = n4 << 2;
    device const packed_float4* x4 = reinterpret_cast<device const packed_float4*>(x);
    float m = -INFINITY;
    for (int i4 = int(tid); i4 < n4; i4 += int(nt)) {
        const float4 v = float4(x4[i4]);
        m = fmax(m, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    for (int i = tail + int(tid); i < a.n; i += int(nt)) m = fmax(m, x[i]);
    m = simd_max(m);
    if (!lane) tm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = tm[0];
    for (uint g = 1; g < groups; ++g) m = fmax(m, tm[g]);
    float sum = 0.0f;
    int at = a.n;
    for (int i4 = int(tid); i4 < n4; i4 += int(nt)) {
        const float4 v = float4(x4[i4]);
        const int base = i4 << 2;
        if (v.x == m) at = min(at, base);
        if (v.y == m) at = min(at, base + 1);
        if (v.z == m) at = min(at, base + 2);
        if (v.w == m) at = min(at, base + 3);
        if (v.x - m > -20.0f) sum += exp(v.x - m);
        if (v.y - m > -20.0f) sum += exp(v.y - m);
        if (v.z - m > -20.0f) sum += exp(v.z - m);
        if (v.w - m > -20.0f) sum += exp(v.w - m);
    }
    for (int i = tail + int(tid); i < a.n; i += int(nt)) {
        const float v = x[i];
        if (v == m) at = min(at, i);
        if (v - m > -20.0f) sum += exp(v - m);
    }
    sum = simd_sum(sum);
    at = simd_min(at);
    if (!lane) { ts[sg] = sum; ta[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    sum = 0.0f;
    at = a.n;
    for (uint g = 0; g < groups; ++g) { sum += ts[g]; at = min(at, ta[g]); }
    reinterpret_cast<device int*>(out)[0] = at < a.n ? at : 0;
    out[1] = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
}

// The global scales of NVFP4 experts (ExpertScales; mirrors ExpertArgs in basic.cpp), as CUDA's activations put them
// on: rows of n gate values and then n up values (gu), row r's expert ids[r], or e[r] without ids; a missing scale is
// 1.  kind 0: out = the rows scaled (out may be gu); 5 and 6: poly_elementwise's kinds 5 and 6 (SwiGLU clamped at
// limit, GELU) of the scaled rows, n values a row; 1: out[r] *= gate[ids[r]], expert_weights()'s product.
struct ExpertArgs {
    device const float* gu;
    device float* out;
    device const float* gate;
    device const float* up;
    device const int* ids;
    int e[32];
    int n, rows, kind;
    float limit;
};
kernel void poly_expert_rows(constant ExpertArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (a.kind == 1) {
        if (i < uint(a.rows)) {
            const int id = a.ids[i];
            if (id < 0) a.out[i] = 0.0f;
            else if (a.gate) a.out[i] *= a.gate[id];
        }
        return;
    }
    const uint per = a.kind ? a.n : 2 * a.n, row = i / per, col = i % per;
    if (row >= uint(a.rows)) return;
    if (a.ids && a.ids[row] < 0) return;
    const int e = a.gate || a.up ? (a.ids ? a.ids[row] : a.e[row]) : 0;
    const float sg = (a.gate && e >= 0) ? a.gate[e] : 1.0f, su = (a.up && e >= 0) ? a.up[e] : 1.0f;
    device const float* x = a.gu + ulong(row) * 2 * a.n;
    if (!a.kind) { a.out[i] = x[col] * (col < uint(a.n) ? sg : su); return; }
    float g = x[col] * sg, u = x[a.n + col] * su, res;
    if (a.kind == 5 || a.kind == 15) { g = min(g, a.limit); u = clamp(u, -a.limit, a.limit); res = g / (1.0f + exp(-g)) * u; }
    else res = 0.5f * g * (1.0f + precise::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
    if (a.kind >= 15) reinterpret_cast<device half*>(a.out)[i] = half(res);
    else a.out[i] = res;
}
