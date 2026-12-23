// A prompt batch's projections (Mmq::mul) on the matrix units: Metal 4's MetalPerformancePrimitives matmul2d (on the
// M5, its neural accelerators), as the routed experts of metal/kernels/moe_mm.metal do for the Strata engine.  A
// threadgroup takes TM rows of one matrix (an expert's rows lie between its bounds) and TN of its outputs.  Per TK
// values of a row it decodes the TN x TK weights with the block decoders into threadgroup memory as fp16, and matmul2d
// multiplies the rows' fp16 activations, read where they lie, by them, summing in fp32 in its destination; the
// sums go out from there, row r to row ids[r] of y.  dequant.metal comes first (quantized.cpp).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct MmArgs {
    device void* p[7];   // the first matrix, the rows' fp16 activations, y, ids (or null), bounds (or null), from (or null), at (or null)
    ulong stride;        // bytes from one matrix to the next
    ulong row_bytes;     // bytes of one matrix row
    ulong ld;            // floats from one row of y to the next
    int ni, no, total;   // a row's values, the matrices' rows, the call's rows
};

template<typename Block,int QK,void Deq(device const Block*,short,thread half4x4&),int TM,int TN,int TK,int SG,bool BY_IDX=false>
kernel void poly_mm(constant MmArgs& a [[buffer(0)]],uint3 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NTH=SG*32;
    threadgroup half wb[TN*TK];
    threadgroup half xa[BY_IDX ? TM*TK : 1];
    device const int* bounds=static_cast<device const int*>(a.p[4]);
    device const int* ids=static_cast<device const int*>(a.p[3]);
    device const int* from=BY_IDX ? static_cast<device const int*>(a.p[5]) : nullptr;
    device const long* at=static_cast<device const long*>(a.p[6]);
    const int e=int(tg.z),lo=bounds?bounds[e]:0,hi=bounds?bounds[e+1]:a.total,r0=lo+int(tg.y)*TM;
    if(r0>=hi) return;   // past this matrix's rows: the whole threadgroup leaves
    const int f0=int(tg.x)*TN;
    device const uchar* base_e=a.p[0]?(static_cast<device const uchar*>(a.p[0])+(at?ulong(at[e]):ulong(e)*a.stride))
                                     :reinterpret_cast<device const uchar*>(ulong(at[e]));
    device const uchar* w0=base_e+ulong(f0)*a.row_bytes;
    // the matrix's rows: a tile past them reads nothing there
    tensor<device half,dextents<int32_t,2>,tensor_inline> tX(static_cast<device half*>(a.p[1])+(BY_IDX ? 0ul : ulong(lo)*a.ni),
                                                             dextents<int32_t,2>(a.ni,BY_IDX ? a.total : (hi-lo)));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tA(xa,dextents<int32_t,2>(TK,TM));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tW(wb,dextents<int32_t,2>(TK,TN));
    constexpr auto desc=matmul2d_descriptor(TM,TN,TK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<SG>> op;
    auto mA0=tX.slice(0,BY_IDX ? 0 : (r0-lo));
    auto acc=BY_IDX
        ? op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                                                          __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>,float>()
        : op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
                                                          __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>,float>();
    for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
    for(int k0=0;k0<a.ni;k0+=TK) {
        for(int it=tid;it<TN*(TK/16);it+=NTH) {
            const int n=it/(TK/16),k=k0+(it%(TK/16))*16;
            half4x4 v=half4x4(0.0h);
            if(f0+n<a.no) Deq(reinterpret_cast<device const Block*>(w0+ulong(n)*a.row_bytes)+k/QK,short((k%QK)/16),v);
            threadgroup half4* dst=reinterpret_cast<threadgroup half4*>(wb+n*TK+(it%(TK/16))*16);
            dst[0]=v[0];dst[1]=v[1];dst[2]=v[2];dst[3]=v[3];
        }
        if(BY_IDX) {
            for(int it=tid;it<TM*(TK/4);it+=NTH) {
                const int m=it/(TK/4),k=k0+(it%(TK/4))*4,r=r0+m;
                half4 xv=half4(0.0h);
                if(r<hi) {
                    const int src=from ? from[r] : r;
                    xv=*reinterpret_cast<device const half4*>(static_cast<device const half*>(a.p[1])+ulong(src)*a.ni+k);
                }
                *reinterpret_cast<threadgroup half4*>(xa+m*TK+(it%(TK/4))*4)=xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(BY_IDX) op.run(tA,tW,acc);
        else {
            auto mA=tX.slice(k0,r0-lo);
            op.run(mA,tW,acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* y=static_cast<device float*>(a.p[2]);
    for(uint16_t i=0;i<acc.get_capacity();++i)
        if(acc.is_valid_element(i)) {
            const auto ix=acc.get_multidimensional_index(i);   // (output, row)
            const int r=r0+ix[1],f=f0+ix[0];
            if(r<hi && f<a.no) y[ulong(ids?ids[r]:r)*a.ld+f]=acc[i];
        }
}

// A dense matrix's product decodes it once more for each TM rows in poly_mm; instead (dense_mm.metal's dq_f16 and
// gemm_f16): poly_dq writes the matrix in fp16 (p[0] -> p[1], a thread to each 16 values), and poly_gemm multiplies
// rows by it with the whole K in one matmul2d, both operands where they lie.
template<typename Block,int QK,void Deq(device const Block*,short,thread half4x4&)>
kernel void poly_dq(constant MmArgs& a [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    const uint per=uint(a.ni)/16,r=i/per,k=(i%per)*16;
    if(r>=uint(a.no)) return;
    half4x4 v;
    Deq(reinterpret_cast<device const Block*>(static_cast<device const uchar*>(a.p[0])+ulong(r)*a.row_bytes)+k/QK,
        short((k%QK)/16),v);
    device half4* dst=reinterpret_cast<device half4*>(static_cast<device half*>(a.p[1])+ulong(r)*a.ni+k);
    dst[0]=v[0];dst[1]=v[1];dst[2]=v[2];dst[3]=v[3];
}
struct GemmArgs { device void* p[3]; int m,n,k,pad; };   // A (m rows), B (n rows), Y (m rows of n floats); k values
template<typename TA,typename TB,int TM,int TN,int SG>
kernel void poly_gemm(constant GemmArgs& a [[buffer(0)]],uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device TA,dextents<int32_t,2>,tensor_inline> tA(static_cast<device TA*>(a.p[0]),dextents<int32_t,2>(a.k,a.m));
    tensor<device TB,dextents<int32_t,2>,tensor_inline> tB(static_cast<device TB*>(a.p[1]),dextents<int32_t,2>(a.k,a.n));
    tensor<device float,dextents<int32_t,2>,tensor_inline> tY(static_cast<device float*>(a.p[2]),
                                                              dextents<int32_t,2>(a.n,a.m));
    constexpr auto desc=matmul2d_descriptor(TM,TN,dynamic_length_v<int>,false,true,false);
    matmul2d<desc,execution_simdgroups<SG>> op;
    auto mA=tA.slice(0,int(tg.y)*TM);
    auto mB=tB.slice(0,int(tg.x)*TN);
    auto mY=tY.slice(int(tg.x)*TN,int(tg.y)*TM);   // rows and outputs past m and n are not written
    op.run(mA,mB,mY);
}
#define GEMM(TA,TB,TM,TN,SG) template [[host_name("poly_gemm_" #TA "_" #TB "_" #TM "_" #TN "_" #SG)]] kernel decltype(poly_gemm<TA,TB,TM,TN,SG>) poly_gemm<TA,TB,TM,TN,SG>;
#define GEMM_TILES(TA,TB) GEMM(TA,TB,16,32,1) GEMM(TA,TB,16,64,2) GEMM(TA,TB,64,32,2) GEMM(TA,TB,64,32,4) GEMM(TA,TB,64,64,4) GEMM(TA,TB,128,64,4)
GEMM_TILES(half,half)
GEMM_TILES(half,bfloat)
GEMM_TILES(bfloat,bfloat)
template [[host_name("poly_gemm_float_64_64_4")]] kernel decltype(poly_gemm<float,float,64,64,4>) poly_gemm<float,float,64,64,4>;
template [[host_name("poly_gemm_float_64_32_4")]] kernel decltype(poly_gemm<float,float,64,32,4>) poly_gemm<float,float,64,32,4>;

// Split-K Metal 4 MPP dense GEMM for under-saturated tall-K shapes: a.pad = ks >= 2, caller ensures a.k % (ks * 256) == 0.
template<typename TA, typename TB, int TM, int TN, int SG>
kernel void poly_gemm_sk(constant GemmArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int s = int(tg.z);
    const int ks = a.pad;
    const int k_chunk = a.k / ks;
    const int k0 = s * k_chunk;
    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n) return;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(static_cast<device TA*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device TB, dextents<int32_t, 2>, tensor_inline> tB(static_cast<device TB*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    device float* part = static_cast<device float*>(a.p[2]) + ulong(s) * ulong(a.m) * ulong(a.n);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tA.slice(k0, r0);
    auto mB0 = tB.slice(k0, f0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k = k0; k < k0 + k_chunk; k += 256) {
        auto mA = tA.slice(k, r0);
        auto mB = tB.slice(k, f0);
        op.run(mA, mB, acc);
    }
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const int r = r0 + int(ix[1]), f = f0 + int(ix[0]);
            if (r < a.m && f < a.n) part[ulong(r) * ulong(a.n) + ulong(f)] = acc[i];
        }
    }
}

kernel void poly_gemm_sk_reduce(constant GemmArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    const ulong tot = ulong(a.m) * ulong(a.n);
    const ulong idx = ulong(gid) * 4ul;
    if (idx >= tot) return;
    const int ks = a.pad;
    device const float* part = static_cast<device const float*>(a.p[0]);
    device float* y = static_cast<device float*>(a.p[1]);
    if ((tot & 3ul) == 0ul && idx + 4ul <= tot) {
        float4 sum = *reinterpret_cast<device const float4*>(part + idx);
        for (int s = 1; s < ks; ++s) {
            sum += *reinterpret_cast<device const float4*>(part + ulong(s) * tot + idx);
        }
        *reinterpret_cast<device packed_float4*>(y + idx) = packed_float4(sum);
    } else {
        const ulong end = min(idx + 4ul, tot);
        for (ulong i = idx; i < end; ++i) {
            float sum = part[i];
            for (int s = 1; s < ks; ++s) {
                sum += part[ulong(s) * tot + i];
            }
            y[i] = sum;
        }
    }
}
#define GEMM_SK(TA,TB,TM,TN,SG) template [[host_name("poly_gemm_" #TA "_" #TB "_sk_" #TM "_" #TN "_" #SG)]] kernel decltype(poly_gemm_sk<TA,TB,TM,TN,SG>) poly_gemm_sk<TA,TB,TM,TN,SG>;
GEMM_SK(half,half,64,64,4)
GEMM_SK(half,half,64,32,4)
GEMM_SK(half,bfloat,64,64,4)
GEMM_SK(half,bfloat,64,32,4)

// Opt-in Apple10 (M5+) Metal 4 dense INT8 prefill (STRATA_METAL_DENSE_I8=k256|row):
// decodes quantized weights and fp16 activations to int8 + fp32 scales (per-256 K-block or per-row) inside
// dq_store, then multiplies on the int8 -> int32 matrix units via matmul2d.
struct DqI8Args {
    device void* p[3];   // w_quant, w_i8, w_scales
    ulong row_bytes;
    int ni, no;
};
struct HalfToI8Args {
    device void* p[3];   // x_half, x_i8, x_scales
    int rows, cols;
};
struct GemmI8Args {
    device void* p[5];   // x_i8, w_i8, x_scales, w_scales, y_f32
    int m, n, k, pad;
};
struct GemmI8SplitKArgs {
    device void* p[6];   // x_i8, w_i8, x_scales, w_scales, y_f32, part_i32
    int m, n, k, sk;
};

template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void poly_dq_i8_k256(constant DqI8Args& a [[buffer(0)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg.x) * 16ul + ulong(tid >> 4);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;
    const uint sub = uint(tid & 15u);
    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid % ulong(ngrp));
    const uint k = (g << 8) + (sub << 4);
    float4x4 v;
    Deq(reinterpret_cast<device const Block*>(static_cast<device const uchar*>(a.p[0]) + row * a.row_bytes) + k / QK,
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
    const float scale = amax * (1.0f / 127.0f);
    if (sub == 0u) static_cast<device float*>(a.p[2])[gid] = scale;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint4*>(static_cast<device int8_t*>(a.p[1]) + gid * 256ul + ulong(sub) * 16ul) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void poly_dq_i8_row(constant DqI8Args& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.no)) return;
    threadgroup float s_max[8];
    device const uchar* w_row = static_cast<device const uchar*>(a.p[0]) + row * a.row_bytes;
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[1]) + row * ulong(a.ni);
    if (a.ni <= 4096) {
        const uint k = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k < uint(a.ni)) {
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
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k < uint(a.ni)) {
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
    for (uint k = uint(tid) * 16u; k < uint(a.ni); k += 4096u) {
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
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < uint(a.ni); k += 4096u) {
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

static inline uint q8_rescale_pack4(char4 c, float sc) {
    return as_type<uint>(char4(clamp(rint(float4(c) * sc), float4(-127.0f), float4(127.0f))));
}

kernel void poly_dq_i8_row_q8_0(constant DqI8Args& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.no)) return;
    threadgroup float s_max[8];
    device const block_q8_0* w_row = reinterpret_cast<device const block_q8_0*>(
        static_cast<device const uchar*>(a.p[0]) + row * a.row_bytes);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[1]) + row * ulong(a.ni);
    const uint nb = uint(a.ni >> 5);
    if (a.ni <= 4096) {
        const uint nhalf = uint(a.ni >> 4);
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
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (uint(tid) < nhalf) {
            float sc = d * inv;
            if (!isfinite(sc)) sc = 0.0f;
            *reinterpret_cast<device uint4*>(dst_row + uint(tid) * 16u) =
                uint4(q8_rescale_pack4(c0, sc), q8_rescale_pack4(c1, sc),
                      q8_rescale_pack4(c2, sc), q8_rescale_pack4(c3, sc));
        }
        return;
    }
    if (a.ni <= 8192) {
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
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (uint(tid) < nb) {
            float sc = d * inv;
            if (!isfinite(sc)) sc = 0.0f;
            device uint4* dst = reinterpret_cast<device uint4*>(dst_row + uint(tid) * 32u);
            dst[0] = uint4(q8_rescale_pack4(c0, sc), q8_rescale_pack4(c1, sc),
                           q8_rescale_pack4(c2, sc), q8_rescale_pack4(c3, sc));
            dst[1] = uint4(q8_rescale_pack4(c4, sc), q8_rescale_pack4(c5, sc),
                           q8_rescale_pack4(c6, sc), q8_rescale_pack4(c7, sc));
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
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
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
        dst[0] = uint4(q8_rescale_pack4(c0, sc), q8_rescale_pack4(c1, sc),
                       q8_rescale_pack4(c2, sc), q8_rescale_pack4(c3, sc));
        dst[1] = uint4(q8_rescale_pack4(c4, sc), q8_rescale_pack4(c5, sc),
                       q8_rescale_pack4(c6, sc), q8_rescale_pack4(c7, sc));
    }
}

kernel void poly_dq_i8_k256_q8_0_k8(constant DqI8Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
    const uint ngrp = uint(a.ni >> 8);
    const ulong gid = ulong(tg.x) * 16ul + ulong(tid >> 4);
    if (gid >= ulong(a.no) * ulong(ngrp)) return;
    const uint sub = uint(tid & 15u);
    const uint p = sub >> 2u;
    const uint q = sub & 3u;
    const ulong row = gid / ulong(ngrp);
    const uint g = uint(gid % ulong(ngrp));
    device const uint4* tile = reinterpret_cast<device const uint4*>(
        static_cast<device const uchar*>(a.p[0]) + row * a.row_bytes + ulong(g) * 272ul);
    const uint4 u = tile[sub];
    const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
    float d0 = float(dp.x);
    float d1 = float(dp.y);
    if (!isfinite(d0)) d0 = 0.0f;
    if (!isfinite(d1)) d1 = 0.0f;
    const char4 c0 = as_type<char4>(u.x);
    const char4 c1 = as_type<char4>(u.y);
    const char4 c2 = as_type<char4>(u.z);
    const char4 c3 = as_type<char4>(u.w);
    const short4 m0 = max(abs(short4(c0)), abs(short4(c1)));
    const int qm0 = int(max(max(m0[0], m0[1]), max(m0[2], m0[3])));
    const short4 m1 = max(abs(short4(c2)), abs(short4(c3)));
    const int qm1 = int(max(max(m1[0], m1[1]), max(m1[2], m1[3])));
    float amax = max(fabs(d0) * float(qm0), fabs(d1) * float(qm1));
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    const float scale = amax * (1.0f / 127.0f);
    if (sub == 0u) static_cast<device float*>(a.p[2])[gid] = scale;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    float sc0 = d0 * inv;
    float sc1 = d1 * inv;
    if (!isfinite(sc0)) sc0 = 0.0f;
    if (!isfinite(sc1)) sc1 = 0.0f;
    device uchar* dst = reinterpret_cast<device uchar*>(static_cast<device int8_t*>(a.p[1]) + gid * 256ul)
                      + ulong(2u * p) * 32ul + ulong(q) * 4ul;
    *reinterpret_cast<device uint*>(dst)        = q8_rescale_pack4(c0, sc0);
    *reinterpret_cast<device uint*>(dst + 16ul) = q8_rescale_pack4(c1, sc0);
    *reinterpret_cast<device uint*>(dst + 32ul) = q8_rescale_pack4(c2, sc1);
    *reinterpret_cast<device uint*>(dst + 48ul) = q8_rescale_pack4(c3, sc1);
}

kernel void poly_dq_i8_row_q8_0_k8(constant DqI8Args& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.no)) return;
    threadgroup float s_max[8];
    device const uchar* w_row = static_cast<device const uchar*>(a.p[0]) + row * a.row_bytes;
    device uchar* dst_row = reinterpret_cast<device uchar*>(static_cast<device int8_t*>(a.p[1]) + row * ulong(a.ni));
    const uint total_words = uint(a.ni >> 4);
    const uint stride = uint(nsg) * 32u;
    if (total_words <= stride) {
        float d0 = 0.0f, d1 = 0.0f;
        char4 c0 = char4(0), c1 = char4(0), c2 = char4(0), c3 = char4(0);
        uint sb = 0u, p = 0u, q = 0u;
        float amax = 0.0f;
        if (uint(tid) < total_words) {
            sb = uint(tid) >> 4u;
            const uint word = uint(tid) & 15u;
            p = word >> 2u;
            q = word & 3u;
            device const uint4* tile = reinterpret_cast<device const uint4*>(w_row + ulong(sb) * 272ul);
            const uint4 u = tile[word];
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
            d0 = float(dp.x);
            d1 = float(dp.y);
            if (!isfinite(d0)) d0 = 0.0f;
            if (!isfinite(d1)) d1 = 0.0f;
            c0 = as_type<char4>(u.x);
            c1 = as_type<char4>(u.y);
            c2 = as_type<char4>(u.z);
            c3 = as_type<char4>(u.w);
            const short4 m0 = max(abs(short4(c0)), abs(short4(c1)));
            const int qm0 = int(max(max(m0[0], m0[1]), max(m0[2], m0[3])));
            const short4 m1 = max(abs(short4(c2)), abs(short4(c3)));
            const int qm1 = int(max(max(m1[0], m1[1]), max(m1[2], m1[3])));
            amax = max(fabs(d0) * float(qm0), fabs(d1) * float(qm1));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (uint(tid) < total_words) {
            float sc0 = d0 * inv;
            float sc1 = d1 * inv;
            if (!isfinite(sc0)) sc0 = 0.0f;
            if (!isfinite(sc1)) sc1 = 0.0f;
            device uchar* dst = dst_row + (ulong(sb) << 8) + ulong(2u * p) * 32ul + ulong(q) * 4ul;
            *reinterpret_cast<device uint*>(dst)        = q8_rescale_pack4(c0, sc0);
            *reinterpret_cast<device uint*>(dst + 16ul) = q8_rescale_pack4(c1, sc0);
            *reinterpret_cast<device uint*>(dst + 32ul) = q8_rescale_pack4(c2, sc1);
            *reinterpret_cast<device uint*>(dst + 48ul) = q8_rescale_pack4(c3, sc1);
        }
        return;
    }
    float amax = 0.0f;
    for (uint i = uint(tid); i < total_words; i += stride) {
        const uint sb = i >> 4u;
        const uint word = i & 15u;
        const uint p = word >> 2u;
        device const uint4* tile = reinterpret_cast<device const uint4*>(w_row + ulong(sb) * 272ul);
        const uint4 u = tile[word];
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
        float d0 = float(dp.x);
        float d1 = float(dp.y);
        if (!isfinite(d0)) d0 = 0.0f;
        if (!isfinite(d1)) d1 = 0.0f;
        const char4 c0 = as_type<char4>(u.x);
        const char4 c1 = as_type<char4>(u.y);
        const char4 c2 = as_type<char4>(u.z);
        const char4 c3 = as_type<char4>(u.w);
        const short4 m0 = max(abs(short4(c0)), abs(short4(c1)));
        const int qm0 = int(max(max(m0[0], m0[1]), max(m0[2], m0[3])));
        const short4 m1 = max(abs(short4(c2)), abs(short4(c3)));
        const int qm1 = int(max(max(m1[0], m1[1]), max(m1[2], m1[3])));
        amax = max(amax, max(fabs(d0) * float(qm0), fabs(d1) * float(qm1)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint i = uint(tid); i < total_words; i += stride) {
        const uint sb = i >> 4u;
        const uint word = i & 15u;
        const uint p = word >> 2u;
        const uint q = word & 3u;
        device const uint4* tile = reinterpret_cast<device const uint4*>(w_row + ulong(sb) * 272ul);
        const uint4 u = tile[word];
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
        float d0 = float(dp.x);
        float d1 = float(dp.y);
        if (!isfinite(d0)) d0 = 0.0f;
        if (!isfinite(d1)) d1 = 0.0f;
        float sc0 = d0 * inv;
        float sc1 = d1 * inv;
        if (!isfinite(sc0)) sc0 = 0.0f;
        if (!isfinite(sc1)) sc1 = 0.0f;
        const char4 c0 = as_type<char4>(u.x);
        const char4 c1 = as_type<char4>(u.y);
        const char4 c2 = as_type<char4>(u.z);
        const char4 c3 = as_type<char4>(u.w);
        device uchar* dst = dst_row + (ulong(sb) << 8) + ulong(2u * p) * 32ul + ulong(q) * 4ul;
        *reinterpret_cast<device uint*>(dst)        = q8_rescale_pack4(c0, sc0);
        *reinterpret_cast<device uint*>(dst + 16ul) = q8_rescale_pack4(c1, sc0);
        *reinterpret_cast<device uint*>(dst + 32ul) = q8_rescale_pack4(c2, sc1);
        *reinterpret_cast<device uint*>(dst + 48ul) = q8_rescale_pack4(c3, sc1);
    }
}

kernel void poly_half_to_i8_k256(constant HalfToI8Args& a [[buffer(0)]],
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
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
    const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device uint4*>(static_cast<device int8_t*>(a.p[1]) + gid * 256ul + ulong(sub) * 16ul) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

kernel void poly_half_to_i8_row(constant HalfToI8Args& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(tg.x);
    if (row >= ulong(a.rows)) return;
    threadgroup float s_max[8];
    device const half* src_row = static_cast<device const half*>(a.p[0]) + row * ulong(a.cols);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[1]) + row * ulong(a.cols);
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
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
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
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.p[2])[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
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

template<int SGM, int SGN>
kernel void poly_gemm_i8_k256(constant GemmI8Args& a [[buffer(0)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32 * SGM;
    constexpr int TN = 32 * SGN;
    const int sgm = int(sg) / SGN;
    const int sgn = int(sg) % SGN;
    const int r0 = int(tg.y) * TM + sgm * 32;
    const int f0 = int(tg.x) * TN + sgn * 32;
    if (r0 >= a.m || f0 >= a.n) return;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    constexpr auto desc = matmul2d_descriptor(32, 32, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, r0);
    auto mB0 = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();
    device const float* As = static_cast<device const float*>(a.p[2]);
    device const float* Bs = static_cast<device const float*>(a.p[3]);
    device float* C = static_cast<device float*>(a.p[4]);
    const uint ngrp = uint(a.k >> 8);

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
        float acc[32];
        for (uint16_t i = 0; i < 32; ++i) acc[i] = 0.0f;
        for (int k0 = 0, g = 0; k0 < a.k; k0 += 256, ++g) {
            const float sa_l = (r0 + int(lane) < a.m) ? As[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            const float sw_l = (f0 + int(lane) < a.n) ? Bs[ulong(f0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            auto mA = tA.slice(k0, r0);
            auto mB = tB.slice(k0, f0);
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
            for (uint16_t i = 0; i < 32; ++i) {
                const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                acc[i] = fma(float(ci[i]), sa[mi] * sw[ni], acc[i]);
            }
        }
        for (uint16_t i = 0; i < 32; ++i) {
            const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
            const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
            const int r = r0 + int(m_idx[mi]);
            const int f = f0 + int(n_idx[ni]);
            if (r < a.m && f < a.n) C[ulong(r) * ulong(a.n) + ulong(f)] = acc[i];
        }
        return;
    }

    const uint16_t cap = ci.get_capacity();
    if (cap <= 32) {
        float acc[32];
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        for (int k0 = 0, g = 0; k0 < a.k; k0 += 256, ++g) {
            const float sa_l = (r0 + int(lane) < a.m) ? As[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            const float sw_l = (f0 + int(lane) < a.n) ? Bs[ulong(f0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            auto mA = tA.slice(k0, r0);
            auto mB = tB.slice(k0, f0);
            op.run(mA, mB, ci);
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = ci.is_valid_element(i);
                int ix0 = 0, ix1 = 0;
                if (valid) {
                    const auto ix = ci.get_multidimensional_index(i);
                    ix0 = int(ix[0]);
                    ix1 = int(ix[1]);
                }
                const float sa = simd_shuffle(sa_l, ushort(ix1));
                const float sw = simd_shuffle(sw_l, ushort(ix0));
                if (valid) acc[i] = fma(float(ci[i]), sa * sw, acc[i]);
            }
        }
        for (uint16_t i = 0; i < cap; ++i) {
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                const int r = r0 + int(ix[1]);
                const int f = f0 + int(ix[0]);
                if (r < a.m && f < a.n) C[ulong(r) * ulong(a.n) + ulong(f)] = acc[i];
            }
        }
    } else {
        for (int k0 = 0, g = 0; k0 < a.k; k0 += 256, ++g) {
            const float sa_l = (r0 + int(lane) < a.m) ? As[ulong(r0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            const float sw_l = (f0 + int(lane) < a.n) ? Bs[ulong(f0 + int(lane)) * ulong(ngrp) + ulong(g)] : 0.0f;
            auto mA = tA.slice(k0, r0);
            auto mB = tB.slice(k0, f0);
            op.run(mA, mB, ci);
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = ci.is_valid_element(i);
                int ix0 = 0, ix1 = 0;
                if (valid) {
                    const auto ix = ci.get_multidimensional_index(i);
                    ix0 = int(ix[0]);
                    ix1 = int(ix[1]);
                }
                const float sa = simd_shuffle(sa_l, ushort(ix1));
                const float sw = simd_shuffle(sw_l, ushort(ix0));
                if (valid) {
                    const int r = r0 + ix1;
                    const int f = f0 + ix0;
                    if (r < a.m && f < a.n) {
                        device float* dst = C + ulong(r) * ulong(a.n) + ulong(f);
                        *dst = (g == 0) ? (float(ci[i]) * (sa * sw)) : fma(float(ci[i]), sa * sw, *dst);
                    }
                }
            }
        }
    }
}

template<int TM, int TN, int SG>
kernel void poly_gemm_i8_row(constant GemmI8Args& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n) return;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);
    device const float* As = static_cast<device const float*>(a.p[2]);
    device const float* Bs = static_cast<device const float*>(a.p[3]);
    device float* C = static_cast<device float*>(a.p[4]);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int r = r0 + int(ix[1]);
            const int f = f0 + int(ix[0]);
            if (r < a.m && f < a.n) C[ulong(r) * ulong(a.n) + ulong(f)] = float(ci[i]) * (As[r] * Bs[f]);
        }
    }
}

template<int TM, int TN, int SG>
kernel void poly_gemm_i8_row_splitk(constant GemmI8SplitKArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]]) {
    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    const int sp = int(tg.z);
    if (r0 >= a.m || f0 >= a.n || sp >= a.sk) return;
    const int total_blocks = a.k >> 8;
    const int k_begin = ((total_blocks * sp) / a.sk) << 8;
    const int k_end = ((total_blocks * (sp + 1)) / a.sk) << 8;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]), dextents<int32_t, 2>(a.k, a.m));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]), dextents<int32_t, 2>(a.k, a.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tA.slice(0, r0);
    auto mB0 = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) ci[i] = 0;
    }
    for (int k0 = k_begin; k0 < k_end; k0 += 256) {
        auto mA = tA.slice(k0, r0);
        auto mB = tB.slice(k0, f0);
        op.run(mA, mB, ci);
    }
    device int32_t* part = static_cast<device int32_t*>(a.p[5]) + ulong(sp) * ulong(a.m) * ulong(a.n);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int r = r0 + int(ix[1]);
            const int f = f0 + int(ix[0]);
            if (r < a.m && f < a.n) part[ulong(r) * ulong(a.n) + ulong(f)] = ci[i];
        }
    }
}

kernel void poly_gemm_i8_splitk_reduce(constant GemmI8SplitKArgs& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    const int f = int(tg.x) * 64 + int(tid & 63u);
    const int r = int(tg.y) * 4 + int(tid >> 6u);
    if (r >= a.m || f >= a.n) return;
    const ulong off = ulong(r) * ulong(a.n) + ulong(f);
    const ulong plane = ulong(a.m) * ulong(a.n);
    device const int32_t* part = static_cast<device const int32_t*>(a.p[5]);
    int32_t acc = 0;
    for (int sp = 0; sp < a.sk; ++sp) {
        acc += part[ulong(sp) * plane + off];
    }
    device const float* As = static_cast<device const float*>(a.p[2]);
    device const float* Bs = static_cast<device const float*>(a.p[3]);
    static_cast<device float*>(a.p[4])[off] = float(acc) * (As[r] * Bs[f]);
}

template [[host_name("poly_gemm_i8_k256_64_64")]] kernel decltype(poly_gemm_i8_k256<2, 2>) poly_gemm_i8_k256<2, 2>;
template [[host_name("poly_gemm_i8_k256_128_32")]] kernel decltype(poly_gemm_i8_k256<4, 1>) poly_gemm_i8_k256<4, 1>;
template [[host_name("poly_gemm_i8_k256_32_128")]] kernel decltype(poly_gemm_i8_k256<1, 4>) poly_gemm_i8_k256<1, 4>;
template [[host_name("poly_gemm_i8_row_64_32_4")]] kernel decltype(poly_gemm_i8_row<64, 32, 4>) poly_gemm_i8_row<64, 32, 4>;
template [[host_name("poly_gemm_i8_row_64_64_4")]] kernel decltype(poly_gemm_i8_row<64, 64, 4>) poly_gemm_i8_row<64, 64, 4>;
template [[host_name("poly_gemm_i8_row_128_64_4")]] kernel decltype(poly_gemm_i8_row<128, 64, 4>) poly_gemm_i8_row<128, 64, 4>;
template [[host_name("poly_gemm_i8_row_splitk_64_64_4")]] kernel decltype(poly_gemm_i8_row_splitk<64, 64, 4>) poly_gemm_i8_row_splitk<64, 64, 4>;
template [[host_name("poly_gemm_i8_row_splitk_128_64_4")]] kernel decltype(poly_gemm_i8_row_splitk<128, 64, 4>) poly_gemm_i8_row_splitk<128, 64, 4>;

// poly_mm_<type>_<TM>_<TN>_<TK>_<SG>: TM rows of a matrix, TN outputs, TK values a step, SG SIMD groups.  Every type
// has the default tile (64,64,64,4), its 32-row forms (32,64,64,4 and low-register 32,64,64,2), and smaller TK=32 /
// TM=16 non-indexed tiles; the indexed path instantiates (64,64,64,4), (32,64,64,4), (32,64,64,2), and (16,64,64,2),
// and MM_TRY adds (128,64,64,4) for the supported LUT types.
#define MM_(name,QK,TM,TN,TK,SG) template [[host_name("poly_mm_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_mm<block_##name,QK,dequantize_##name<half4x4>,TM,TN,TK,SG,false>) poly_mm<block_##name,QK,dequantize_##name<half4x4>,TM,TN,TK,SG,false>;
#define MM_IDX_(name,QK,TM,TN,TK,SG) template [[host_name("poly_mm_idx_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_mm<block_##name,QK,dequantize_##name<half4x4>,TM,TN,TK,SG,true>) poly_mm<block_##name,QK,dequantize_##name<half4x4>,TM,TN,TK,SG,true>;
#define MM_BASE(name,QK) MM_(name,QK,64,64,64,4) MM_(name,QK,32,64,64,4) MM_(name,QK,32,64,64,2) MM_(name,QK,64,64,32,4) MM_(name,QK,32,64,32,2) MM_(name,QK,16,64,64,2) MM_(name,QK,16,32,64,2) MM_(name,QK,16,64,32,2) MM_IDX_(name,QK,64,64,64,4) MM_IDX_(name,QK,32,64,64,4) MM_IDX_(name,QK,32,64,64,2) MM_IDX_(name,QK,16,64,64,2) template [[host_name("poly_dq_" #name)]] kernel decltype(poly_dq<block_##name,QK,dequantize_##name<half4x4>>) poly_dq<block_##name,QK,dequantize_##name<half4x4>>; template [[host_name("poly_dq_i8_k256_" #name)]] kernel decltype(poly_dq_i8_k256<block_##name,QK,dequantize_##name<float4x4>>) poly_dq_i8_k256<block_##name,QK,dequantize_##name<float4x4>>;
#define MM(name,QK) MM_BASE(name,QK) template [[host_name("poly_dq_i8_row_" #name)]] kernel decltype(poly_dq_i8_row<block_##name,QK,dequantize_##name<float4x4>>) poly_dq_i8_row<block_##name,QK,dequantize_##name<float4x4>>;
#define MM_TRY(name,QK) MM_(name,QK,128,64,64,4)
MM(q4_0,32) MM(q4_1,32) MM(q5_0,32) MM(q5_1,32) MM_BASE(q8_0,32) MM(q2_0,64) MM(mxfp4,32) MM(nvfp4,64)
MM(q2_K,256) MM(q3_K,256) MM(q4_K,256) MM(q5_K,256) MM(q6_K,256)
MM(iq2_xxs,256) MM(iq2_xs,256) MM(iq3_xxs,256) MM(iq1_s,256) MM(iq4_nl,32)
MM(iq3_s,256) MM(iq2_s,256) MM(iq4_xs,256) MM(iq1_m,256)
MM_TRY(iq3_xxs,256) MM_TRY(iq4_xs,256) MM_TRY(iq2_xs,256)
