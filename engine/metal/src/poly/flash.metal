// attend_batch(): a prompt batch's attention on Metal 4's matmul2d (D=64/128 and D=256 fallback).
// Pure Metal 3 simdgroup_matrix FlashAttention kernels live in flash_mma.metal so they compile on macOS 14/15 too.
// Loads K and V directly from fp16 or q8_0 caches (with ring wrapping) into a reused threadgroup tile.  Zero kv16 copy.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Args {   // attention.metal's
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};
constant constexpr int QB=16,KC=32;

template<int D,bool IS_Q8>
inline void load_kv_tile(device const void* raw,device const void* codes,device const void* scales,
                         threadgroup half* kv,long c0,int nc,int nkv,int kh,int ring,uint tid,int nth) {
    constexpr int D4=D/4;
    for(int it=int(tid);it<KC*D4;it+=nth) {
        const int c=it/D4,d=(it%D4)*4;
        threadgroup half4* dst=reinterpret_cast<threadgroup half4*>(kv+it*4);
        if(c>=nc) { *dst=half4(0.0h); continue; }
        const long pos_k=c0+long(c);
        const long cell=ring>0?pos_k%ring:pos_k;
        const ulong at=(ulong(cell)*nkv+kh)*D+d;
        if(IS_Q8) {
            const float sc=float(static_cast<device const half*>(scales)[at>>5]);
            const char4 q4=*reinterpret_cast<device const char4*>(static_cast<device const char*>(codes)+at);
            *dst=half4(float4(q4)*sc);
        } else {
            *dst=*reinterpret_cast<device const half4*>(static_cast<device const half*>(raw)+at);
        }
    }
}

template<int D,int G,bool IS_Q8>
kernel void poly_flash_g(constant Args& a [[buffer(0)]],uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH=G*32;
    constexpr int RAW_BYTES=(KC*D*2)>(G*QB*KC*4)?(KC*D*2):(G*QB*KC*4);
    threadgroup half qs[G*QB*D];
    threadgroup uint32_t raw[RAW_BYTES/4];
    threadgroup half p[G*QB*KC];
    threadgroup float fac[G*QB],lsum[G*QB],mrun[G*QB];
    threadgroup half* kv=reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp=reinterpret_cast<threadgroup float*>(raw);

    const int per=a.heads/a.kv,n_gqa=(per+G-1)/G;
    const int kh=int(tg.x)/n_gqa,gt=int(tg.x)%n_gqa,hp0=gt*G,nh_tile=min(G,per-hp0);
    const int t0=int(tg.y)*QB,n=min(QB,a.rows-t0);
    const bool active_sg=int(sg)<nh_tile;
    const int h_sg=kh*per+hp0+int(sg);
    const long start=a.pos,last=a.whole?start+a.rows-1:start+t0+n-1;
    const long first=a.window>0?max(0L,start+t0-a.window+1):0;

    device const float* q=static_cast<device const float*>(a.p[0]);
    for(int i=int(tid);i<G*QB*D;i+=NTH) {
        const int g_loc=i/(QB*D),rem=i%(QB*D),r=rem/D,d=rem%D;
        qs[i]=(g_loc<nh_tile && r<n)?half(q[(ulong(t0+r)*a.heads+(kh*per+hp0+g_loc))*D+d]):half(0.0h);
    }
    for(int i=int(tid);i<G*QB;i+=NTH) { mrun[i]=-INFINITY;lsum[i]=0.0f;fac[i]=0.0f; }

    constexpr auto dS=matmul2d_descriptor(QB,KC,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO=matmul2d_descriptor(QB,64,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS,execution_simdgroup> opS;
    matmul2d<dO,execution_simdgroup> opO;

    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tQ_sg(qs+int(sg)*QB*D,dextents<int32_t,2>(D,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tP_sg(p+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tKV(kv,dextents<int32_t,2>(D,KC));

    auto tPh=tP_sg.template slice<32,QB>(0,0);
    auto rv0=tKV.template slice<64,32>(0,0);
    using PType=__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType=__tensor_ops_detail::__remove_addrspace_t<decltype(rv0)>;
    auto acc=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot0=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot1=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot2=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot3=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    for(uint16_t i=0;i<tot0.get_capacity();++i) if(tot0.is_valid_element(i)) tot0[i]=0.0f;
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i) if(tot1.is_valid_element(i)) tot1[i]=0.0f;
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i) if(tot2.is_valid_element(i)) tot2[i]=0.0f;
        for(uint16_t i=0;i<tot3.get_capacity();++i) if(tot3.is_valid_element(i)) tot3[i]=0.0f;
    }

    auto tA0=tQ_sg.template slice<32,QB>(0,0);
    auto tB0=tKV.template slice<32,KC>(0,0);
    using AType=__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
    using KType=__tensor_ops_detail::__remove_addrspace_t<decltype(tB0)>;
    auto s=opS.template get_destination_cooperative_tensor<AType,KType,float>();

    constexpr int TPR=32/QB,KPT=KC/TPR;
    const int r=int(lane)/TPR,j=int(lane)%TPR,k1=j*KPT;
    const long own=start+t0+r,lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(long c0=first;c0<=last;c0+=KC) {
        const int nc=int(min(long(KC),last-c0+1));
        load_kv_tile<D,IS_Q8>(a.p[1],a.p[5],a.p[6],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            for(uint16_t i=0;i<s.get_capacity();++i) if(s.is_valid_element(i)) s[i]=0.0f;
            for(int k0=0;k0<D;k0+=32) {
                auto tA=tQ_sg.template slice<32,QB>(k0,0);
                auto tB=tKV.template slice<32,KC>(k0,0);
                opS.run(tA,tB,s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> tS(sp+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
            s.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sg_off=int(sg)*QB,sp_base=int(sg)*QB*KC+r*KC;
            int c1=0,c2=0;
            float m0=0.0f,m=0.0f;
            if(r<n) {
                c1=int(clamp(lo-c0,0L,long(nc)));c2=int(clamp(hi-c0+1,0L,long(nc)));
                m0=mrun[sg_off+r];m=m0;
                float vreg[KPT];
                for(int c=max(c1,k1);c<min(c2,k1+KPT);++c) {
                    const float v=sp[sp_base+c]*a.scale;
                    vreg[c-k1]=v;
                    m=max(m,v);
                }
                m=max(m,simd_shuffle_xor(m,1));
                for(int c=k1;c<k1+KPT;++c) {
                    const float e=c>=c1 && c<c2?exp(vreg[c-k1]-m):0.0f;
                    sp[sp_base+c]=e;
                    p[sp_base+c]=half(e);
                }
            } else {
                for(int c=k1;c<k1+KPT;++c) p[sp_base+c]=half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(j==0) {
                if(r<n) {
                    const float f=m==-INFINITY?1.0f:exp(m0-m);
                    float l=lsum[sg_off+r]*f;
                    for(int c=c1;c<c2;++c) l+=sp[sp_base+c];
                    mrun[sg_off+r]=m;lsum[sg_off+r]=l;fac[sg_off+r]=f;
                } else fac[sg_off+r]=0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_kv_tile<D,IS_Q8>(a.p[2],a.p[7],a.p[8],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            const int sg_off=int(sg)*QB;
            for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
            auto rv_0=tKV.template slice<64,32>(0,0);
            opO.run(tPh,rv_0,acc);
            for(uint16_t i=0;i<acc.get_capacity();++i)
                if(acc.is_valid_element(i)) tot0[i]=fma(tot0[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            if(D>=128) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_1=tKV.template slice<64,32>(64,0);
                opO.run(tPh,rv_1,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot1[i]=fma(tot1[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
            if(D>=256) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_2=tKV.template slice<64,32>(128,0);
                opO.run(tPh,rv_2,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot2[i]=fma(tot2[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_3=tKV.template slice<64,32>(192,0);
                opO.run(tPh,rv_3,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot3[i]=fma(tot3[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if(!active_sg) return;
    device float* out=static_cast<device float*>(a.p[3]);
    const int sg_off=int(sg)*QB;
    for(uint16_t i=0;i<tot0.get_capacity();++i)
        if(tot0.is_valid_element(i)) {
            const auto ix=tot0.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) {
                const float ls=lsum[sg_off+rr];
                out[(ulong(t0+rr)*a.heads+h_sg)*D+ix[0]]=ls>0.0f?tot0[i]/ls:0.0f;
            }
        }
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i)
        if(tot1.is_valid_element(i)) {
            const auto ix=tot1.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) {
                const float ls=lsum[sg_off+rr];
                out[(ulong(t0+rr)*a.heads+h_sg)*D+64+ix[0]]=ls>0.0f?tot1[i]/ls:0.0f;
            }
        }
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i)
            if(tot2.is_valid_element(i)) {
                const auto ix=tot2.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) {
                    const float ls=lsum[sg_off+rr];
                    out[(ulong(t0+rr)*a.heads+h_sg)*D+128+ix[0]]=ls>0.0f?tot2[i]/ls:0.0f;
                }
            }
        for(uint16_t i=0;i<tot3.get_capacity();++i)
            if(tot3.is_valid_element(i)) {
                const auto ix=tot3.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) {
                    const float ls=lsum[sg_off+rr];
                    out[(ulong(t0+rr)*a.heads+h_sg)*D+192+ix[0]]=ls>0.0f?tot3[i]/ls:0.0f;
                }
            }
    }
    if(a.p[10] && int(lane)<n) {
        const int rr=int(lane);
        const float ls=lsum[sg_off+rr];
        device float* ml=static_cast<device float*>(a.p[10])+2*(ulong(t0+rr)*a.heads+ulong(h_sg));
        ml[0]=ls>0.0f?mrun[sg_off+rr]:-INFINITY;
        ml[1]=ls;
    }
}

#define PFLASH(D,G,Q8) template [[host_name("poly_flash_g_" #D "_" #G "_" #Q8)]] kernel decltype(poly_flash_g<D,G,bool(Q8)>) poly_flash_g<D,G,bool(Q8)>;
#define PFLASH_D(D,G) PFLASH(D,G,0) PFLASH(D,G,1)
PFLASH_D(64,1) PFLASH_D(64,2) PFLASH_D(64,3) PFLASH_D(64,4)
PFLASH_D(128,1) PFLASH_D(128,2) PFLASH_D(128,3) PFLASH_D(128,4)
PFLASH_D(256,1)

// Fast dim == 256 Metal 4 matmul2d flash attention using execution_simdgroups<SG_T> with GQA-packed Q
// ([kv, rows * per, 256] FP16). Full K=256 score GEMM and split 2x128 output GEMMs in FP32 accumulators,
// 16-byte coalesced KV loads, bank-conflict-free parallel online softmax with fast::exp2.

kernel void poly_flash_pack_q_256(constant Args& a [[buffer(0)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong vec_id = ulong(tg) * 4ul + ulong(sg);
    const ulong total = ulong(a.rows) * ulong(a.heads);
    if (vec_id >= total) return;
    const ulong t = vec_id / ulong(a.heads);
    const ulong h = vec_id % ulong(a.heads);
    const ulong per = ulong(a.heads / a.kv);
    const ulong kh = h / per;
    const ulong h_loc = h % per;
    const ulong dst_row = kh * (ulong(a.rows) * per) + t * per + h_loc;
    device const float4* src = reinterpret_cast<device const float4*>(
        static_cast<device const float*>(a.p[0]) + vec_id * 256ul);
    device half4* dst = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.p[9]) + dst_row * 256ul);
    dst[lane] = half4(src[lane]);
    dst[lane + 32u] = half4(src[lane + 32u]);
}

template<int KC_T, int NTH, bool IS_Q8>
inline void load_kv_tile_256(device const void* raw, device const void* codes, device const void* scales,
                             threadgroup half* kv, long c0, int nc, int nkv, int kh, int ring, uint tid) {
    if (IS_Q8) {
        device const char* cptr = static_cast<device const char*>(codes);
        device const half* sptr = static_cast<device const half*>(scales);
        for (int it = int(tid); it < KC_T * 16; it += NTH) {
            const int c = it >> 4;
            const int d = (it & 15) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv + (c << 8) + d);
            if (c >= nc) {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
                continue;
            }
            const long pos_k = c0 + long(c);
            const long cell = ring > 0 ? (pos_k % long(ring)) : pos_k;
            const ulong at = (ulong(cell) * ulong(nkv) + ulong(kh)) * 256ul + ulong(d);
            const half hsc = sptr[at >> 5];
            const uint4 raw16 = *reinterpret_cast<device const uint4*>(cptr + at);
            dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
            dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
            dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
            dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
        }
    } else {
        device const half* hptr = static_cast<device const half*>(raw);
        for (int it = int(tid); it < KC_T * 32; it += NTH) {
            const int c = it >> 5;
            const int d = (it & 31) << 3;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(kv + (c << 8) + d);
            if (c >= nc) {
                *dst = uint4(0u);
                continue;
            }
            const long pos_k = c0 + long(c);
            const long cell = ring > 0 ? (pos_k % long(ring)) : pos_k;
            const ulong at = (ulong(cell) * ulong(nkv) + ulong(kh)) * 256ul + ulong(d);
            *dst = *reinterpret_cast<device const uint4*>(hptr + at);
        }
    }
}

template<int QB_T, int KC_T, int NTH>
inline void flash256_softmax_step(threadgroup const float* sp, threadgroup half* p,
                                  threadgroup float* fac, threadgroup uint* sg_changed,
                                  thread float& m_run, thread float& l_run,
                                  int n_q, long c0, int nc, long lo, long hi,
                                  bool full_block, float scale_log2,
                                  ushort tid, ushort sg, ushort lane) {
    constexpr int TPR = NTH / QB_T;
    constexpr int KPT = KC_T / TPR;
    static_assert(NTH % QB_T == 0, "NTH must be divisible by QB_T");
    static_assert(TPR >= 1 && TPR <= 32 && ((TPR & (TPR - 1)) == 0), "TPR must be a power of 2 <= 32");
    static_assert(KC_T % TPR == 0, "KC_T must be divisible by TPR");
    static_assert((KPT & (KPT - 1)) == 0, "KPT must be a power of 2");

    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const int sp_base = r * KC_T;

    bool changed = false;
    if (r < n_q) {
        if (full_block) {
            float m_blk = -INFINITY;
            for (int k = 0; k < KPT; ++k) {
                const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                const float v = sp[sp_base + c] * scale_log2;
                m_blk = max(m_blk, v);
            }
            if (TPR >= 2) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
            if (TPR >= 4) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            if (TPR >= 8) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 4));
            if (TPR >= 16) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 8));
            if (TPR >= 32) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 16));
            if (m_blk == -INFINITY) {
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    p[sp_base + c] = half(0.0h);
                }
                if (j == 0) fac[r] = 1.0f;
            } else {
                const float m_old = m_run;
                const float m_new = max(m_old, m_blk);
                const float f = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new));
                changed = (f != 1.0f);
                float l_part = 0.0f;
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    const float e = fast::exp2((sp[sp_base + c] * scale_log2) - m_new);
                    l_part += e;
                    p[sp_base + c] = half(e);
                }
                if (TPR >= 2) l_part += simd_shuffle_xor(l_part, 1);
                if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2);
                if (TPR >= 8) l_part += simd_shuffle_xor(l_part, 4);
                if (TPR >= 16) l_part += simd_shuffle_xor(l_part, 8);
                if (TPR >= 32) l_part += simd_shuffle_xor(l_part, 16);
                m_run = m_new;
                l_run = l_run * f + l_part;
                if (j == 0) fac[r] = f;
            }
        } else {
            const int c1 = int(clamp(lo - c0, 0L, long(nc)));
            const int c2 = int(clamp(hi - c0 + 1L, 0L, long(nc)));
            if (c1 >= c2) {
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    p[sp_base + c] = half(0.0h);
                }
                if (j == 0) fac[r] = 1.0f;
            } else {
                float m_blk = -INFINITY;
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    if (c >= c1 && c < c2) {
                        const float v = sp[sp_base + c] * scale_log2;
                        m_blk = max(m_blk, v);
                    }
                }
                if (TPR >= 2) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
                if (TPR >= 4) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
                if (TPR >= 8) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 4));
                if (TPR >= 16) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 8));
                if (TPR >= 32) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 16));
                if (m_blk == -INFINITY) {
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                        p[sp_base + c] = half(0.0h);
                    }
                    if (j == 0) fac[r] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_blk);
                    const float f = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new));
                    changed = (f != 1.0f);
                    float l_part = 0.0f;
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                        float e = 0.0f;
                        if (c >= c1 && c < c2) {
                            e = fast::exp2((sp[sp_base + c] * scale_log2) - m_new);
                            l_part += e;
                        }
                        p[sp_base + c] = half(e);
                    }
                    if (TPR >= 2) l_part += simd_shuffle_xor(l_part, 1);
                    if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2);
                    if (TPR >= 8) l_part += simd_shuffle_xor(l_part, 4);
                    if (TPR >= 16) l_part += simd_shuffle_xor(l_part, 8);
                    if (TPR >= 32) l_part += simd_shuffle_xor(l_part, 16);
                    m_run = m_new;
                    l_run = l_run * f + l_part;
                    if (j == 0) fac[r] = f;
                }
            }
        }
    } else {
        for (int k = 0; k < KPT; ++k) {
            const int c = (((k + r) & (KPT - 1)) * TPR) + j;
            p[sp_base + c] = half(0.0h);
        }
        if (j == 0) fac[r] = 0.0f;
    }
    const uint any_sg = simd_any(changed) ? 1u : 0u;
    if (lane == 0u) sg_changed[sg] = any_sg;
}

template<int QB_T, int KC_T, int SG_T, bool ALIAS_SP, bool IS_Q8>
kernel void poly_flash_256_devq(constant Args& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = SG_T * 32;
    constexpr int KV_BYTES = KC_T * 256 * 2;
    constexpr int SP_BYTES = QB_T * KC_T * 4;
    constexpr int RAW_BYTES = ALIAS_SP ? (KV_BYTES > SP_BYTES ? KV_BYTES : SP_BYTES) : KV_BYTES;
    constexpr int TGSM_BYTES = RAW_BYTES + (ALIAS_SP ? 16 : SP_BYTES) + (QB_T * KC_T * 2) + (3 * QB_T * 4) + (SG_T * 4);
    static_assert(TGSM_BYTES <= 30720, "poly_flash_256_devq TGSM must be <= 30 KiB");
    static_assert(RAW_BYTES % 16 == 0 && SP_BYTES % 16 == 0 && (QB_T * KC_T * 2) % 16 == 0, "TGSM 16-byte alignment");

    threadgroup uint4 raw[RAW_BYTES / 16];
    threadgroup uint4 sp_sep_raw[ALIAS_SP ? 1 : (SP_BYTES / 16)];
    threadgroup uint4 p_raw[(QB_T * KC_T) / 8];
    threadgroup float fac[QB_T], lsum[QB_T], mrun[QB_T];
    threadgroup uint sg_changed[SG_T];

    threadgroup half* kv = reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp = ALIAS_SP ? reinterpret_cast<threadgroup float*>(raw)
                                     : reinterpret_cast<threadgroup float*>(sp_sep_raw);
    threadgroup half* p = reinterpret_cast<threadgroup half*>(p_raw);

    const int per = a.heads / a.kv;
    const int kh = int(tg.y);
    const int M_tot = a.rows * per;
    const int n_qtiles = (M_tot + QB_T - 1) / QB_T;
    const int tb = n_qtiles - 1 - int(tg.x);
    const int r_base = tb * QB_T;
    const int n_q = min(QB_T, M_tot - r_base);
    if (n_q <= 0) return;

    const int t_first = r_base / per;
    const int t_last = (r_base + n_q - 1) / per;
    const long first_tg = (a.window > 0) ? max(0L, a.pos + long(t_first) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t_last));
    const long lo_max = (a.window > 0) ? max(0L, a.pos + long(t_last) - long(a.window) + 1L) : 0L;
    const long hi_min = a.whole ? last_tg : (a.pos + long(t_first));

    constexpr int TPR = NTH / QB_T;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const int g_r = r_base + r;
    const int t_idx = g_r / per;
    const long own = a.pos + long(t_idx);
    const long lo = (a.window > 0) ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (a.pos + long(a.rows) - 1L) : own;
    const float scale_log2 = a.scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_kv(
        static_cast<device half*>(a.p[9]) + ulong(kh) * ulong(M_tot) * 256ul,
        dextents<int32_t, 2>(256, M_tot));
    auto mQ = tQ_kv.slice(0, r_base);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(kv, dextents<int32_t, 2>(256, KC_T));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_T, QB_T));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp, dextents<int32_t, 2>(KC_T, QB_T));

    auto tV0 = tKV.template slice<128, KC_T>(0, 0);
    auto tV1 = tKV.template slice<128, KC_T>(128, 0);

    constexpr auto dS = matmul2d_descriptor(QB_T, KC_T, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(QB_T, 128, KC_T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<SG_T>> opS;
    matmul2d<dO, execution_simdgroups<SG_T>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
        if (tot0.is_valid_element(i)) tot0[i] = 0.0f;
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
        if (tot1.is_valid_element(i)) tot1[i] = 0.0f;

    for (long c0 = first_tg; c0 <= last_tg; c0 += long(KC_T)) {
        const int nc = int(min(long(KC_T), last_tg - c0 + 1L));
        const bool full_block = (nc == KC_T) && (c0 >= lo_max) && (c0 + long(KC_T) - 1L <= hi_min);

        load_kv_tile_256<KC_T, NTH, IS_Q8>(a.p[1], a.p[5], a.p[6], kv, c0, nc, a.kv, kh, a.ring, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ALIAS_SP) {
            {
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(mQ, tKV, s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            flash256_softmax_step<QB_T, KC_T, NTH>(sp, p, fac, sg_changed, m_run, l_run,
                                                   n_q, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_kv_tile_256<KC_T, NTH, IS_Q8>(a.p[2], a.p[7], a.p[8], kv, c0, nc, a.kv, kh, a.ring, tid);
            if (c0 > first_tg) {
                uint any_changed = 0u;
#pragma clang loop unroll(full)
                for (int sgi = 0; sgi < SG_T; ++sgi) any_changed |= sg_changed[sgi];
                if (any_changed != 0u) {
                    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
                        if (tot0.is_valid_element(i))
                            tot0[i] *= fac[tot0.get_multidimensional_index(i)[1]];
                    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
                        if (tot1.is_valid_element(i))
                            tot1[i] *= fac[tot1.get_multidimensional_index(i)[1]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            {
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(mQ, tKV, s);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_kv_tile_256<KC_T, NTH, IS_Q8>(a.p[2], a.p[7], a.p[8], kv, c0, nc, a.kv, kh, a.ring, tid);
            flash256_softmax_step<QB_T, KC_T, NTH>(sp, p, fac, sg_changed, m_run, l_run,
                                                   n_q, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c0 > first_tg) {
                uint any_changed = 0u;
#pragma clang loop unroll(full)
                for (int sgi = 0; sgi < SG_T; ++sgi) any_changed |= sg_changed[sgi];
                if (any_changed != 0u) {
                    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
                        if (tot0.is_valid_element(i))
                            tot0[i] *= fac[tot0.get_multidimensional_index(i)[1]];
                    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
                        if (tot1.is_valid_element(i))
                            tot1[i] *= fac[tot1.get_multidimensional_index(i)[1]];
                }
            }
        }

        opO.run(tP, tV0, tot0);
        opO.run(tP, tV1, tot1);
        if (c0 + long(KC_T) <= last_tg)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j == 0) {
        mrun[r] = m_run;
        lsum[r] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot0[i] / ls) : 0.0f;
            }
        }
    }
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i) {
        if (tot1.is_valid_element(i)) {
            const auto ix = tot1.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + 128ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot1[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10]) {
        for (int rr = int(tid); rr < n_q; rr += NTH) {
            const int gr = r_base + rr;
            const int ti = gr / per;
            const int h = kh * per + (gr % per);
            const float ls = lsum[rr];
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (ulong(ti) * ulong(a.heads) + ulong(h));
            ml[0] = (ls > 0.0f) ? (mrun[rr] * 0.6931471805599453f) : -INFINITY;
            ml[1] = ls;
        }
    }
}

#define PFLASH256_DEVQ(QB_T,KC_T,SG_T,AL,TAG,Q8) template [[host_name("poly_flash_256_" TAG "_" #Q8)]] kernel decltype(poly_flash_256_devq<QB_T,KC_T,SG_T,AL,bool(Q8)>) poly_flash_256_devq<QB_T,KC_T,SG_T,AL,bool(Q8)>;
PFLASH256_DEVQ(32,32,4,false,"32x32_sg4",0)
PFLASH256_DEVQ(32,32,4,false,"32x32_sg4",1)
PFLASH256_DEVQ(32,32,4,true,"32x32a_sg4",0)
PFLASH256_DEVQ(32,32,4,true,"32x32a_sg4",1)
PFLASH256_DEVQ(64,32,4,false,"64x32_sg4",0)
PFLASH256_DEVQ(64,32,4,false,"64x32_sg4",1)
PFLASH256_DEVQ(64,32,4,true,"64x32a_sg4",0)
PFLASH256_DEVQ(64,32,4,true,"64x32a_sg4",1)
PFLASH256_DEVQ(64,32,8,false,"64x32_sg8",0)
PFLASH256_DEVQ(64,32,8,false,"64x32_sg8",1)
PFLASH256_DEVQ(64,32,8,true,"64x32a_sg8",0)
PFLASH256_DEVQ(64,32,8,true,"64x32a_sg8",1)

// V2 dim == 256 Metal 4 matmul2d flash attention for FP16 caches with ring == 0:
// reads K and V directly from device half tensors (dextents(kv * 256, k_height)) via hardware tensor DMA
// with zero KV TGSM copy, zero KV copy barriers, and automatic out-of-bounds zero padding.

template<int QB_T, int KC_T, int SG_T>
kernel void poly_flash_256_devkv(constant Args& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = SG_T * 32;
    constexpr int SP_BYTES = QB_T * KC_T * 4;
    constexpr int P_BYTES = QB_T * KC_T * 2;
    constexpr int TGSM_BYTES = SP_BYTES + P_BYTES + (3 * QB_T * 4) + (SG_T * 4);
    static_assert(TGSM_BYTES <= 30720, "poly_flash_256_devkv TGSM must be <= 30 KiB");
    static_assert(SP_BYTES % 16 == 0 && P_BYTES % 16 == 0, "TGSM 16-byte alignment");

    threadgroup uint4 sp_raw[SP_BYTES / 16];
    threadgroup uint4 p_raw[P_BYTES / 16];
    threadgroup float fac[QB_T], lsum[QB_T], mrun[QB_T];
    threadgroup uint sg_changed[SG_T];

    threadgroup float* sp = reinterpret_cast<threadgroup float*>(sp_raw);
    threadgroup half* p = reinterpret_cast<threadgroup half*>(p_raw);

    const int per = a.heads / a.kv;
    const int kh = int(tg.y);
    const int M_tot = a.rows * per;
    const int n_qtiles = (M_tot + QB_T - 1) / QB_T;
    const int tb = n_qtiles - 1 - int(tg.x);
    const int r_base = tb * QB_T;
    const int n_q = min(QB_T, M_tot - r_base);
    if (n_q <= 0) return;

    const int t_first = r_base / per;
    const int t_last = (r_base + n_q - 1) / per;
    const long first_tg = (a.window > 0) ? max(0L, a.pos + long(t_first) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t_last));
    const long lo_max = (a.window > 0) ? max(0L, a.pos + long(t_last) - long(a.window) + 1L) : 0L;
    const long hi_min = a.whole ? last_tg : (a.pos + long(t_first));

    constexpr int TPR = NTH / QB_T;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const int g_r = r_base + r;
    const int t_idx = g_r / per;
    const long own = a.pos + long(t_idx);
    const long lo = (a.window > 0) ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (a.pos + long(a.rows) - 1L) : own;
    const float scale_log2 = a.scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const int k_height = (last_tg >= first_tg) ? int(last_tg + 1L) : 1;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_kv(
        static_cast<device half*>(a.p[9]) + ulong(kh) * ulong(M_tot) * 256ul,
        dextents<int32_t, 2>(256, M_tot));
    auto mQ = tQ_kv.slice(0, r_base);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(a.kv * 256, k_height));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(
        static_cast<device half*>(a.p[2]), dextents<int32_t, 2>(a.kv * 256, k_height));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_T, QB_T));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp, dextents<int32_t, 2>(KC_T, QB_T));

    auto mK0 = tK.slice(0, 0);
    auto mV0 = tV.slice(0, 0);

    constexpr auto dS = matmul2d_descriptor(QB_T, KC_T, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(QB_T, 128, KC_T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<SG_T>> opS;
    matmul2d<dO, execution_simdgroups<SG_T>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(mK0)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(mV0)>;
    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
        if (tot0.is_valid_element(i)) tot0[i] = 0.0f;
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
        if (tot1.is_valid_element(i)) tot1[i] = 0.0f;

    if (last_tg >= first_tg) {
        for (long c0 = first_tg; c0 <= last_tg; c0 += long(KC_T)) {
            const int nc = int(min(long(KC_T), last_tg - c0 + 1L));
            const bool full_block = (nc == KC_T) && (c0 >= lo_max) && (c0 + long(KC_T) - 1L <= hi_min);

            {
                auto mK = tK.slice(kh * 256, int(c0));
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(mQ, mK, s);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            flash256_softmax_step<QB_T, KC_T, NTH>(sp, p, fac, sg_changed, m_run, l_run,
                                                   n_q, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c0 > first_tg) {
                uint any_changed = 0u;
#pragma clang loop unroll(full)
                for (int sgi = 0; sgi < SG_T; ++sgi) any_changed |= sg_changed[sgi];
                if (any_changed != 0u) {
                    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
                        if (tot0.is_valid_element(i))
                            tot0[i] *= fac[tot0.get_multidimensional_index(i)[1]];
                    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
                        if (tot1.is_valid_element(i))
                            tot1[i] *= fac[tot1.get_multidimensional_index(i)[1]];
                }
            }

            auto mV_0 = tV.slice(kh * 256, int(c0));
            auto mV_1 = tV.slice(kh * 256 + 128, int(c0));
            opO.run(tP, mV_0, tot0);
            opO.run(tP, mV_1, tot1);
            if (c0 + long(KC_T) <= last_tg)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (j == 0) {
        mrun[r] = m_run;
        lsum[r] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot0[i] / ls) : 0.0f;
            }
        }
    }
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i) {
        if (tot1.is_valid_element(i)) {
            const auto ix = tot1.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + 128ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot1[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10]) {
        for (int rr = int(tid); rr < n_q; rr += NTH) {
            const int gr = r_base + rr;
            const int ti = gr / per;
            const int h = kh * per + (gr % per);
            const float ls = lsum[rr];
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (ulong(ti) * ulong(a.heads) + ulong(h));
            ml[0] = (ls > 0.0f) ? (mrun[rr] * 0.6931471805599453f) : -INFINITY;
            ml[1] = ls;
        }
    }
}

template<int QB_T, int KC_T, int SG_T>
kernel void poly_flash_256_tgq_devkv(constant Args& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH = SG_T * 32;
    constexpr int QS_BYTES = QB_T * 256 * 2;
    constexpr int SP_BYTES = QB_T * KC_T * 4;
    constexpr int P_BYTES = QB_T * KC_T * 2;
    constexpr int TGSM_BYTES = QS_BYTES + SP_BYTES + P_BYTES + (3 * QB_T * 4) + (SG_T * 4);
    static_assert(TGSM_BYTES <= 30720, "poly_flash_256_tgq_devkv TGSM must be <= 30 KiB");
    static_assert(QS_BYTES % 16 == 0 && SP_BYTES % 16 == 0 && P_BYTES % 16 == 0, "TGSM 16-byte alignment");

    threadgroup uint4 qs_raw[QS_BYTES / 16];
    threadgroup uint4 sp_raw[SP_BYTES / 16];
    threadgroup uint4 p_raw[P_BYTES / 16];
    threadgroup float fac[QB_T], lsum[QB_T], mrun[QB_T];
    threadgroup uint sg_changed[SG_T];

    threadgroup half* qs = reinterpret_cast<threadgroup half*>(qs_raw);
    threadgroup float* sp = reinterpret_cast<threadgroup float*>(sp_raw);
    threadgroup half* p = reinterpret_cast<threadgroup half*>(p_raw);

    const int per = a.heads / a.kv;
    const int kh = int(tg.y);
    const int M_tot = a.rows * per;
    const int n_qtiles = (M_tot + QB_T - 1) / QB_T;
    const int tb = n_qtiles - 1 - int(tg.x);
    const int r_base = tb * QB_T;
    const int n_q = min(QB_T, M_tot - r_base);
    if (n_q <= 0) return;

    const int t_first = r_base / per;
    const int t_last = (r_base + n_q - 1) / per;
    const long first_tg = (a.window > 0) ? max(0L, a.pos + long(t_first) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t_last));
    const long lo_max = (a.window > 0) ? max(0L, a.pos + long(t_last) - long(a.window) + 1L) : 0L;
    const long hi_min = a.whole ? last_tg : (a.pos + long(t_first));

    if (last_tg >= first_tg) {
        device const float* q = static_cast<device const float*>(a.p[0]);
        for (int qr = int(sg); qr < QB_T; qr += SG_T) {
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(qs + qr * 256);
            if (qr < n_q) {
                const int gr = r_base + qr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                device const float4* src = reinterpret_cast<device const float4*>(
                    q + (ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul);
                dst[lane] = half4(src[lane]);
                dst[lane + 32u] = half4(src[lane + 32u]);
            } else {
                dst[lane] = half4(0.0h);
                dst[lane + 32u] = half4(0.0h);
            }
        }
    }

    constexpr int TPR = NTH / QB_T;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const int g_r = r_base + r;
    const int t_idx = g_r / per;
    const long own = a.pos + long(t_idx);
    const long lo = (a.window > 0) ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (a.pos + long(a.rows) - 1L) : own;
    const float scale_log2 = a.scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const int k_height = (last_tg >= first_tg) ? int(last_tg + 1L) : 1;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs, dextents<int32_t, 2>(256, QB_T));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(a.kv * 256, k_height));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(
        static_cast<device half*>(a.p[2]), dextents<int32_t, 2>(a.kv * 256, k_height));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_T, QB_T));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp, dextents<int32_t, 2>(KC_T, QB_T));

    auto mK0 = tK.slice(0, 0);
    auto mV0 = tV.slice(0, 0);

    constexpr auto dS = matmul2d_descriptor(QB_T, KC_T, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(QB_T, 128, KC_T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<SG_T>> opS;
    matmul2d<dO, execution_simdgroups<SG_T>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(mK0)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(mV0)>;
    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
        if (tot0.is_valid_element(i)) tot0[i] = 0.0f;
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
        if (tot1.is_valid_element(i)) tot1[i] = 0.0f;

    if (last_tg >= first_tg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long c0 = first_tg; c0 <= last_tg; c0 += long(KC_T)) {
            const int nc = int(min(long(KC_T), last_tg - c0 + 1L));
            const bool full_block = (nc == KC_T) && (c0 >= lo_max) && (c0 + long(KC_T) - 1L <= hi_min);

            {
                auto mK = tK.slice(kh * 256, int(c0));
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(tQ, mK, s);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            flash256_softmax_step<QB_T, KC_T, NTH>(sp, p, fac, sg_changed, m_run, l_run,
                                                   n_q, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c0 > first_tg) {
                uint any_changed = 0u;
#pragma clang loop unroll(full)
                for (int sgi = 0; sgi < SG_T; ++sgi) any_changed |= sg_changed[sgi];
                if (any_changed != 0u) {
                    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
                        if (tot0.is_valid_element(i))
                            tot0[i] *= fac[tot0.get_multidimensional_index(i)[1]];
                    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
                        if (tot1.is_valid_element(i))
                            tot1[i] *= fac[tot1.get_multidimensional_index(i)[1]];
                }
            }

            auto mV_0 = tV.slice(kh * 256, int(c0));
            auto mV_1 = tV.slice(kh * 256 + 128, int(c0));
            opO.run(tP, mV_0, tot0);
            opO.run(tP, mV_1, tot1);
            if (c0 + long(KC_T) <= last_tg)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (j == 0) {
        mrun[r] = m_run;
        lsum[r] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot0[i] / ls) : 0.0f;
            }
        }
    }
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i) {
        if (tot1.is_valid_element(i)) {
            const auto ix = tot1.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n_q) {
                const int gr = r_base + rr;
                const int ti = gr / per;
                const int h = kh * per + (gr % per);
                const float ls = lsum[rr];
                out[(ulong(ti) * ulong(a.heads) + ulong(h)) * 256ul + 128ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot1[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10]) {
        for (int rr = int(tid); rr < n_q; rr += NTH) {
            const int gr = r_base + rr;
            const int ti = gr / per;
            const int h = kh * per + (gr % per);
            const float ls = lsum[rr];
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (ulong(ti) * ulong(a.heads) + ulong(h));
            ml[0] = (ls > 0.0f) ? (mrun[rr] * 0.6931471805599453f) : -INFINITY;
            ml[1] = ls;
        }
    }
}

#define PFLASH256_DEVKV(QB_T,KC_T,SG_T,TAG) template [[host_name("poly_flash_256_" TAG)]] kernel decltype(poly_flash_256_devkv<QB_T,KC_T,SG_T>) poly_flash_256_devkv<QB_T,KC_T,SG_T>;
#define PFLASH256_TGQ_DEVKV(QB_T,KC_T,SG_T,TAG) template [[host_name("poly_flash_256_" TAG)]] kernel decltype(poly_flash_256_tgq_devkv<QB_T,KC_T,SG_T>) poly_flash_256_tgq_devkv<QB_T,KC_T,SG_T>;
PFLASH256_DEVKV(32,32,4,"dkv_32x32_sg4")
PFLASH256_DEVKV(32,64,4,"dkv_32x64_sg4")
PFLASH256_DEVKV(32,64,8,"dkv_32x64_sg8")
PFLASH256_DEVKV(64,32,4,"dkv_64x32_sg4")
PFLASH256_DEVKV(64,64,4,"dkv_64x64_sg4")
PFLASH256_DEVKV(64,64,8,"dkv_64x64_sg8")
PFLASH256_TGQ_DEVKV(32,32,4,"tgq_32x32_sg4")
PFLASH256_TGQ_DEVKV(32,64,4,"tgq_32x64_sg4")
PFLASH256_TGQ_DEVKV(32,64,8,"tgq_32x64_sg8")

// Fast dim == 128 Metal 4 matmul2d flash attention using execution_simdgroups<4> (128 threads/TG, one query head
// per TG -> zero idle SIMD groups for any GQA ratio per). Full K=128 score GEMM and full N=128 output GEMM in
// single matmul2d runs, 16-byte coalesced KV loads, bank-conflict-free parallel online softmax with fast::exp2.

kernel void poly_flash_pack_q_128(constant Args& a [[buffer(0)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong vec_id = ulong(tg) * 4ul + ulong(sg);
    const ulong total = ulong(a.rows) * ulong(a.heads);
    if (vec_id >= total) return;
    const ulong t = vec_id / ulong(a.heads);
    const ulong h = vec_id % ulong(a.heads);
    device const float4* src = reinterpret_cast<device const float4*>(
        static_cast<device const float*>(a.p[0]) + vec_id * 128ul);
    device half4* dst = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.p[9]) + (h * ulong(a.rows) + t) * 128ul);
    dst[lane] = half4(src[lane]);
}

template<int KC_T, bool IS_Q8>
inline void load_kv_tile_128(device const void* raw, device const void* codes, device const void* scales,
                             threadgroup half* kv, long c0, int nc, int nkv, int kh, int ring, uint tid) {
    if (IS_Q8) {
        device const char* cptr = static_cast<device const char*>(codes);
        device const half* sptr = static_cast<device const half*>(scales);
        for (int it = int(tid); it < KC_T * 8; it += 128) {
            const int c = it >> 3;
            const int d = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv + (c << 7) + d);
            if (c >= nc) {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
                continue;
            }
            const long pos_k = c0 + long(c);
            const long cell = ring > 0 ? (pos_k % long(ring)) : pos_k;
            const ulong at = (ulong(cell) * ulong(nkv) + ulong(kh)) * 128ul + ulong(d);
            const half hsc = sptr[at >> 5];
            const uint4 raw16 = *reinterpret_cast<device const uint4*>(cptr + at);
            dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
            dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
            dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
            dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
        }
    } else {
        device const half* hptr = static_cast<device const half*>(raw);
        for (int it = int(tid); it < KC_T * 16; it += 128) {
            const int c = it >> 4;
            const int d = (it & 15) << 3;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(kv + (c << 7) + d);
            if (c >= nc) {
                *dst = uint4(0u);
                continue;
            }
            const long pos_k = c0 + long(c);
            const long cell = ring > 0 ? (pos_k % long(ring)) : pos_k;
            const ulong at = (ulong(cell) * ulong(nkv) + ulong(kh)) * 128ul + ulong(d);
            *dst = *reinterpret_cast<device const uint4*>(hptr + at);
        }
    }
}

template<int QB_T, int KC_T>
inline void flash128_softmax_step(threadgroup const float* sp, threadgroup half* p,
                                  threadgroup float* fac, threadgroup uint* sg_changed,
                                  thread float& m_run, thread float& l_run,
                                  int n, long c0, int nc, long lo, long hi,
                                  bool full_block, float scale_log2,
                                  ushort tid, ushort sg, ushort lane) {
    constexpr int TPR = 128 / QB_T;
    constexpr int KPT = KC_T / TPR;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const int sp_base = r * KC_T;

    bool changed = false;
    if (r < n) {
        if (full_block) {
            float m_blk = -INFINITY;
            for (int k = 0; k < KPT; ++k) {
                const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                const float v = sp[sp_base + c] * scale_log2;
                m_blk = max(m_blk, v);
            }
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
            if (TPR >= 4) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            if (m_blk == -INFINITY) {
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    p[sp_base + c] = half(0.0h);
                }
                if (j == 0) fac[r] = 1.0f;
            } else {
                const float m_old = m_run;
                const float m_new = max(m_old, m_blk);
                const float f = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new));
                changed = (f != 1.0f);
                float l_part = 0.0f;
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    const float e = fast::exp2((sp[sp_base + c] * scale_log2) - m_new);
                    l_part += e;
                    p[sp_base + c] = half(e);
                }
                l_part += simd_shuffle_xor(l_part, 1);
                if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2);
                m_run = m_new;
                l_run = l_run * f + l_part;
                if (j == 0) fac[r] = f;
            }
        } else {
            const int c1 = int(clamp(lo - c0, 0L, long(nc)));
            const int c2 = int(clamp(hi - c0 + 1L, 0L, long(nc)));
            if (c1 >= c2) {
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    p[sp_base + c] = half(0.0h);
                }
                if (j == 0) fac[r] = 1.0f;
            } else {
                float m_blk = -INFINITY;
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                    if (c >= c1 && c < c2) {
                        const float v = sp[sp_base + c] * scale_log2;
                        m_blk = max(m_blk, v);
                    }
                }
                m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
                if (TPR >= 4) m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
                if (m_blk == -INFINITY) {
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                        p[sp_base + c] = half(0.0h);
                    }
                    if (j == 0) fac[r] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_blk);
                    const float f = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new));
                    changed = (f != 1.0f);
                    float l_part = 0.0f;
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + r) & (KPT - 1)) * TPR) + j;
                        float e = 0.0f;
                        if (c >= c1 && c < c2) {
                            e = fast::exp2((sp[sp_base + c] * scale_log2) - m_new);
                            l_part += e;
                        }
                        p[sp_base + c] = half(e);
                    }
                    l_part += simd_shuffle_xor(l_part, 1);
                    if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2);
                    m_run = m_new;
                    l_run = l_run * f + l_part;
                    if (j == 0) fac[r] = f;
                }
            }
        }
    } else {
        for (int k = 0; k < KPT; ++k) {
            const int c = (((k + r) & (KPT - 1)) * TPR) + j;
            p[sp_base + c] = half(0.0h);
        }
        if (j == 0) fac[r] = 0.0f;
    }
    const uint any_sg = simd_any(changed) ? 1u : 0u;
    if (lane == 0u) sg_changed[sg] = any_sg;
}

template<int QB_T, int KC_T, bool ALIAS_SP, bool IS_Q8>
kernel void poly_flash_128_devq(constant Args& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KV_BYTES = KC_T * 128 * 2;
    constexpr int SP_BYTES = QB_T * KC_T * 4;
    constexpr int RAW_BYTES = ALIAS_SP ? (KV_BYTES > SP_BYTES ? KV_BYTES : SP_BYTES) : KV_BYTES;
    threadgroup uint4 raw[RAW_BYTES / 16];
    threadgroup uint4 sp_sep_raw[ALIAS_SP ? 1 : ((QB_T * KC_T) / 4)];
    threadgroup uint4 p_raw[(QB_T * KC_T) / 8];
    threadgroup float fac[QB_T], lsum[QB_T], mrun[QB_T];
    threadgroup uint sg_changed[4];

    threadgroup half* kv = reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp = ALIAS_SP ? reinterpret_cast<threadgroup float*>(raw)
                                     : reinterpret_cast<threadgroup float*>(sp_sep_raw);
    threadgroup half* p = reinterpret_cast<threadgroup half*>(p_raw);

    // Grid is {n_qtiles * per, kv, 1}: keep all query tiles/heads of one KV head resident in L2 before moving to
    // the next KV head, and reverse query-tile order so the longest causal tiles run first (zero tail imbalance).
    const int per = a.heads / a.kv;
    const int kh = int(tg.y);
    const int n_qtiles = (a.rows + QB_T - 1) / QB_T;
    const int raw_tb = int(tg.x) / per;
    const int h_loc = int(tg.x) % per;
    const int h = kh * per + h_loc;
    const int t0 = (n_qtiles - 1 - raw_tb) * QB_T;
    const int n = min(QB_T, a.rows - t0);
    const long start = a.pos;
    const long first = a.window > 0 ? max(0L, start + long(t0) - long(a.window) + 1L) : 0L;
    const long last = a.whole ? (start + long(a.rows) - 1L) : (start + long(t0 + n - 1));
    const long lo_max = a.window > 0 ? max(0L, start + long(t0 + n - 1) - long(a.window) + 1L) : 0L;
    const long hi_min = a.whole ? (start + long(a.rows) - 1L) : (start + long(t0));

    constexpr int TPR = 128 / QB_T;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const long own = start + long(t0 + r);
    const long lo = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const float scale_log2 = a.scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_head(
        static_cast<device half*>(a.p[9]) + ulong(h) * ulong(a.rows) * 128ul,
        dextents<int32_t, 2>(128, a.rows));
    auto mQ = tQ_head.slice(0, t0);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(kv, dextents<int32_t, 2>(128, KC_T));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_T, QB_T));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp, dextents<int32_t, 2>(KC_T, QB_T));

    constexpr auto dS = matmul2d_descriptor(QB_T, KC_T, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(QB_T, 128, KC_T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;

    for (long c0 = first; c0 <= last; c0 += long(KC_T)) {
        const int nc = int(min(long(KC_T), last - c0 + 1L));
        const bool full_block = (nc == KC_T) && (c0 >= lo_max) && (c0 + long(KC_T) - 1L <= hi_min);

        load_kv_tile_128<KC_T, IS_Q8>(a.p[1], a.p[5], a.p[6], kv, c0, nc, a.kv, kh, a.ring, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ALIAS_SP) {
            {
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(mQ, tKV, s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            flash128_softmax_step<QB_T, KC_T>(sp, p, fac, sg_changed, m_run, l_run,
                                              n, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_kv_tile_128<KC_T, IS_Q8>(a.p[2], a.p[7], a.p[8], kv, c0, nc, a.kv, kh, a.ring, tid);
            if (c0 > first && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
                for (uint16_t i = 0; i < tot.get_capacity(); ++i)
                    if (tot.is_valid_element(i))
                        tot[i] *= fac[tot.get_multidimensional_index(i)[1]];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            {
                auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
                opS.run(mQ, tKV, s);
                s.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            load_kv_tile_128<KC_T, IS_Q8>(a.p[2], a.p[7], a.p[8], kv, c0, nc, a.kv, kh, a.ring, tid);
            flash128_softmax_step<QB_T, KC_T>(sp, p, fac, sg_changed, m_run, l_run,
                                              n, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c0 > first && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
                for (uint16_t i = 0; i < tot.get_capacity(); ++i)
                    if (tot.is_valid_element(i))
                        tot[i] *= fac[tot.get_multidimensional_index(i)[1]];
            }
        }

        opO.run(tP, tKV, tot);
        if (c0 + long(KC_T) <= last)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j == 0) {
        mrun[r] = m_run;
        lsum[r] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n) {
                const float ls = lsum[rr];
                out[(ulong(t0 + rr) * ulong(a.heads) + ulong(h)) * 128ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10] && int(tid) < n) {
        const int rr = int(tid);
        const float ls = lsum[rr];
        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (ulong(t0 + rr) * ulong(a.heads) + ulong(h));
        ml[0] = (ls > 0.0f) ? (mrun[rr] * 0.6931471805599453f) : -INFINITY;
        ml[1] = ls;
    }
}

template<int QB_T, int KC_T, bool IS_Q8>
kernel void poly_flash_128_tgq(constant Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KV_BYTES = KC_T * 128 * 2;
    constexpr int SP_BYTES = QB_T * KC_T * 4;
    constexpr int RAW_BYTES = KV_BYTES > SP_BYTES ? KV_BYTES : SP_BYTES;
    threadgroup uint4 qs_raw[(QB_T * 128) / 8];
    threadgroup uint4 raw[RAW_BYTES / 16];
    threadgroup uint4 p_raw[(QB_T * KC_T) / 8];
    threadgroup float fac[QB_T], lsum[QB_T], mrun[QB_T];
    threadgroup uint sg_changed[4];

    threadgroup half* qs = reinterpret_cast<threadgroup half*>(qs_raw);
    threadgroup half* kv = reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp = reinterpret_cast<threadgroup float*>(raw);
    threadgroup half* p = reinterpret_cast<threadgroup half*>(p_raw);

    const int per = a.heads / a.kv;
    const int kh = int(tg.y);
    const int n_qtiles = (a.rows + QB_T - 1) / QB_T;
    const int raw_tb = int(tg.x) / per;
    const int h_loc = int(tg.x) % per;
    const int h = kh * per + h_loc;
    const int t0 = (n_qtiles - 1 - raw_tb) * QB_T;
    const int n = min(QB_T, a.rows - t0);
    const long start = a.pos;
    const long first = a.window > 0 ? max(0L, start + long(t0) - long(a.window) + 1L) : 0L;
    const long last = a.whole ? (start + long(a.rows) - 1L) : (start + long(t0 + n - 1));
    const long lo_max = a.window > 0 ? max(0L, start + long(t0 + n - 1) - long(a.window) + 1L) : 0L;
    const long hi_min = a.whole ? (start + long(a.rows) - 1L) : (start + long(t0));

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int qr = int(sg); qr < QB_T; qr += 4) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(qs + qr * 128 + int(lane) * 4);
        if (qr < n) {
            const float4 qv = *reinterpret_cast<device const float4*>(
                q + (ulong(t0 + qr) * ulong(a.heads) + ulong(h)) * 128ul + ulong(lane) * 4ul);
            *dst = half4(qv);
        } else {
            *dst = half4(0.0h);
        }
    }

    constexpr int TPR = 128 / QB_T;
    const int r = int(tid) / TPR;
    const int j = int(tid) % TPR;
    const long own = start + long(t0 + r);
    const long lo = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    const long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const float scale_log2 = a.scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs, dextents<int32_t, 2>(128, QB_T));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(kv, dextents<int32_t, 2>(128, KC_T));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_T, QB_T));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp, dextents<int32_t, 2>(KC_T, QB_T));

    constexpr auto dS = matmul2d_descriptor(QB_T, KC_T, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(QB_T, 128, KC_T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (long c0 = first; c0 <= last; c0 += long(KC_T)) {
        const int nc = int(min(long(KC_T), last - c0 + 1L));
        const bool full_block = (nc == KC_T) && (c0 >= lo_max) && (c0 + long(KC_T) - 1L <= hi_min);

        load_kv_tile_128<KC_T, IS_Q8>(a.p[1], a.p[5], a.p[6], kv, c0, nc, a.kv, kh, a.ring, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto s = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ, tKV, s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        flash128_softmax_step<QB_T, KC_T>(sp, p, fac, sg_changed, m_run, l_run,
                                          n, c0, nc, lo, hi, full_block, scale_log2, tid, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_kv_tile_128<KC_T, IS_Q8>(a.p[2], a.p[7], a.p[8], kv, c0, nc, a.kv, kh, a.ring, tid);
        if (c0 > first && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i)
                if (tot.is_valid_element(i))
                    tot[i] *= fac[tot.get_multidimensional_index(i)[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opO.run(tP, tKV, tot);
        if (c0 + long(KC_T) <= last)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j == 0) {
        mrun[r] = m_run;
        lsum[r] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = static_cast<device float*>(a.p[3]);
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = ix[1];
            if (rr < n) {
                const float ls = lsum[rr];
                out[(ulong(t0 + rr) * ulong(a.heads) + ulong(h)) * 128ul + ulong(ix[0])] =
                    (ls > 0.0f) ? (tot[i] / ls) : 0.0f;
            }
        }
    }
    if (a.p[10] && int(tid) < n) {
        const int rr = int(tid);
        const float ls = lsum[rr];
        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (ulong(t0 + rr) * ulong(a.heads) + ulong(h));
        ml[0] = (ls > 0.0f) ? (mrun[rr] * 0.6931471805599453f) : -INFINITY;
        ml[1] = ls;
    }
}

#define PFLASH128_DEVQ(QB_T,KC_T,AL,TAG,Q8) template [[host_name("poly_flash_128_" TAG "_" #Q8)]] kernel decltype(poly_flash_128_devq<QB_T,KC_T,AL,bool(Q8)>) poly_flash_128_devq<QB_T,KC_T,AL,bool(Q8)>;
#define PFLASH128_TGQ(QB_T,KC_T,TAG,Q8) template [[host_name("poly_flash_128_" TAG "_" #Q8)]] kernel decltype(poly_flash_128_tgq<QB_T,KC_T,bool(Q8)>) poly_flash_128_tgq<QB_T,KC_T,bool(Q8)>;
PFLASH128_DEVQ(64,64,true,"64x64",0)
PFLASH128_DEVQ(64,64,true,"64x64",1)
PFLASH128_DEVQ(64,32,true,"64x32",0)
PFLASH128_DEVQ(64,32,true,"64x32",1)
PFLASH128_DEVQ(32,32,false,"32x32d",0)
PFLASH128_DEVQ(32,32,false,"32x32d",1)
PFLASH128_TGQ(32,64,"32x64",0)
PFLASH128_TGQ(32,64,"32x64",1)
