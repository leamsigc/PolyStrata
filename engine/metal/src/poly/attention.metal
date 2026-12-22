#include <metal_stdlib>
using namespace metal;
struct Args {
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};
kernel void poly_store(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(i>=uint(a.dim)*a.rows) return;
    long pos=(a.p[3]?*static_cast<device long*>(a.p[3]):a.pos)+i/a.dim;
    if(a.ring) pos%=a.ring;
    ulong j=ulong(pos)*a.dim+i%a.dim;
    float x=static_cast<device float*>(a.p[0])[i];
    if(!a.kind) static_cast<device half*>(a.p[1])[j]=half(x);
    else {
        float d=simd_max(abs(x))/127.0f;
        static_cast<device char*>(a.p[1])[j]=char(d?round(x/d):0);
        if(!lane) static_cast<device half*>(a.p[2])[j/32]=half(d);
    }
}
kernel void poly_store_q4(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    long row=(a.p[3]?*static_cast<device const long*>(a.p[3]):a.pos)+trow;
    if(a.ring>0) row%=a.ring;
    device const float* xr=static_cast<device const float*>(a.p[0])+ulong(trow)*a.dim+blk*32;
    float amax=0.0f,mval=0.0f;
    for(int j=0;j<32;++j) {
        const float v=xr[j],av=abs(v);
        if(av>amax || (av==amax && v>mval)) { amax=av; mval=v; }
    }
    const float d=mval/-8.0f,id=d!=0.0f?1.0f/d:0.0f;
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(row)*nb+blk)*18;
    *reinterpret_cast<device half*>(dst)=half(d);
    for(int j=0;j<16;++j) {
        const int q0=int(trunc(xr[j]*id+8.5f)),q1=int(trunc(xr[j+16]*id+8.5f));
        dst[2+j]=uchar(clamp(q0,0,15)|(clamp(q1,0,15)<<4));
    }
}
kernel void poly_dequant_q4_to_q8(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    const long row=a.p[3]?(*static_cast<device const long*>(a.p[3])+trow):long(trow);
    device const uchar* b=static_cast<device const uchar*>(a.p[0])+(ulong(row)*nb+blk)*18;
    static_cast<device half*>(a.p[2])[ulong(row)*nb+blk]=*reinterpret_cast<device const half*>(b);
    device char* cr=static_cast<device char*>(a.p[1])+ulong(row)*a.dim+blk*32;
    for(int j=0;j<16;++j) {
        const uchar byte=b[2+j];
        cr[j]=char(int(byte&0x0Fu)-8);
        cr[j+16]=char(int(byte>>4)-8);
    }
}
kernel void poly_merge_attn_piece(constant Args& a [[buffer(0)]],uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],uint nt [[threads_per_threadgroup]]) {
    device float* acc_out=static_cast<device float*>(a.p[0]);
    device float* acc_ml=static_cast<device float*>(a.p[1]);
    device const float* piece_out=static_cast<device const float*>(a.p[2]);
    device const float* piece_ml=static_cast<device const float*>(a.p[3]);
    const float m0=acc_ml[2*ulong(row)+0],s0=acc_ml[2*ulong(row)+1];
    const float m1=piece_ml[2*ulong(row)+0],s1=piece_ml[2*ulong(row)+1];
    if(s1<=0.0f || m1==-INFINITY) return;
    threadgroup_barrier(mem_flags::mem_device);
    if(s0<=0.0f || m0==-INFINITY) {
        for(int i=int(tid);i<a.dim;i+=int(nt)) acc_out[ulong(row)*a.dim+i]=piece_out[ulong(row)*a.dim+i];
        if(tid==0) { acc_ml[2*ulong(row)+0]=m1; acc_ml[2*ulong(row)+1]=s1; }
        return;
    }
    const float mx=max(m0,m1),w0=s0*exp(m0-mx),w1=s1*exp(m1-mx),s=w0+w1;
    for(int i=int(tid);i<a.dim;i+=int(nt))
        acc_out[ulong(row)*a.dim+i]=s>0.0f?(w0*acc_out[ulong(row)*a.dim+i]+w1*piece_out[ulong(row)*a.dim+i])/s:0.0f;
    if(tid==0) { acc_ml[2*ulong(row)+0]=mx; acc_ml[2*ulong(row)+1]=s; }
}
kernel void poly_rope(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    device const float* x=static_cast<device float*>(a.p[0])+ulong(head)*a.stride;
    device const float* w=static_cast<device float*>(a.p[1]);
    device float* y=static_cast<device float*>(a.p[2])+ulong(head)*a.dim;
    float values[32];
    // a.eps < 0 skips per-head RMSNorm; a.rot < 0 rotates adjacent pairs (2j, 2j+1) (LLAMA_ROPE_TYPE_NORM).
    float inv=1.0f;
    if(a.eps>=0.0f) {
        float sum=0;
        for(int i=lane;i<a.dim;i+=32) { float v=x[i];sum+=v*v; }
        inv=rsqrt(simd_sum(sum)/a.dim+a.eps);
    }
    const bool norm_pair=a.rot<0;
    const int rot=norm_pair?-a.rot:a.rot;
    const int token=int(head)/a.heads,half_rot=rot/2;
    long own=(a.p[5]?(a.kind?static_cast<device long*>(a.p[5])[2*token]:(*static_cast<device long*>(a.p[5])+token)):(a.pos+token));
    for(int i=lane;i<a.dim;i+=32) {
        float value=x[i]*inv*(w?w[i]:1.0f);
        if(i<rot) {
            const int j=norm_pair?(i>>1):(i%half_rot);
            const bool first=norm_pair?((i&1)==0):(i<half_rot);
            const int i0=norm_pair?(2*j):j;
            const int i1=norm_pair?(2*j+1):(j+half_rot);
            float position=a.p[4]?float(static_cast<device int*>(a.p[4])[token*3+(j%a.sections)%3]):float(own);
            float theta=position*pow(a.scale,float(j));
            if(a.p[3]) theta/=static_cast<device float*>(a.p[3])[j];
            float x0=x[i0]*inv*(w?w[i0]:1.0f),x1=x[i1]*inv*(w?w[i1]:1.0f);
            value=first?x0*cos(theta)-x1*sin(theta):x0*sin(theta)+x1*cos(theta);
        }
        values[i/32]=value;
    }
    threadgroup_barrier(mem_flags::mem_device); // x and y may alias
    for(int i=lane;i<a.dim;i+=32) y[i]=values[i/32];
}
inline float cache_value(device void* raw,device void* codes,device void* scales,ulong at) {
    return codes?float(static_cast<device char*>(codes)[at])*float(static_cast<device half*>(scales)[at/32]):float(static_cast<device half*>(raw)[at]);
}
// One threadgroup per (kv head * gqa_tile, token, split), grouping up to G_MAX query heads in VGPRs so K and V are
// read & dequantized once across G_MAX query heads.
template<int PER,int G_MAX>
kernel void poly_attention(constant Args& a [[buffer(0)]],threadgroup float* part [[threadgroup(0)]],
                           uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    const int per_kv=a.heads/a.kv,n_gqa=(per_kv+G_MAX-1)/G_MAX;
    const int kh=int(group.x)/n_gqa,gt=int(group.x)%n_gqa,hp0=gt*G_MAX,nh_tile=min(G_MAX,per_kv-hp0);
    const int t=int(group.y);
    const ulong head0=ulong(t)*a.heads+ulong(kh*per_kv+hp0);
    long start=a.p[4]?*static_cast<device long*>(a.p[4]):a.pos,own=start+t;
    long lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    const int splits=max(a.stride,1);
    if(splits>1) {
        const long span=max((hi-lo+splits)/splits,32L),first=lo+long(group.z)*span;
        hi=min(hi,first+span-1);lo=first;
        if(lo>hi) {
            if(sg==0 && lane==0) {
                for(int hp=0;hp<nh_tile;++hp) {
                    device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                    run[0]=-INFINITY;run[1]=0.0f;
                }
            }
            return;
        }
    }
    const long per=splits>1?8:128;
    const uint used=uint(clamp((hi-lo+per)/per,1L,long(groups)));
    if(used==1 && sg) return;
    const bool is_q8=(a.p[5]!=nullptr);
    device const half* k16=static_cast<device const half*>(a.p[1]);
    device const half* v16=static_cast<device const half*>(a.p[2]);
    device const char* kc=static_cast<device const char*>(a.p[5]);
    device const half* ks=static_cast<device const half*>(a.p[6]);
    device const char* vc=static_cast<device const char*>(a.p[7]);
    device const half* vs=static_cast<device const half*>(a.p[8]);
    if(G_MAX==1) {
        float acc[PER],query[PER];
        float maximum=-INFINITY,denom=0.0f;
        device const float* q=static_cast<device float*>(a.p[0])+head0*a.dim;
        for(int d=lane;d<a.dim;d+=32) { query[d/32]=q[d]; acc[d/32]=0.0f; }
        for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
            const ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
            float dot=0.0f;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    dot=fma(query[d/32],float(kc[at])*float(ks[at>>5]),dot);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) dot=fma(query[d/32],float(k16[offset+d]),dot);
            }
            dot=simd_sum(dot)*a.scale;
            const float next=max(maximum,dot);
            const float kp=exp(maximum-next),wt=exp(dot-next);
            denom=denom*kp+wt;maximum=next;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    acc[d/32]=fma(wt,float(vc[at])*float(vs[at>>5]),acc[d/32]*kp);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) acc[d/32]=fma(wt,float(v16[offset+d]),acc[d/32]*kp);
            }
        }
        if(used==1) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=denom>0.0f?maximum:-INFINITY;run[1]=denom; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
                const float inv_d=denom>0.0f?1.0f/denom:0.0f;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                    ml[0]=denom>0.0f?maximum:-INFINITY;ml[1]=denom;
                }
            }
            return;
        }
        threadgroup float* m=part;
        threadgroup float* l=part+used;
        threadgroup float* v=part+2*used;
        if(sg<used) {
            if(lane==0) { m[sg]=maximum;l[sg]=denom; }
            for(int d=lane;d<a.dim;d+=32) v[ulong(sg)*a.dim+d]=acc[d/32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0) {
            float top=-INFINITY,total=0.0f;
            float w[16];
            for(uint g=0;g<used;++g) top=max(top,m[g]);
            for(uint g=0;g<used;++g) { w[g]=l[g]>0.0f?exp(m[g]-top):0.0f; total+=l[g]*w[g]; }
            device float* run=splits>1?static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2):nullptr;
            device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
            if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
            else if(!run && a.p[10] && !lane) {
                device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
            }
            const float inv_t=total>0.0f?1.0f/total:0.0f;
            for(int d=lane;d<a.dim;d+=32) {
                float sum=0.0f;
                for(uint g=0;g<used;++g) sum=fma(v[ulong(g)*a.dim+d],w[g],sum);
                if(run) run[2+d]=sum;
                else out[d]=sum*inv_t;
            }
        }
        return;
    }
    float acc[G_MAX][PER],query[G_MAX][PER],maximum[G_MAX],denom[G_MAX];
    for(int hp=0;hp<G_MAX;++hp) {
        maximum[hp]=-INFINITY;denom[hp]=0.0f;
        for(int k=0;k<PER;++k) acc[hp][k]=0.0f;
        if(hp<nh_tile) {
            device const float* q=static_cast<device float*>(a.p[0])+(head0+hp)*a.dim;
            for(int d=lane;d<a.dim;d+=32) query[hp][d/32]=q[d];
        } else {
            for(int k=0;k<PER;++k) query[hp][k]=0.0f;
        }
    }
    for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
        ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
        float kv_reg[PER];
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(kc[at])*float(ks[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(k16[offset+d]);
        }
        float keep[G_MAX],weight[G_MAX];
        for(int hp=0;hp<nh_tile;++hp) {
            float dot=0;
            for(int d=lane;d<a.dim;d+=32) dot=fma(query[hp][d/32],kv_reg[d/32],dot);
            dot=simd_sum(dot)*a.scale;
            float next=max(maximum[hp],dot);
            keep[hp]=exp(maximum[hp]-next);weight[hp]=exp(dot-next);
            denom[hp]=denom[hp]*keep[hp]+weight[hp];maximum[hp]=next;
        }
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(vc[at])*float(vs[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(v16[offset+d]);
        }
        for(int hp=0;hp<nh_tile;++hp) {
            const float kp=keep[hp],wt=weight[hp];
            for(int d=lane;d<a.dim;d+=32) acc[hp][d/32]=fma(wt,kv_reg[d/32],acc[hp][d/32]*kp);
        }
    }
    if(used==1) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;run[1]=denom[hp]; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[hp][d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
                const float inv_d=denom[hp]>0.0f?1.0f/denom[hp]:0.0f;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[hp][d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
                    ml[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;ml[1]=denom[hp];
                }
            }
        }
        return;
    }
    threadgroup float* m=part;
    threadgroup float* l=part+nh_tile*used;
    threadgroup float* v=part+2*nh_tile*used;
    if(sg<used) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(lane==0) { m[ulong(hp)*used+sg]=maximum[hp];l[ulong(hp)*used+sg]=denom[hp]; }
            for(int d=lane;d<a.dim;d+=32) v[(ulong(hp)*used+sg)*a.dim+d]=acc[hp][d/32];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int hp=int(sg);hp<nh_tile;hp+=int(groups)) {
        float top=-INFINITY,total=0;
        for(uint g=0;g<used;++g) top=max(top,m[ulong(hp)*used+g]);
        for(uint g=0;g<used;++g) {
            const float lg=l[ulong(hp)*used+g];
            if(lg>0.0f) total+=lg*exp(m[ulong(hp)*used+g]-top);
        }
        device float* run=splits>1?static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2):nullptr;
        device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
        if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
        else if(!run && a.p[10] && !lane) {
            device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
            ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
        }
        const float inv_t=total>0.0f?1.0f/total:0.0f;
        for(int d=lane;d<a.dim;d+=32) {
            float sum=0;
            for(uint g=0;g<used;++g) {
                const float lg=l[ulong(hp)*used+g];
                if(lg>0.0f) sum+=v[(ulong(hp)*used+g)*a.dim+d]*exp(m[ulong(hp)*used+g]-top);
            }
            if(run) run[2+d]=sum;
            else out[d]=sum*inv_t;
        }
    }
}
// The splits' runs of a head and token (poly_attention with stride splits) into its output; an empty run has a
// maximum of -infinity and adds nothing.  grid (heads, rows), 32 threads.
kernel void poly_attention_join(constant Args& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int h=group.x,t=group.y,splits=a.stride,n=a.dim+2;
    device const float* run=static_cast<device float*>(a.p[9])+(ulong(t)*a.heads+h)*splits*n;
    device float* out=static_cast<device float*>(a.p[3])+(ulong(t)*a.heads+h)*a.dim;
    float top=-INFINITY,total=0;
    float w[32];
    for(int s=0;s<splits;++s) top=max(top,run[s*n]);
    for(int s=0;s<splits;++s) {
        const float den=run[s*n+1];
        const float ws=den>0?exp(run[s*n]-top):0.0f;
        w[s]=ws;
        total+=den*ws;
    }
    if(a.p[10] && !lane) {
        device float* ml=static_cast<device float*>(a.p[10])+2*(ulong(t)*a.heads+h);
        ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
    }
    const float inv_total=total>0.0f?1.0f/total:0.0f;
    for(int d=lane;d<a.dim;d+=32) {
        float sum=0;
        for(int s=0;s<splits;++s) if(w[s]!=0.0f) sum+=run[s*n+2+d]*w[s];
        out[d]=sum*inv_total;
    }
}
template [[host_name("poly_attention")]] kernel decltype(poly_attention<32,1>) poly_attention<32,1>;
template [[host_name("poly_attention_128")]] kernel decltype(poly_attention<4,4>) poly_attention<4,4>;
template [[host_name("poly_attention_256")]] kernel decltype(poly_attention<8,1>) poly_attention<8,1>;

// Legacy vectorized 64-bit coalesced uint2 + single-scale Q8_0 GQA-4 attention for dim == 256.
// Kept intact for STRATA_METAL_ATTN256_FAST=0 rollback parity and A/B benchmarking.
kernel void poly_attention_256_q8_g4_legacy(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                            uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + t;
    long lo = a.window > 0 ? max(0L, own - a.window + 1) : 0;
    long hi = a.whole ? start + a.rows - 1 : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + splits) / splits, 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8 : 128;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
        const ulong row_kv = ulong(a.ring ? p % a.ring : p) * ulong(a.kv) + ulong(kh);
        const ulong off_c = row_kv * 256ul + ulong(d0);
        const ulong off_s = row_kv * 8ul + ulong(sb);
        const uint2 kw = *reinterpret_cast<device const uint2*>(kc + off_c);
        const float ksc = float(ks[off_s]);
        const float4 k0 = float4(as_type<char4>(kw.x)) * ksc;
        const float4 k1 = float4(as_type<char4>(kw.y)) * ksc;

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * a.scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        const uint2 vw = *reinterpret_cast<device const uint2*>(vc + off_c);
        const float vsc = float(vs[off_s]);
        const float4 v0 = float4(as_type<char4>(vw.x)) * vsc;
        const float4 v1 = float4(as_type<char4>(vw.y)) * vsc;
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (splits > 1) {
                device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY; run[1] = denom[hp]; }
                *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
                *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
            } else {
                device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
                const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[hp] * inv_d);
                *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[hp] * inv_d);
                if (a.p[10] && lane == 0u) {
                    device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                    ml[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY;
                    ml[1] = denom[hp];
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
            threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[16];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        device float* run = splits > 1 ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul) : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
            *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
        }
    }
}

// Vectorized 32-bit coalesced uint (char4) + single-scale Q8_0 GQA-8 attention for dim == 128.
// Eliminates scalar byte/scale loads and covers GQA up to 8 in a single KV sweep without TG Q staging.
// Note: avoid break/continue inside unrolled head loops so Apple Metal LLVM keeps all arrays in VGPRs.
kernel void poly_attention_128_q8_g8(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                     uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + 7) / 8;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 8;
    const int nh_tile = min(8, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + t;
    long lo = a.window > 0 ? max(0L, own - a.window + 1) : 0;
    long hi = a.whole ? start + a.rows - 1 : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + splits) / splits, 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8 : 128;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    if (used == 1u && sg != 0u) return;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);

    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;
    float4 q0[8];
    float4 acc0[8];
    float maximum[8], denom[8];
    device const float* q_base = static_cast<device const float*>(a.p[0]) + head0 * 128ul;
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 8; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        q0[hp] = hp < nh_tile
            ? float4(*reinterpret_cast<device const packed_float4*>(q_base + ulong(hp) * 128ul + ulong(d0))) * sc2
            : float4(0.0f);
    }

    if (a.ring == 0) {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p) * ulong(a.kv) + ulong(kh);
            const ulong off_c = row_kv * 128ul + ulong(d0);
            const ulong off_s = row_kv * 4ul + ulong(sb);
            const uint kw = *reinterpret_cast<device const uint*>(kc + off_c);
            const float ksc = float(ks[off_s]);
            const uint vw = *reinterpret_cast<device const uint*>(vc + off_c);
            const float vsc = float(vs[off_s]);
            const float4 k0 = float4(as_type<char4>(kw)) * ksc;
            const float4 v0 = float4(as_type<char4>(vw)) * vsc;

#pragma clang loop unroll(full)
            for (int hp = 0; hp < 8; ++hp) {
                if (hp < nh_tile) {
                    const float s = simd_sum(dot(q0[hp], k0));
                    if (s > maximum[hp]) {
                        const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                        maximum[hp] = s;
                        denom[hp] = fma(denom[hp], kp, 1.0f);
                        acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    } else {
                        const float wt = fast::exp2(s - maximum[hp]);
                        denom[hp] += wt;
                        acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    }
                }
            }
        }
    } else {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p % a.ring) * ulong(a.kv) + ulong(kh);
            const ulong off_c = row_kv * 128ul + ulong(d0);
            const ulong off_s = row_kv * 4ul + ulong(sb);
            const uint kw = *reinterpret_cast<device const uint*>(kc + off_c);
            const float ksc = float(ks[off_s]);
            const uint vw = *reinterpret_cast<device const uint*>(vc + off_c);
            const float vsc = float(vs[off_s]);
            const float4 k0 = float4(as_type<char4>(kw)) * ksc;
            const float4 v0 = float4(as_type<char4>(vw)) * vsc;

#pragma clang loop unroll(full)
            for (int hp = 0; hp < 8; ++hp) {
                if (hp < nh_tile) {
                    const float s = simd_sum(dot(q0[hp], k0));
                    if (s > maximum[hp]) {
                        const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                        maximum[hp] = s;
                        denom[hp] = fma(denom[hp], kp, 1.0f);
                        acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    } else {
                        const float wt = fast::exp2(s - maximum[hp]);
                        denom[hp] += wt;
                        acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    }
                }
            }
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 8; ++hp) {
            if (hp < nh_tile) {
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                    if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY; run[1] = denom[hp]; }
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[hp]);
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
                    const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                    *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[hp] * inv_d);
                    if (a.p[10] && lane == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                        ml[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY;
                        ml[1] = denom[hp];
                    }
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 8; ++hp) {
            if (hp < nh_tile) {
                if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
                threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[hp];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        float4 s0 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            if (lg > 0.0f) {
                const float wg = exp2(m[ulong(hp) * used + g] - top);
                total += lg * wg;
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
            }
        }
        device float* run = splits > 1 ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul) : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 128ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
        }
    }
}

// Multi-row Q-sharing vectorized Q8_0 attention for dim == 128 (speculative verify rows 2..8).
// Packs up to R_MAX query rows x H_MAX query heads into a single KV sweep, aliasing sq and per-row
// SG reduction buffers in dynamic threadgroup memory `part` to keep TG memory <= 16.25 KiB.
// Note: avoid break/continue inside unrolled loops so Apple Metal LLVM keeps all accumulators in VGPRs.
template <int R_MAX, int H_MAX>
kernel void poly_attention_128_q8_mr(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                     uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + H_MAX - 1) / H_MAX;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * H_MAX;
    const int nh_tile = min(H_MAX, per_kv - hp0);
    const int r0 = int(group.y) * R_MAX;
    const int r_tile = min(R_MAX, a.rows - r0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;

    const long own0 = start + long(r0);
    const long hi_whole = start + long(a.rows) - 1L;
    long lo = a.window > 0 ? max(0L, own0 - long(a.window) + 1L) : 0L;
    long hi = a.whole ? hi_whole : (own0 + long(r_tile - 1));
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int ri = 0; ri < r_tile; ++ri) {
                    const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
                    for (int hp = 0; hp < nh_tile; ++hp) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                        run[0] = -INFINITY;
                        run[1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint d0 = lane * 4u;
    const uint sb = lane >> 3u;
    const float sc2 = a.scale * kLog2E;

    threadgroup float* sq = part;
    const int total_slots = r_tile * nh_tile;
    for (int s_idx = int(sg); s_idx < total_slots; s_idx += int(groups)) {
        const int ri = s_idx / nh_tile;
        const int hp = s_idx - ri * nh_tile;
        const ulong h_idx = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0 + hp);
        const float4 qv = float4(*reinterpret_cast<device const packed_float4*>(
            static_cast<device const float*>(a.p[0]) + h_idx * 128ul + ulong(d0))) * sc2;
        *reinterpret_cast<threadgroup float4*>(sq + ulong(s_idx) * 128ul + ulong(d0)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);

    float4 acc0[R_MAX * H_MAX];
    float maximum[R_MAX * H_MAX], denom[R_MAX * H_MAX];
#pragma clang loop unroll(full)
    for (int i = 0; i < R_MAX * H_MAX; ++i) {
        acc0[i] = float4(0.0f);
        maximum[i] = -INFINITY;
        denom[i] = 0.0f;
    }

    const long lo_last = a.window > 0 ? max(0L, own0 + long(r_tile - 1) - long(a.window) + 1L) : 0L;
    const long hi_first = a.whole ? hi_whole : own0;
    const bool all_active = (lo >= lo_last && hi <= hi_first);

    if (all_active && a.ring == 0) {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(p) * ulong(a.kv) + ulong(kh);
            const ulong off_c = row_kv * 128ul + ulong(d0);
            const ulong off_s = row_kv * 4ul + ulong(sb);
            const uint kw = *reinterpret_cast<device const uint*>(kc + off_c);
            const float ksc = float(ks[off_s]);
            const uint vw = *reinterpret_cast<device const uint*>(vc + off_c);
            const float vsc = float(vs[off_s]);
            const float4 k0 = float4(as_type<char4>(kw)) * ksc;
            const float4 v0 = float4(as_type<char4>(vw)) * vsc;

#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < r_tile) {
                    threadgroup const float* sq_row = sq + ulong(ri * nh_tile) * 128ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq_row + ulong(hp) * 128ul + ulong(d0));
                            const float s = simd_sum(dot(qv, k0));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
            const ulong row_kv = ulong(a.ring ? p % a.ring : p) * ulong(a.kv) + ulong(kh);
            const ulong off_c = row_kv * 128ul + ulong(d0);
            const ulong off_s = row_kv * 4ul + ulong(sb);
            const uint kw = *reinterpret_cast<device const uint*>(kc + off_c);
            const float ksc = float(ks[off_s]);
            const uint vw = *reinterpret_cast<device const uint*>(vc + off_c);
            const float vsc = float(vs[off_s]);
            const float4 k0 = float4(as_type<char4>(kw)) * ksc;
            const float4 v0 = float4(as_type<char4>(vw)) * vsc;

#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                const long own_r = own0 + long(ri);
                const long lo_i = a.window > 0 ? max(0L, own_r - long(a.window) + 1L) : 0L;
                const long hi_i = a.whole ? hi_whole : own_r;
                if (ri < r_tile && p >= lo_i && p <= hi_i) {
                    threadgroup const float* sq_row = sq + ulong(ri * nh_tile) * 128ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 qv = *reinterpret_cast<threadgroup const float4*>(sq_row + ulong(hp) * 128ul + ulong(d0));
                            const float s = simd_sum(dot(qv, k0));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < R_MAX; ++ri) {
            if (ri < r_tile) {
                const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
#pragma clang loop unroll(full)
                for (int hp = 0; hp < H_MAX; ++hp) {
                    if (hp < nh_tile) {
                        const int slot = ri * H_MAX + hp;
                        if (splits > 1) {
                            device float* run = static_cast<device float*>(a.p[9]) +
                                ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul;
                            if (lane == 0u) { run[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY; run[1] = denom[slot]; }
                            *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(acc0[slot]);
                        } else {
                            device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
                            const float inv_d = denom[slot] > 0.0f ? 1.0f / denom[slot] : 0.0f;
                            *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(acc0[slot] * inv_d);
                            if (a.p[10] && lane == 0u) {
                                device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                                ml[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY;
                                ml[1] = denom[slot];
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
#pragma clang loop unroll(full)
    for (int ri = 0; ri < R_MAX; ++ri) {
        if (ri < r_tile) {
            if (ri > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < used) {
#pragma clang loop unroll(full)
                for (int hp = 0; hp < H_MAX; ++hp) {
                    if (hp < nh_tile) {
                        const int slot = ri * H_MAX + hp;
                        if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[slot]; l[ulong(hp) * used + sg] = denom[slot]; }
                        threadgroup float* vp = v + (ulong(hp) * used + sg) * 128ul;
                        *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[slot];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
            for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
                float top = -INFINITY, total = 0.0f;
                for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
                float4 s0 = float4(0.0f);
                for (uint g = 0u; g < used; ++g) {
                    const float lg = l[ulong(hp) * used + g];
                    if (lg > 0.0f) {
                        const float wg = exp2(m[ulong(hp) * used + g] - top);
                        total += lg * wg;
                        threadgroup const float* vp = v + (ulong(hp) * used + g) * 128ul;
                        s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), wg, s0);
                    }
                }
                device float* run = splits > 1
                    ? (static_cast<device float*>(a.p[9]) + ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 130ul)
                    : nullptr;
                device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 128ul;
                if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
                else if (!run && a.p[10] && lane == 0u) {
                    device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                    ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
                    ml[1] = total;
                }
                const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
                if (run) {
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0) = packed_float4(s0);
                } else {
                    *reinterpret_cast<device packed_float4*>(out + d0) = packed_float4(s0 * inv_t);
                }
            }
        }
    }
}
template [[host_name("poly_attention_128_q8_r2g6")]] kernel decltype(poly_attention_128_q8_mr<2, 6>) poly_attention_128_q8_mr<2, 6>;
template [[host_name("poly_attention_128_q8_r4g4")]] kernel decltype(poly_attention_128_q8_mr<4, 4>) poly_attention_128_q8_mr<4, 4>;

// Coalesced KV load + dequant for dim == 256 (Q8_0: 64-bit uint2 + single half scale; FP16: 128-bit uint4).
// Reads base pointers directly from constant Args& so they stay in uniform/constant registers (zero VGPR cost).
template <bool IS_Q8>
inline void poly_attn256_load_kv(ulong row_kv, uint d0, uint sb, constant Args& a,
                                 thread float4& k0, thread float4& k1,
                                 thread float4& v0, thread float4& v1) {
    if (IS_Q8) {
        const ulong off_c = row_kv * 256ul + ulong(d0);
        const ulong off_s = row_kv * 8ul + ulong(sb);
        const uint2 kw = *reinterpret_cast<device const uint2*>(static_cast<device const char*>(a.p[5]) + off_c);
        const float ksc = float(static_cast<device const half*>(a.p[6])[off_s]);
        const uint2 vw = *reinterpret_cast<device const uint2*>(static_cast<device const char*>(a.p[7]) + off_c);
        const float vsc = float(static_cast<device const half*>(a.p[8])[off_s]);
        k0 = float4(as_type<char4>(kw.x)) * ksc;
        k1 = float4(as_type<char4>(kw.y)) * ksc;
        v0 = float4(as_type<char4>(vw.x)) * vsc;
        v1 = float4(as_type<char4>(vw.y)) * vsc;
    } else {
        const ulong off = row_kv * 256ul + ulong(d0);
        const uint4 kw = *reinterpret_cast<device const uint4*>(static_cast<device const half*>(a.p[1]) + off);
        const uint4 vw = *reinterpret_cast<device const uint4*>(static_cast<device const half*>(a.p[2]) + off);
        k0 = float4(as_type<half4>(kw.xy));
        k1 = float4(as_type<half4>(kw.zw));
        v0 = float4(as_type<half4>(vw.xy));
        v1 = float4(as_type<half4>(vw.zw));
    }
}

// Vectorized dim == 256 single-row decode attention for Q8_0 and FP16 KV caches.
// Loads pre-scaled Q directly into VGPRs (eliminating 4 KiB static TGSM staging and barrier),
// uses single fast::exp2() per head, and specializes HAS_RING at compile time so there is only
// one KV loop per kernel (preventing Apple Metal LLVM VGPR array spills) with zero modulo in the ring loop.
template <bool IS_Q8, int G, bool FULL, bool HAS_RING>
kernel void poly_attention_256_fast(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + G - 1) / G;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * G;
    const int nh_tile = FULL ? G : min(G, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + long(t);
    long lo = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
    long hi = a.whole ? (start + long(a.rows) - 1L) : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    if (used == 1u && sg != 0u) return;

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    const float sc2 = a.scale * kLog2E;
    float4 q0[G], q1[G];
    float4 acc0[G], acc1[G];
    float maximum[G], denom[G];
    device const float* q_base = static_cast<device const float*>(a.p[0]) + head0 * 256ul + ulong(d0);
#pragma clang loop unroll(full)
    for (int hp = 0; hp < G; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (FULL || hp < nh_tile) {
            device const float* qp = q_base + ulong(hp) * 256ul;
            q0[hp] = float4(*reinterpret_cast<device const packed_float4*>(qp))      * sc2;
            q1[hp] = float4(*reinterpret_cast<device const packed_float4*>(qp + 4u)) * sc2;
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    const long p0 = lo + long(sg);
    const uint n_iter = (sg < used && p0 <= hi) ? uint((hi - p0) / long(used) + 1L) : 0u;
    const uint ring_u = HAS_RING ? uint(a.ring) : 1u;
    const uint step_mod = HAS_RING ? (used < ring_u ? used : (used % ring_u)) : 0u;
    uint rslot = (HAS_RING && n_iter > 0u) ? uint(ulong(p0) % ulong(ring_u)) : 0u;
    ulong row_lin = (!HAS_RING && n_iter > 0u) ? (ulong(p0) * ulong(a.kv) + ulong(kh)) : 0ul;
    const ulong row_step = ulong(used) * ulong(a.kv);
    for (uint it = 0u; it < n_iter; ++it) {
        const ulong row_kv = HAS_RING ? (ulong(rslot) * ulong(a.kv) + ulong(kh)) : row_lin;
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1));
                if (s > maximum[hp]) {
                    const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                    maximum[hp] = s;
                    denom[hp] = fma(denom[hp], kp, 1.0f);
                    acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    acc1[hp] = fma(acc1[hp], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[hp]);
                    denom[hp] += wt;
                    acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    acc1[hp] = fma(float4(wt), v1, acc1[hp]);
                }
            }
        }
        if (HAS_RING) {
            const uint next_slot = rslot + step_mod;
            rslot = next_slot >= ring_u ? next_slot - ring_u : next_slot;
        } else {
            row_lin += row_step;
        }
    }

    if (used == 1u) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                if (splits > 1) {
                    device float* run = static_cast<device float*>(a.p[9]) +
                        ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY; run[1] = denom[hp]; }
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
                    *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
                } else {
                    device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
                    const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                    *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[hp] * inv_d);
                    *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[hp] * inv_d);
                    if (a.p[10] && lane == 0u) {
                        device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                        ml[0] = denom[hp] > 0.0f ? maximum[hp] * kLn2 : -INFINITY;
                        ml[1] = denom[hp];
                    }
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
#pragma clang loop unroll(full)
        for (int hp = 0; hp < G; ++hp) {
            if (FULL || hp < nh_tile) {
                if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
                threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
                *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
                *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            if (lg > 0.0f) {
                const float wg = exp2(m[ulong(hp) * used + g] - top);
                total += lg * wg;
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      wg, s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), wg, s1);
            }
        }
        device float* run = splits > 1
            ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul)
            : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
            *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
        }
    }
}

template [[host_name("poly_attention_256_q8_g1")]]        kernel decltype(poly_attention_256_fast<true, 1, true, false>)  poly_attention_256_fast<true, 1, true, false>;
template [[host_name("poly_attention_256_q8_g2")]]        kernel decltype(poly_attention_256_fast<true, 2, true, false>)  poly_attention_256_fast<true, 2, true, false>;
template [[host_name("poly_attention_256_q8_g4")]]        kernel decltype(poly_attention_256_fast<true, 4, true, false>)  poly_attention_256_fast<true, 4, true, false>;
template [[host_name("poly_attention_256_q8_g4p")]]       kernel decltype(poly_attention_256_fast<true, 4, false, false>) poly_attention_256_fast<true, 4, false, false>;
template [[host_name("poly_attention_256_q8_g1_ring")]]   kernel decltype(poly_attention_256_fast<true, 1, true, true>)   poly_attention_256_fast<true, 1, true, true>;
template [[host_name("poly_attention_256_q8_g2_ring")]]   kernel decltype(poly_attention_256_fast<true, 2, true, true>)   poly_attention_256_fast<true, 2, true, true>;
template [[host_name("poly_attention_256_q8_g4_ring")]]   kernel decltype(poly_attention_256_fast<true, 4, true, true>)   poly_attention_256_fast<true, 4, true, true>;
template [[host_name("poly_attention_256_q8_g4p_ring")]]  kernel decltype(poly_attention_256_fast<true, 4, false, true>)  poly_attention_256_fast<true, 4, false, true>;
template [[host_name("poly_attention_256_f16_g1")]]       kernel decltype(poly_attention_256_fast<false, 1, true, false>) poly_attention_256_fast<false, 1, true, false>;
template [[host_name("poly_attention_256_f16_g2")]]       kernel decltype(poly_attention_256_fast<false, 2, true, false>) poly_attention_256_fast<false, 2, true, false>;
template [[host_name("poly_attention_256_f16_g4")]]       kernel decltype(poly_attention_256_fast<false, 4, true, false>) poly_attention_256_fast<false, 4, true, false>;
template [[host_name("poly_attention_256_f16_g4p")]]      kernel decltype(poly_attention_256_fast<false, 4, false, false>) poly_attention_256_fast<false, 4, false, false>;
template [[host_name("poly_attention_256_f16_g1_ring")]]  kernel decltype(poly_attention_256_fast<false, 1, true, true>)  poly_attention_256_fast<false, 1, true, true>;
template [[host_name("poly_attention_256_f16_g2_ring")]]  kernel decltype(poly_attention_256_fast<false, 2, true, true>)  poly_attention_256_fast<false, 2, true, true>;
template [[host_name("poly_attention_256_f16_g4_ring")]]  kernel decltype(poly_attention_256_fast<false, 4, true, true>)  poly_attention_256_fast<false, 4, true, true>;
template [[host_name("poly_attention_256_f16_g4p_ring")]] kernel decltype(poly_attention_256_fast<false, 4, false, true>) poly_attention_256_fast<false, 4, false, true>;

// Multi-row Q-sharing vectorized attention for dim == 256 (rows 2..8: MTP/lookup verify and batched decode).
// Packs 2 query rows x H_MAX query heads into ONE single unmasked core KV loop over [core_lo, core_hi],
// peeling at most 1 window-prefix key (row 0) and 1 causal-suffix key (row 1) on sg==0 after the loop.
// Having a single KV loop + compile-time HAS_RING keeps all 8 accumulators in VGPRs with zero stack spills.
template <bool IS_Q8, int H_MAX, bool FULL, bool HAS_RING>
kernel void poly_attention_256_mr(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    constexpr int R_MAX = 2;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + H_MAX - 1) / H_MAX;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * H_MAX;
    const int nh_tile = FULL ? H_MAX : min(H_MAX, per_kv - hp0);
    const int r0 = int(group.y) * R_MAX;
    const int r_tile = FULL ? R_MAX : min(R_MAX, a.rows - r0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;

    const long own0 = start + long(r0);
    const long hi_whole = start + long(a.rows) - 1L;
    const long lo0 = a.window > 0 ? max(0L, own0 - long(a.window) + 1L) : 0L;
    const long hi0 = a.whole ? hi_whole : own0;
    const bool has_r1 = FULL || (r_tile > 1);
    const long lo1 = has_r1 ? (a.window > 0 ? max(0L, own0 + 1L - long(a.window) + 1L) : 0L) : lo0;
    const long hi1 = has_r1 ? (a.whole ? hi_whole : (own0 + 1L)) : hi0;
    long lo = lo0;
    long hi = hi1;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1L);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int ri = 0; ri < r_tile; ++ri) {
                    const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
                    for (int hp = 0; hp < nh_tile; ++hp) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                        run[0] = -INFINITY;
                        run[1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const long per = splits > 1 ? 8L : 128L;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    const float sc2 = a.scale * kLog2E;

    threadgroup float4* sq4 = reinterpret_cast<threadgroup float4*>(part);
    const int total_slots = r_tile * nh_tile;
    for (int s_idx = int(sg); s_idx < total_slots; s_idx += int(groups)) {
        const int ri = s_idx / nh_tile;
        const int hp = s_idx - ri * nh_tile;
        const ulong h_idx = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0 + hp);
        device const float* qp = static_cast<device const float*>(a.p[0]) + h_idx * 256ul + ulong(d0);
        const float4 q0 = float4(*reinterpret_cast<device const packed_float4*>(qp))      * sc2;
        const float4 q1 = float4(*reinterpret_cast<device const packed_float4*>(qp + 4u)) * sc2;
        sq4[ulong(s_idx) * 64ul + ulong(lane)]        = q0;
        sq4[ulong(s_idx) * 64ul + 32ul + ulong(lane)] = q1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    float4 acc0[R_MAX * H_MAX], acc1[R_MAX * H_MAX];
    float maximum[R_MAX * H_MAX], denom[R_MAX * H_MAX];
#pragma clang loop unroll(full)
    for (int i = 0; i < R_MAX * H_MAX; ++i) {
        acc0[i] = float4(0.0f);
        acc1[i] = float4(0.0f);
        maximum[i] = -INFINITY;
        denom[i] = 0.0f;
    }

    // Core interval [core_lo, core_hi] where all r_tile rows are active; at most 1 prefix key (lo < lo1, row 0)
    // and 1 suffix key (hi > hi0, row 1) fall outside and are peeled onto sg == 0 after the main loop.
    const long core_lo = has_r1 ? max(lo, lo1) : lo;
    const long core_hi = min(hi, hi0);
    const long p0 = core_lo + long(sg);
    const uint n_iter = (sg < used && p0 <= core_hi) ? uint((core_hi - p0) / long(used) + 1L) : 0u;
    const uint ring_u = HAS_RING ? uint(a.ring) : 1u;
    const uint step_mod = HAS_RING ? (used < ring_u ? used : (used % ring_u)) : 0u;
    uint rslot = (HAS_RING && n_iter > 0u) ? uint(ulong(p0) % ulong(ring_u)) : 0u;
    ulong row_lin = (!HAS_RING && n_iter > 0u) ? (ulong(p0) * ulong(a.kv) + ulong(kh)) : 0ul;
    const ulong row_step = ulong(used) * ulong(a.kv);
    for (uint it = 0u; it < n_iter; ++it) {
        const ulong row_kv = HAS_RING ? (ulong(rslot) * ulong(a.kv) + ulong(kh)) : row_lin;
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
        if (FULL) {
#pragma clang loop unroll(full)
            for (int slot = 0; slot < R_MAX * H_MAX; ++slot) {
                const float4 q0 = sq4[ulong(slot) * 64ul + ulong(lane)];
                const float4 q1 = sq4[ulong(slot) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[slot]) {
                    const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                    maximum[slot] = s;
                    denom[slot] = fma(denom[slot], kp, 1.0f);
                    acc0[slot] = fma(acc0[slot], float4(kp), v0);
                    acc1[slot] = fma(acc1[slot], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[slot]);
                    denom[slot] += wt;
                    acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                    acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < r_tile) {
                    threadgroup const float4* sq_row = sq4 + ulong(ri * nh_tile) * 64ul;
#pragma clang loop unroll(full)
                    for (int hp = 0; hp < H_MAX; ++hp) {
                        if (hp < nh_tile) {
                            const int slot = ri * H_MAX + hp;
                            const float4 q0 = sq_row[ulong(hp) * 64ul + ulong(lane)];
                            const float4 q1 = sq_row[ulong(hp) * 64ul + 32ul + ulong(lane)];
                            const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                            if (s > maximum[slot]) {
                                const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                                maximum[slot] = s;
                                denom[slot] = fma(denom[slot], kp, 1.0f);
                                acc0[slot] = fma(acc0[slot], float4(kp), v0);
                                acc1[slot] = fma(acc1[slot], float4(kp), v1);
                            } else {
                                const float wt = fast::exp2(s - maximum[slot]);
                                denom[slot] += wt;
                                acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                                acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                            }
                        }
                    }
                }
            }
        }
        if (HAS_RING) {
            const uint next_slot = rslot + step_mod;
            rslot = next_slot >= ring_u ? next_slot - ring_u : next_slot;
        } else {
            row_lin += row_step;
        }
    }

    // Peel at most 1 window-prefix key (p = lo, row 0 only) on sg == 0.
    if (sg == 0u && has_r1 && lo < lo1 && lo <= hi && lo <= hi0) {
        const ulong row_kv = (HAS_RING ? ulong(ulong(lo) % ulong(ring_u)) : ulong(lo)) * ulong(a.kv) + ulong(kh);
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
#pragma clang loop unroll(full)
        for (int hp = 0; hp < H_MAX; ++hp) {
            if (FULL || hp < nh_tile) {
                const float4 q0 = sq4[ulong(hp) * 64ul + ulong(lane)];
                const float4 q1 = sq4[ulong(hp) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[hp]) {
                    const float kp = maximum[hp] == -INFINITY ? 0.0f : fast::exp2(maximum[hp] - s);
                    maximum[hp] = s;
                    denom[hp] = fma(denom[hp], kp, 1.0f);
                    acc0[hp] = fma(acc0[hp], float4(kp), v0);
                    acc1[hp] = fma(acc1[hp], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[hp]);
                    denom[hp] += wt;
                    acc0[hp] = fma(float4(wt), v0, acc0[hp]);
                    acc1[hp] = fma(float4(wt), v1, acc1[hp]);
                }
            }
        }
    }

    // Peel at most 1 causal-suffix key (p = hi, row 1 only) on sg == 0.
    if (sg == 0u && has_r1 && hi > hi0 && hi >= lo && hi >= lo1) {
        const ulong row_kv = (HAS_RING ? ulong(ulong(hi) % ulong(ring_u)) : ulong(hi)) * ulong(a.kv) + ulong(kh);
        float4 k0, k1, v0, v1;
        poly_attn256_load_kv<IS_Q8>(row_kv, d0, sb, a, k0, k1, v0, v1);
        threadgroup const float4* sq_row1 = sq4 + ulong(nh_tile) * 64ul;
#pragma clang loop unroll(full)
        for (int hp = 0; hp < H_MAX; ++hp) {
            if (FULL || hp < nh_tile) {
                const int slot = H_MAX + hp;
                const float4 q0 = sq_row1[ulong(hp) * 64ul + ulong(lane)];
                const float4 q1 = sq_row1[ulong(hp) * 64ul + 32ul + ulong(lane)];
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                if (s > maximum[slot]) {
                    const float kp = maximum[slot] == -INFINITY ? 0.0f : fast::exp2(maximum[slot] - s);
                    maximum[slot] = s;
                    denom[slot] = fma(denom[slot], kp, 1.0f);
                    acc0[slot] = fma(acc0[slot], float4(kp), v0);
                    acc1[slot] = fma(acc1[slot], float4(kp), v1);
                } else {
                    const float wt = fast::exp2(s - maximum[slot]);
                    denom[slot] += wt;
                    acc0[slot] = fma(float4(wt), v0, acc0[slot]);
                    acc1[slot] = fma(float4(wt), v1, acc1[slot]);
                }
            }
        }
    }

    if (used == 1u) {
        for (int ri = 0; ri < r_tile; ++ri) {
            const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
#pragma clang loop unroll(full)
            for (int hp = 0; hp < H_MAX; ++hp) {
                if (FULL || hp < nh_tile) {
                    const int slot = ri * H_MAX + hp;
                    if (splits > 1) {
                        device float* run = static_cast<device float*>(a.p[9]) +
                            ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                        if (lane == 0u) { run[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY; run[1] = denom[slot]; }
                        *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[slot]);
                        *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[slot]);
                    } else {
                        device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 256ul;
                        const float inv_d = denom[slot] > 0.0f ? 1.0f / denom[slot] : 0.0f;
                        *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[slot] * inv_d);
                        *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[slot] * inv_d);
                        if (a.p[10] && lane == 0u) {
                            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                            ml[0] = denom[slot] > 0.0f ? maximum[slot] * kLn2 : -INFINITY;
                            ml[1] = denom[slot];
                        }
                    }
                }
            }
        }
        return;
    }

    // Do NOT force-unroll the outer row merge loop across threadgroup_barrier: unrolling both rows into one
    // basic block doubles live VGPR pressure across the barrier and forces Metal LLVM to spill acc0/acc1.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    for (int ri = 0; ri < r_tile; ++ri) {
        if (ri > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < used) {
#pragma clang loop unroll(full)
            for (int hp = 0; hp < H_MAX; ++hp) {
                if (FULL || hp < nh_tile) {
                    const int slot = ri * H_MAX + hp;
                    if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[slot]; l[ulong(hp) * used + sg] = denom[slot]; }
                    threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
                    *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[slot];
                    *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[slot];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong row_head0 = ulong(r0 + ri) * ulong(a.heads) + ulong(kh * per_kv + hp0);
        for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
            float top = -INFINITY, total = 0.0f;
            for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
            float4 s0 = float4(0.0f), s1 = float4(0.0f);
            for (uint g = 0u; g < used; ++g) {
                const float lg = l[ulong(hp) * used + g];
                if (lg > 0.0f) {
                    const float wg = exp2(m[ulong(hp) * used + g] - top);
                    total += lg * wg;
                    threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                    s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      wg, s0);
                    s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), wg, s1);
                }
            }
            device float* run = splits > 1
                ? (static_cast<device float*>(a.p[9]) + ((row_head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul)
                : nullptr;
            device float* out = static_cast<device float*>(a.p[3]) + (row_head0 + ulong(hp)) * 256ul;
            if (run && lane == 0u) { run[0] = total > 0.0f ? top * kLn2 : -INFINITY; run[1] = total; }
            else if (!run && a.p[10] && lane == 0u) {
                device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (row_head0 + ulong(hp));
                ml[0] = total > 0.0f ? top * kLn2 : -INFINITY;
                ml[1] = total;
            }
            const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
            if (run) {
                *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
                *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
            } else {
                *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
                *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
            }
        }
    }
}

template [[host_name("poly_attention_256_q8_r2g1")]]        kernel decltype(poly_attention_256_mr<true, 1, false, false>)  poly_attention_256_mr<true, 1, false, false>;
template [[host_name("poly_attention_256_q8_r2g2")]]        kernel decltype(poly_attention_256_mr<true, 2, false, false>)  poly_attention_256_mr<true, 2, false, false>;
template [[host_name("poly_attention_256_q8_r2g4")]]        kernel decltype(poly_attention_256_mr<true, 4, true, false>)   poly_attention_256_mr<true, 4, true, false>;
template [[host_name("poly_attention_256_q8_r2g4p")]]       kernel decltype(poly_attention_256_mr<true, 4, false, false>)  poly_attention_256_mr<true, 4, false, false>;
template [[host_name("poly_attention_256_q8_r2g1_ring")]]   kernel decltype(poly_attention_256_mr<true, 1, false, true>)   poly_attention_256_mr<true, 1, false, true>;
template [[host_name("poly_attention_256_q8_r2g2_ring")]]   kernel decltype(poly_attention_256_mr<true, 2, false, true>)   poly_attention_256_mr<true, 2, false, true>;
template [[host_name("poly_attention_256_q8_r2g4_ring")]]   kernel decltype(poly_attention_256_mr<true, 4, true, true>)    poly_attention_256_mr<true, 4, true, true>;
template [[host_name("poly_attention_256_q8_r2g4p_ring")]]  kernel decltype(poly_attention_256_mr<true, 4, false, true>)   poly_attention_256_mr<true, 4, false, true>;
template [[host_name("poly_attention_256_f16_r2g1")]]       kernel decltype(poly_attention_256_mr<false, 1, false, false>) poly_attention_256_mr<false, 1, false, false>;
template [[host_name("poly_attention_256_f16_r2g2")]]       kernel decltype(poly_attention_256_mr<false, 2, false, false>) poly_attention_256_mr<false, 2, false, false>;
template [[host_name("poly_attention_256_f16_r2g4")]]       kernel decltype(poly_attention_256_mr<false, 4, true, false>)  poly_attention_256_mr<false, 4, true, false>;
template [[host_name("poly_attention_256_f16_r2g4p")]]      kernel decltype(poly_attention_256_mr<false, 4, false, false>) poly_attention_256_mr<false, 4, false, false>;
template [[host_name("poly_attention_256_f16_r2g1_ring")]]  kernel decltype(poly_attention_256_mr<false, 1, false, true>)  poly_attention_256_mr<false, 1, false, true>;
template [[host_name("poly_attention_256_f16_r2g2_ring")]]  kernel decltype(poly_attention_256_mr<false, 2, false, true>)  poly_attention_256_mr<false, 2, false, true>;
template [[host_name("poly_attention_256_f16_r2g4_ring")]]  kernel decltype(poly_attention_256_mr<false, 4, true, true>)   poly_attention_256_mr<false, 4, true, true>;
template [[host_name("poly_attention_256_f16_r2g4p_ring")]] kernel decltype(poly_attention_256_mr<false, 4, false, true>)  poly_attention_256_mr<false, 4, false, true>;
