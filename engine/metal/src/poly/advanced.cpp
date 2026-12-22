// Native Metal operations for GLM and DeepSeek. The shared host engines own all caches and scheduling.
#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
namespace strata::poly {
namespace {
struct Args { const void* p[12]{}; int64_t pos=0; uint64_t stride=0; int n[16]{}; float f[8]{}; };
static_assert(sizeof(Args)==208);
void run(const char* name,const Args& a,void* stream,int x,int y=1,int threads=256,gpu::metal::Resources res={}) {
    if(x<=0 || y<=0) return;
    static const auto source=metal_detail::read_source(STRATA_POLY_ADVANCED_SOURCE);
    metal_detail::dispatch("poly_advanced",source,name,a,stream,{uint32_t(x),uint32_t(y),1},threads,res);
}
int grid(int n){return (n+255)/256;}
void rope_args(Args& a,const Rope& r){a.f[0]=r.theta_scale;a.f[1]=r.freq_scale;a.f[2]=r.ext_factor;a.f[3]=r.attn_factor;a.f[4]=r.corr0;a.f[5]=r.corr1;}
}
void hc_pre(const float* r,const float* fn,const float* scale,const float* base,float* mix,float* hcw,float* cur,
            int n,int rows,float eps,float heps,int iters,void* s) {
    Args a;a.p[0]=r;a.p[1]=fn;a.p[2]=scale;a.p[3]=base;a.p[4]=mix;a.p[5]=hcw;a.p[6]=cur;
    a.n[0]=n;a.n[1]=24;a.n[2]=iters;a.f[0]=eps;a.f[1]=heps;
    const void* r1[3]={r,fn,mix};
    const gpu::metal::Access m1[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_hc_mix",a,s,25,rows,32,{r1,3,true,nullptr,m1});
    const void* r2[4]={scale,base,mix,hcw};
    const gpu::metal::Access m2[4]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW,gpu::metal::Access::W};
    run("poly_hc_weights",a,s,rows,1,32,{r2,4,true,nullptr,m2});
    const void* r3[3]={r,mix,cur};
    const gpu::metal::Access m3[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_hc_read",a,s,grid(n),rows,256,{r3,3,true,nullptr,m3});
}
void hc_post(const float* x,const float* w,float* r,int n,int rows,void* s){
    Args a;a.p[0]=x;a.p[1]=w;a.p[2]=r;a.n[0]=n;
    const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
    run("poly_hc_post",a,s,grid(n),rows,256,{a.p,3,true,nullptr,m});
}
void hc_mean(const float* r,float* y,int n,int rows,void* s){
    Args a;a.p[0]=r;a.p[1]=y;a.n[0]=n;
    const gpu::metal::Access m[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sz[2]={0,4ULL*size_t(n)*size_t(rows)};
    run("poly_hc_mean",a,s,grid(n),rows,256,{a.p,2,true,nullptr,m,sz});
}
void hc_head(const float* r,const float* fn,const float* scale,const float* base,float* mix,float* y,int n,int rows,float eps,float heps,void* s){
    Args a;a.p[0]=r;a.p[1]=fn;a.p[2]=scale;a.p[3]=base;a.p[4]=mix;a.p[6]=y;a.n[0]=n;a.n[1]=4;a.f[0]=eps;a.f[1]=heps;
    const void* r1[3]={r,fn,mix};
    const gpu::metal::Access m1[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_hc_mix",a,s,5,rows,32,{r1,3,true,nullptr,m1});
    const void* r2[5]={r,scale,base,mix,y};
    const gpu::metal::Access m2[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_hc_read",a,s,grid(n),rows,256,{r2,5,true,nullptr,m2});
}
void kda_conv(const float* x,float* state,const float* wq,const float* wk,const float* wv,float* out,int n,int rows,void* s,float* snap,size_t stride,int snaps){
    Args a;a.p[0]=x;a.p[1]=state;a.p[2]=wq;a.p[3]=wk;a.p[4]=wv;a.p[5]=out;a.p[6]=snap;a.stride=stride;a.n[0]=n;a.n[1]=rows;a.n[2]=snap?snaps:0;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*n,6ULL*uint64_t(rows)*n});
    const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::RW,gpu::metal::Access::R,
                                   gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W};
    const size_t sz[7]={4ULL*size_t(rows)*3ULL*size_t(n),0,4ULL*size_t(n)*4ULL,4ULL*size_t(n)*4ULL,4ULL*size_t(n)*4ULL,
                        4ULL*size_t(rows)*3ULL*size_t(n),0};
    run("poly_kda_conv",a,s,grid(3*n),1,256,{a.p,7,true,nullptr,m,sz});
}
void kda_step(float* qkv,float* g1,const float* decay,const float* beta,float* state,const float* g2,const float* norm,float* out,int dim,int heads,int rows,float lower,float eps,void* s,float* snap,size_t stride,int snaps){
    if(dim<32 || dim>256 || dim%32) throw std::invalid_argument("Metal KDA head dimension must be 32..256 in 32s");
    Args a;a.p[0]=qkv;a.p[1]=g1;a.p[2]=decay;a.p[3]=beta;a.p[4]=state;a.p[5]=g2;a.p[6]=norm;a.p[7]=out;a.p[8]=snap;
    a.stride=stride;a.n[0]=dim;a.n[1]=heads;a.n[2]=rows;a.n[3]=snap?snaps:0;a.f[0]=lower;a.f[1]=eps;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*heads*dim*4ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,6ULL*uint64_t(rows)*heads*dim*dim});
    }
    const gpu::metal::Access m[9]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,
                                   gpu::metal::Access::R,gpu::metal::Access::RW,gpu::metal::Access::R,
                                   gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W};
    const size_t sz[9]={4ULL*size_t(rows)*3ULL*size_t(heads)*size_t(dim),4ULL*size_t(rows)*size_t(heads)*size_t(dim),
                        0,0,4ULL*size_t(heads)*size_t(dim)*size_t(dim),0,4ULL*size_t(dim),
                        4ULL*size_t(rows)*size_t(heads)*size_t(dim),0};
    run("poly_kda_step",a,s,heads,1,dim,{a.p,9,true,nullptr,m,sz});
}
void idx_store(const float* key,const float* gate,float* ring,int ring_rows,int dim,int64_t pos,int rows,void* s){
    Args a;a.p[0]=key;a.p[1]=gate;a.p[2]=ring;a.pos=pos;a.n[0]=dim;a.n[1]=ring_rows;
    const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_idx_store",a,s,grid(dim),rows,256,{a.p,3,true,nullptr,m});
}
void idx_pool(const float* ring,int ring_rows,float* pool,const float* ape,int dim,int kpool,int64_t pos,int rows,void* s){
    Args a;a.p[0]=ring;a.p[1]=pool;a.p[2]=ape;a.pos=pos;a.n[0]=dim;a.n[1]=ring_rows;a.n[2]=kpool;
    const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_idx_pool",a,s,grid(dim),rows,256,{a.p,3,true,nullptr,m});
}
void idx_score(const float* q,const float* w,const float* pool,float* score,int stride,int dim,int heads,int kpool,int64_t pos,int rows,void* s){
    if(dim<1 || dim>256 || heads<=0) throw std::invalid_argument("Metal GLM indexer shape");
    Args a;a.p[0]=q;a.p[1]=w;a.p[2]=pool;a.p[3]=score;a.pos=pos;a.n[0]=dim;a.n[1]=heads;a.n[2]=kpool;a.n[3]=stride;
    a.f[0]=1.f/std::sqrt(float(dim*heads));
    const gpu::metal::Access m[4]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_idx_score",a,s,int((pos+rows)/kpool),rows,32,{a.p,4,true,nullptr,m});
}
void idx_score_batch(void*,const float* q,const float* w,const float* pool,float* score,int stride,int dim,int heads,int kpool,int64_t pos,int rows,float*,size_t,void* s){idx_score(q,w,pool,score,stride,dim,heads,kpool,pos,rows,s);}
void idx_select(const float* score,int score_stride,int32_t* sel,int sel_stride,int top,int kpool,int64_t pos,int rows,void* s){
    Args a;a.p[0]=score;a.p[1]=sel;a.pos=pos;a.n[0]=score_stride;a.n[1]=sel_stride;a.n[2]=top;a.n[3]=kpool;
    const gpu::metal::Access m[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    run("poly_select",a,s,rows,1,32,{a.p,2,true,nullptr,m});
}
void dsa_attend(void*,const float* q,const uint16_t* cache,const int32_t* sel,int sel_stride,int top,int kpool,int64_t pos,int rows,int dense,float*,float*,int,float* out,int dim,int heads,float scale,void* s){
    if(dim<1 || dim>2048) throw std::invalid_argument("Metal latent attention dimension");
    Args a;a.p[0]=q;a.p[1]=cache;a.p[2]=sel;a.p[3]=out;a.pos=pos;a.n[0]=dim;a.n[1]=heads;a.n[2]=sel_stride;a.n[3]=top;a.n[4]=kpool;a.n[5]=dense;a.f[0]=scale;
    const gpu::metal::Access m[4]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sz[4]={4ULL*size_t(rows)*size_t(heads)*size_t(dim),0,0,4ULL*size_t(rows)*size_t(heads)*size_t(dim)};
    run("poly_dsa_attend",a,s,heads,rows,32,{a.p,4,true,nullptr,m,sz});
}
void dsv4_rope(const float* x,float* y,int dim,int heads,int off,int n_rot,const Rope& r,int64_t pos,int step,int rows,bool norm,float eps,bool back,void* s,const long long* at){
    if(dim<2 || dim>2048 || dim%2) throw std::invalid_argument("Metal DeepSeek rotary shape");
    Args a;a.p[0]=x;a.p[1]=y;a.p[2]=at;a.pos=pos;a.n[0]=dim;a.n[1]=heads;a.n[2]=off;a.n[3]=n_rot;a.n[4]=step;a.n[5]=norm;a.n[6]=back;rope_args(a,r);a.f[6]=eps;
    const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_dsv4_rope",a,s,heads,rows,256,{a.p,3,true,nullptr,m});
}
void dsv4_state(const float* kv,const float* score,const float* ape,float* ring_kv,float* ring_score,int ring,int width,int ratio,int64_t pos,int rows,void* s,const long long* at){
    Args a;a.p[0]=kv;a.p[1]=score;a.p[2]=ape;a.p[3]=ring_kv;a.p[4]=ring_score;a.p[5]=at;a.pos=pos;a.n[0]=width;a.n[1]=ring;a.n[2]=ratio;
    const gpu::metal::Access m[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_dsv4_state",a,s,grid(width),rows,256,{a.p,6,true,nullptr,m});
}
void dsv4_squeeze(const float* kv,const float* score,int ring,int dim,int ratio,bool overlap,const float* norm,float eps,const Rope& r,int n_rot,int64_t pos,int rows,uint16_t* cache,void* s,const long long* at){
    if(dim<32 || dim>1024 || dim%32) throw std::invalid_argument("Metal DeepSeek compressor shape");
    Args a;a.p[0]=kv;a.p[1]=score;a.p[2]=norm;a.p[3]=cache;a.p[4]=at;a.pos=pos;a.n[0]=dim;a.n[1]=ring;a.n[2]=ratio;a.n[3]=overlap;a.n[4]=n_rot;rope_args(a,r);a.f[6]=eps;
    const gpu::metal::Access m[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_dsv4_squeeze",a,s,rows,1,256,{a.p,5,true,nullptr,m});
}
void dsv4_idx_score(const float* q,const float* w,const uint16_t* keys,float* score,int stride,int dim,int heads,int ratio,int64_t pos,int rows,float scale,void* s,const long long* at,int room){
    if(dim!=128 || heads<1) throw std::invalid_argument("Metal DeepSeek indexer shape");
    Args a;a.p[0]=q;a.p[1]=w;a.p[2]=keys;a.p[3]=score;a.p[4]=at;a.pos=pos;a.n[0]=dim;a.n[1]=heads;a.n[2]=ratio;a.n[3]=stride;a.n[4]=1;a.f[0]=scale;
    const gpu::metal::Access m[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_idx_score",a,s,int((at?room:pos+rows)/ratio),rows,32,{a.p,5,true,nullptr,m});
}
void dsv4_select(const float* score,int stride,int32_t* sel,int sel_stride,int top,int ratio,int64_t pos,int rows,void* s,const long long* at){
    Args a;a.p[0]=score;a.p[1]=sel;a.p[2]=at;a.pos=pos;a.n[0]=stride;a.n[1]=sel_stride;a.n[2]=top;a.n[3]=ratio;a.n[4]=1;
    const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    run("poly_select",a,s,rows,1,32,{a.p,3,true,nullptr,m});
}
void dsv4_attend(const float* q,const uint16_t* raw,int ring,int window,const uint16_t* comp,int ratio,const int32_t* sel,int sel_stride,int top,const float* sinks,float* out,int dim,int heads,float scale,int64_t pos,int rows,void* s,const long long* at,int){
    if(dim<1 || dim>2048) throw std::invalid_argument("Metal DeepSeek attention dimension");
    Args a;a.p[0]=q;a.p[1]=raw;a.p[2]=comp;a.p[3]=sel;a.p[4]=sinks;a.p[5]=out;a.p[6]=at;a.pos=pos;a.n[0]=dim;a.n[1]=heads;a.n[2]=ring;a.n[3]=window;a.n[4]=ratio;a.n[5]=sel_stride;a.n[6]=top;a.f[0]=scale;
    const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sz[7]={4ULL*size_t(rows)*size_t(heads)*size_t(dim),0,0,0,0,4ULL*size_t(rows)*size_t(heads)*size_t(dim),at?16ULL*size_t(rows):0ULL};
    run("poly_dsv4_attend",a,s,heads,rows,32,{a.p,7,true,nullptr,m,sz});
}
void permute_groups(const float* x,float* y,int n,int groups,int rows,bool back,void* s){
    Args a;a.p[0]=x;a.p[1]=y;a.n[0]=n;a.n[1]=groups;a.n[2]=rows;a.n[3]=back;
    const gpu::metal::Access m[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sz[2]={4ULL*size_t(n)*size_t(groups)*size_t(rows),4ULL*size_t(n)*size_t(groups)*size_t(rows)};
    run("poly_permute",a,s,grid(n*groups*rows),1,256,{a.p,2,true,nullptr,m,sz});
}
static_assert(sizeof(MetalBellSlot) == (8 + 5 * kMetalBellMaxJobs) * 4);
static_assert(offsetof(MetalBellSlot, all_ids) == 8 * 4);
void metal_bell_ring(const void* const* table,const int32_t* ids,float* wts,const float* xn,
                     int32_t* bell_ids,MetalBellSlot* slot,float* bell_x,int il,int n,int n_used,int n_embd,
                     int tail_skip,float skip_weight,int route_top,void* s,int defer_from,
                     bool tail_renorm,const float* escale){
    if(n<=0 || n_used<=0 || n_embd<=0) return;
    if(n*n_used>kMetalBellMaxJobs) throw std::invalid_argument("metal_bell_ring: n * n_used exceeds kMetalBellMaxJobs");
    Args a;
    a.p[0]=table;a.p[1]=ids;a.p[2]=wts;a.p[3]=xn;a.p[4]=bell_ids;a.p[5]=slot;a.p[6]=bell_x;a.p[7]=escale;
    a.n[0]=il;a.n[1]=n;a.n[2]=n_used;a.n[3]=n_embd;a.n[4]=tail_skip;a.n[5]=route_top;
    a.n[6]=(defer_from>=0 && defer_from<n_used)?defer_from:n_used;
    a.n[7]=tail_renorm?1:0;
    a.f[0]=skip_weight;
    const gpu::metal::Access w_acc=tail_renorm?gpu::metal::Access::RW:gpu::metal::Access::R;
    const gpu::metal::Access m[8]={gpu::metal::Access::R,gpu::metal::Access::R,w_acc,
                                   gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,
                                   gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t rr=size_t(n)*size_t(n_used);
    const size_t x_b=4ULL*size_t(n)*size_t(n_embd);
    const size_t sz[8]={0ULL,4ULL*rr,4ULL*rr,x_b,4ULL*rr,sizeof(MetalBellSlot),x_b,0ULL};
    const size_t n_res=escale?8u:7u;
    run("poly_metal_bell_ring",a,s,1,1,256,{a.p,n_res,true,nullptr,m,sz});
}
void metal_bell_add(const MetalBellSlot* slot,const float* bell_cpu,float* fo,int total_floats,void* s,
                    const MetalBellSlot* prev_slot,const float* prev_bell_cpu_def){
    if(total_floats<=0) return;
    Args a;
    a.p[0]=slot;a.p[1]=bell_cpu;a.p[2]=fo;a.p[3]=prev_slot;a.p[4]=prev_bell_cpu_def;
    a.n[0]=total_floats;
    const size_t f_b=4ULL*size_t(total_floats);
    if(prev_slot && prev_bell_cpu_def){
        const gpu::metal::Access m[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW,
                                       gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sz[5]={sizeof(MetalBellSlot),f_b,f_b,sizeof(MetalBellSlot),f_b};
        run("poly_metal_bell_add",a,s,grid(total_floats),1,256,{a.p,5,true,nullptr,m,sz});
    } else {
        a.p[3]=nullptr;a.p[4]=nullptr;
        const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
        const size_t sz[3]={sizeof(MetalBellSlot),f_b,f_b};
        run("poly_metal_bell_add",a,s,grid(total_floats),1,256,{a.p,3,true,nullptr,m,sz});
    }
}
void metal_bell_add_q4_defer(const MetalBellSlot* slot,const float* bell_cpu,float* fo,
                             const MetalBellSlot* prev_slot,const float* prev_bell_cpu_def,
                             float* r,const float* prev_inj,int n_embd,int hc,int rows,void* s){
    if(rows<=0 || n_embd<=0 || hc<=0) return;
    if(!prev_slot || !prev_bell_cpu_def || !r || !prev_inj){
        metal_bell_add(slot,bell_cpu,fo,rows*n_embd,s,nullptr,nullptr);
        return;
    }
    Args a;
    a.p[0]=slot;a.p[1]=bell_cpu;a.p[2]=fo;a.p[3]=prev_slot;a.p[4]=prev_bell_cpu_def;a.p[5]=r;a.p[6]=prev_inj;
    a.n[0]=n_embd;a.n[1]=hc;a.n[2]=rows;
    const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW,
                                   gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW,
                                   gpu::metal::Access::R};
    const size_t f_b=4ULL*size_t(rows)*size_t(n_embd);
    const size_t sz[7]={sizeof(MetalBellSlot),f_b,f_b,sizeof(MetalBellSlot),f_b,
                        4ULL*size_t(rows)*size_t(hc)*size_t(n_embd),4ULL*size_t(rows)*size_t(hc)};
    run("poly_metal_bell_add_q4_defer",a,s,rows*hc,1,256,{a.p,7,true,nullptr,m,sz});
}
}
