// metal/poly_tests/mv_bench.cpp - one token's quantized products (poly_mul) on the shapes of a decode step: the experts
// of a token (8 of them, by expert ids) and a dense projection, for every type poly_mul has.  Not a test: run by hand.
//   poly_mv_bench [reps (at least; enough for 20 ms a column), default 200 [types "8,22,19,..." [shapes inkling|qwen|qwen4|rows16|rows_mpp|moe_batch|sweep|dense|prompt|many,
//                 default inkling and qwen [rounds, default 5]]]]
// inkling: Inkling 2 Mini (2,304 wide, experts of 2,304 x 1,152 with their gate and up in one call, downs of 1,152);
// qwen: Qwen3.6-35B-A3B (2,048 wide, experts of 2,048 x 512).  Each call reads other experts or another copy of the
// matrix than the last, so the weights come from memory.  Columns: "now" the engine's launch (native_mmvq_ids /
// native_mmvq); with MV_COMPARE=1 also the kernel on 1 and on 4 outputs a threadgroup ("_1" and ""), and the same
// from the type's block decoder ("deq", the dot every type had before).  Every round runs every column in turn and each
// column keeps its best round, so a Mac that is shared hurts them alike.  MV_OLD=path adds a column "old": the same
// launches on that quantized.metal, an earlier one with one output a threadgroup (NVFP4's NVFP4_ROWS, 4).
// MV_BENCH_CACHE=dir keeps the quantized weights there between runs.
#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <chrono>
#include <memory>
#include <random>
#include <sstream>
#include <string>
namespace k=strata::kernels;
namespace p=strata::poly;
namespace md=strata::poly::metal_detail;
static std::vector<unsigned char> make_quant_rows(int type,int ni,int no){   // the first 512 rows repeated
    const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
    const int sample=std::min(no,512);
    std::vector<unsigned char> head(rb*sample);
    if(type==40){
        std::mt19937 rng(40);
        for(size_t i=0;i<head.size();++i) head[i]=uint8_t(i%36<4?0x30+rng()%8:rng());
    }else{
        auto gt=ggml_type(type);ggml_quantize_init(gt);
        std::vector<float> wf(size_t(sample)*ni);
        for(size_t i=0;i<wf.size();++i) wf[i]=0.4f*std::sin(float(i)*0.37f+0.13f);
        std::vector<float> imp(ni,1.0f);
        ggml_quantize_chunk(gt,wf.data(),head.data(),0,sample,ni,imp.data());
    }
    std::vector<unsigned char> out(rb*no);
    for(int r=0;r<no;++r) std::memcpy(out.data()+size_t(r)*rb,head.data()+size_t(r%sample)*rb,rb);
    return out;
}
int main(int argc,char** argv){
    const int reps0=argc>1?std::atoi(argv[1]):200;
    constexpr int kMaxReps=5000;
    std::vector<int> types={8,22,19,42,16,14,12,40,2,3,6,7,10,11,13,17,18,20,21,23,29,39};
    if(argc>2){types.clear();std::stringstream ss(argv[2]);std::string t;while(std::getline(ss,t,','))if(!t.empty())types.push_back(std::stoi(t));}
    const std::string only=argc>3?argv[3]:"";
    const int rounds=argc>4?std::atoi(argv[4]):5;
    const char* cache=std::getenv("MV_BENCH_CACHE");
    const bool compare=std::getenv("MV_COMPARE")!=nullptr;
    const char* old=std::getenv("MV_OLD");
    struct Col{const char* head;const char* suffix;int nr;const char* lib;};   // nr 0: the engine's launch, -1: the old file's
    std::vector<Col> cols={{"now","",0,""}};
    if(old)cols.push_back({"old","",-1,"poly_mv_old"});
    if(compare)cols.insert(cols.end(),{{"dot 1","_1",1,"poly_mv_bench"},{"dot 4","",4,"poly_mv_bench"},{"deq 1","_deq1",1,"poly_mv_bench"},
                                       {"deq 4","_deq4",4,"poly_mv_bench"}});
    const std::string blocks="#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n"+
                             md::read_source(STRATA_POLY_QUANT_COMMON)+md::read_source(STRATA_POLY_DEQUANT_SOURCE);
    const std::string source=blocks+"#define MV_DEQ\n"+md::read_source(STRATA_POLY_QUANT_SOURCE);
    const std::string old_source=old?blocks+"#define NVFP4_ROWS 4\n"+md::read_source(old):"";
    g::Stream s;ck(g::stream_create(&s));g::metal::set_optimize(true);
    if(only=="planar_q8"){
        auto make_q8_rows=[](int ni,int no){
            const size_t rb=k::native_mmvq_weight_bytes(8,ni,1);
            const int sample=std::min(no,512);
            std::vector<unsigned char> head(rb*static_cast<size_t>(sample));
            ggml_quantize_init(GGML_TYPE_Q8_0);
            std::vector<float> wf(static_cast<size_t>(sample)*static_cast<size_t>(ni));
            for(size_t i=0;i<wf.size();++i) wf[i]=0.4f*std::sin(float(i)*0.37f+0.13f);
            std::vector<float> imp(static_cast<size_t>(ni),1.0f);
            ggml_quantize_chunk(GGML_TYPE_Q8_0,wf.data(),head.data(),0,sample,ni,imp.data());
            std::vector<unsigned char> out(rb*static_cast<size_t>(no));
            for(int r=0;r<no;++r) std::memcpy(out.data()+static_cast<size_t>(r)*rb,head.data()+static_cast<size_t>(r%sample)*rb,rb);
            return out;
        };
        struct Sh{const char* label; int ni,no;};
        const Sh shapes[]={
            {"wqkv_gate",2048,12288},
            {"wq",2048,8192},
            {"ssm_out/wo",4096,2048},
            {"sh_down",512,2048},
            {"wk/wv/sh_gu",2048,512},
            {"beta_alpha",2048,64},
            {"hc_down_inj",8192,260},
            {"hc_up",256,8192},
        };
        std::printf("%-12s %-14s %9s %9s %9s %9s %7s %8s\n",
                    "tensor","shape","gguf us","plan us","gguf GB/s","plan GB/s","ratio","max|d|");
        for(const Sh& sh:shapes){
            const size_t per=k::native_mmvq_weight_bytes(8,sh.ni,sh.no);
            const int copies=per>(64ull<<20)?1:std::clamp<int>(int((64ull<<20)/std::max<size_t>(per,1)),2,32);
            auto one=make_q8_rows(sh.ni,sh.no);
            std::vector<unsigned char> one_p(per);
            p::repack_q8_0_to_planar_cpu(one.data(),one_p.data(),sh.ni,sh.no);
            Buffer dw_g(per*static_cast<size_t>(copies));
            Buffer dw_p(per*static_cast<size_t>(copies));
            for(int e=0;e<copies;++e){
                ck(g::memcpy_sync(static_cast<unsigned char*>(dw_g.ptr)+per*static_cast<size_t>(e),one.data(),per,g::kHostToDevice));
                ck(g::memcpy_sync(static_cast<unsigned char*>(dw_p.ptr)+per*static_cast<size_t>(e),one_p.data(),per,g::kHostToDevice));
            }
            for(int rows:{1,2,4,8}){
                Buffer dx(values(static_cast<size_t>(rows)*static_cast<size_t>(sh.ni))),
                       q(k::native_q8_1_bytes(sh.ni,rows)),
                       y0(static_cast<size_t>(rows)*static_cast<size_t>(sh.no)*4),
                       y1(static_cast<size_t>(rows)*static_cast<size_t>(sh.no)*4);
                k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,rows,s);
                ck(g::stream_synchronize(s));
                auto run_gguf=[&](int i){
                    const void* w=static_cast<unsigned char*>(dw_g.ptr)+per*static_cast<size_t>(i%copies);
                    k::native_mmvq(8,w,q.ptr,y0.as(),sh.ni,sh.no,rows,s);
                };
                auto run_plan=[&](int i){
                    const void* w=static_cast<unsigned char*>(dw_p.ptr)+per*static_cast<size_t>(i%copies);
                    p::planar_q8_mmvq(w,q.ptr,y1.as(),sh.ni,sh.no,rows,s,p::metal_fast_math_enabled());
                };
                run_gguf(0); run_plan(0); ck(g::stream_synchronize(s));
                auto ref=y0.read(static_cast<size_t>(rows)*static_cast<size_t>(sh.no));
                auto got=y1.read(static_cast<size_t>(rows)*static_cast<size_t>(sh.no));
                float mdiff=0;
                for(size_t i=0;i<ref.size();++i) mdiff=std::max(mdiff,std::fabs(ref[i]-got[i]));
                int reps=std::max(20,std::min(reps0,300));
                const auto t0=std::chrono::steady_clock::now();
                for(int i=0;i<reps;++i) run_gguf(i);
                ck(g::stream_synchronize(s));
                const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                else if(us0>100000) reps=std::max(10,int(reps*40000.0/us0));
                double best[2]={1e30,1e30};
                for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                    if(v==0) run_gguf(0); else run_plan(0);
                    ck(g::stream_synchronize(s));
                    const auto a0=std::chrono::steady_clock::now();
                    for(int i=1;i<=reps;++i){ if(v==0) run_gguf(i); else run_plan(i); }
                    ck(g::stream_synchronize(s));
                    best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                }
                const double bytes=double(per)+double(k::native_q8_1_bytes(sh.ni,rows))+4.0*double(sh.no)*rows;
                char lb[32]; std::snprintf(lb,sizeof lb,"%dx%d r=%d",sh.ni,sh.no,rows);
                std::printf("%-12s %-14s %9.1f %9.1f %9.1f %9.1f %6.2fx %8.2e\n",
                            sh.label,lb,best[0],best[1],bytes/best[0]/1e3,bytes/best[1]/1e3,
                            best[0]/std::max(best[1],1e-9),mdiff);
                std::fflush(stdout);
            }
        }
        return 0;
    }
    if(only=="qwen4_bw2"){
        auto make_quant_rows=[](int type,int ni,int no){
            const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,512);
            std::vector<unsigned char> head(rb*sample);
            auto gt=ggml_type(type);ggml_quantize_init(gt);
            std::vector<float> wf(size_t(sample)*ni);
            for(size_t i=0;i<wf.size();++i) wf[i]=0.4f*std::sin(float(i)*0.37f+0.13f);
            std::vector<float> imp(ni,1.0f);
            ggml_quantize_chunk(gt,wf.data(),head.data(),0,sample,ni,imp.data());
            std::vector<unsigned char> out(rb*no);
            for(int r=0;r<no;++r) std::memcpy(out.data()+size_t(r)*rb,head.data()+size_t(r%sample)*rb,rb);
            return out;
        };
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Sh{int ni,no;};
        const Sh shapes_bw[]={{2048,248320},{2048,8192},{2048,4096},{2048,512},{2048,256},{8192,2048}};
        std::printf("%-8s %-18s %8s %8s %9s %9s %7s\n",
                    "type","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(int type:{14,13,12,8}){
            if(!want_type(type)) continue;
            for(const Sh& sh:shapes_bw){
                if(sh.no==256 && type!=8) continue;
                const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
                const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,32);
                auto one=make_quant_rows(type,sh.ni,sh.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                for(int rows:{1,2,3,4}){
                    if(sh.no==248320 && type==8) continue;
                    Buffer dx(values(size_t(rows)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,rows)),y(size_t(rows)*sh.no*4);
                    k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,rows,s);
                    ck(g::stream_synchronize(s));
                    auto run_one=[&](bool opt,int i){
                        g::metal::set_optimize(opt);
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        k::native_mmvq(type,w,q.ptr,y.as(),sh.ni,sh.no,rows,s);
                    };
                    run_one(false,0);ck(g::stream_synchronize(s));
                    auto ref=y.read(size_t(rows)*sh.no);
                    run_one(true,0);ck(g::stream_synchronize(s));
                    auto got=y.read(size_t(rows)*sh.no);
                    float top=0,mdiff=0;
                    for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
                    const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
                    int reps=std::max(10,std::min(reps0,200));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_one(true,i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(6,int(reps*40000.0/us0));
                    double best[2]={1e30,1e30};
                    for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                        if(v==0 && sh.no==248320 && rows>2){best[0]=0;continue;}
                        run_one(v!=0,0);ck(g::stream_synchronize(s));
                        const auto a0=std::chrono::steady_clock::now();
                        for(int i=1;i<=reps;++i) run_one(v!=0,i);
                        ck(g::stream_synchronize(s));
                        best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                    }
                    const double bytes=double(per)+double(k::native_q8_1_bytes(sh.ni,rows))+4.0*double(sh.no)*rows;
                    char lb[32];std::snprintf(lb,sizeof lb,"%d->%d r=%d",sh.ni,sh.no,rows);
                    std::printf("%-8s %-18s %8.1f %8.1f %9.2f %9.2f %7s\n",
                                ggml_type_name(ggml_type(type)),lb,best[0],best[1],
                                best[0]>0?bytes/best[0]/1e3:0.0,bytes/best[1]/1e3,ok?"OK":"FAIL");
                    std::fflush(stdout);
                }
            }
        }
        // Basic kernels: gemv_f32 (router 2048->256/512) & moe_sum (n=2048, used=8)
        std::printf("\n%-12s %-18s %8s %8s %9s %9s\n","basic","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s");
        for(int no_g:{256,512}){
            const int ni_g=2048;
            const size_t per=size_t(ni_g)*no_g*4;
            const int copies=16;
            Buffer dw(values(size_t(copies)*ni_g*no_g,0.2f));
            for(int rows:{1,2,3,4,8}){
                Buffer dx(values(size_t(rows)*ni_g,0.5f)),dy(size_t(rows)*no_g*4);
                auto run_g=[&](bool opt,int i){
                    g::metal::set_optimize(opt);
                    p::gemv_f32(dw.as()+size_t(i%copies)*ni_g*no_g,dx.as(),dy.as(),ni_g,no_g,no_g,rows,s);
                };
                int reps=200;
                double best[2]={1e30,1e30};
                for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                    run_g(v!=0,0);ck(g::stream_synchronize(s));
                    const auto a0=std::chrono::steady_clock::now();
                    for(int i=1;i<=reps;++i) run_g(v!=0,i);
                    ck(g::stream_synchronize(s));
                    best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                }
                const double bytes=double(per)+4.0*double(ni_g)*rows+4.0*double(no_g)*rows;
                char lb[32];std::snprintf(lb,sizeof lb,"%d->%d r=%d",ni_g,no_g,rows);
                std::printf("%-12s %-18s %8.1f %8.1f %9.2f %9.2f\n","gemv_f32",lb,best[0],best[1],
                            bytes/best[0]/1e3,bytes/best[1]/1e3);
            }
        }
        for(int rows:{1,2,4}){
            const int n_m=2048, used_m=8, copies=64;
            const size_t x_el=size_t(rows)*used_m*n_m;
            const size_t w_el=size_t(rows)*used_m;
            const size_t a_el=size_t(rows)*n_m;
            Buffer dx(values(copies*x_el,0.5f)), dw(values(copies*w_el,0.2f)), da(values(copies*a_el,0.1f));
            auto run_m=[&](bool opt,int i){
                g::metal::set_optimize(opt);
                const int c=i%copies;
                p::moe_sum(dx.as()+c*x_el,dw.as()+c*w_el,da.as()+c*a_el,n_m,used_m,rows,s);
            };
            int reps=400;
            double best[2]={1e30,1e30};
            for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                run_m(v!=0,0);ck(g::stream_synchronize(s));
                const auto a0=std::chrono::steady_clock::now();
                for(int i=1;i<=reps;++i) run_m(v!=0,i);
                ck(g::stream_synchronize(s));
                best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
            }
            const double bytes=4.0*(double(x_el)+double(w_el)+2.0*double(a_el));
            char lb[32];std::snprintf(lb,sizeof lb,"n=%d k=%d r=%d",n_m,used_m,rows);
            std::printf("%-12s %-18s %8.1f %8.1f %9.2f %9.2f\n","moe_sum",lb,best[0],best[1],
                        bytes/best[0]/1e3,bytes/best[1]/1e3);
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    // rows16: 4 to 16 tokens on Qwen4's dense shapes, as lin_raw launched them before (native_mmvq per chunk of at most
    // 8 tokens, "chunk8") and now (chunks of native_mmvq_max_rows(), "r16": one call of up to 16 rows where Apple10's
    // 16-row kernels take the matrix, column "max" 16; else the same launches as chunk8).  With autotune:
    // STRATA_METAL_MULR16=1 takes the large matrices they measured faster on, =all every shape they have a kernel
    // for; with =0, both columns are the same launches.  MV_ROWS16_SHAPES="2048x65536,..." measures those shapes, every type.
    if(only=="rows16"){
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Sh{int ni,no;};
        std::vector<Sh> shapes={{2048,12288},{2048,8192},{4096,2048},{2048,512},{512,2048},{256,8192},{2048,248320}};
        if(const char* e=std::getenv("MV_ROWS16_SHAPES")){
            shapes.clear();std::stringstream ss(e);std::string t;
            while(std::getline(ss,t,','))if(t.find('x')!=std::string::npos)shapes.push_back({std::stoi(t),std::stoi(t.substr(t.find('x')+1))});
        }
        const bool custom=std::getenv("MV_ROWS16_SHAPES")!=nullptr;
        std::printf("%-8s %-16s %4s %4s %9s %9s %10s %10s %7s %6s\n",
                    "type","shape","rows","max","chunk8 us","r16 us","chunk8GB/s","r16 GB/s","speedup","check");
        for(int type:{8,12,13,14,18,21,23}){
            if(!want_type(type)) continue;
            for(const Sh& sh:shapes){
                if(!custom && sh.no==248320 && type!=14) continue;
                if(sh.ni%int(ggml_blck_size(ggml_type(type)))) continue;
                const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
                const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,16);
                auto one=make_quant_rows(type,sh.ni,sh.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                const int maxr=16;
                Buffer dx(values(size_t(maxr)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,maxr)),
                       y0(size_t(maxr)*sh.no*4),y1(size_t(maxr)*sh.no*4);
                k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,maxr,s);
                ck(g::stream_synchronize(s));
                const size_t token=k::native_q8_1_bytes(sh.ni);
                const int max_rows=k::native_mmvq_max_rows(type,sh.ni,sh.no);
                for(int rows:{4,8,9,12,16}){
                    auto run_one=[&](int v,int i){
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        const int step=v==1?max_rows:8;
                        float* y=v==1?y1.as():y0.as();
                        for(int at=0;at<rows;at+=step)
                            k::native_mmvq(type,w,static_cast<unsigned char*>(q.ptr)+size_t(at)*token,y+size_t(at)*sh.no,
                                           sh.ni,sh.no,std::min(step,rows-at),s);
                    };
                    run_one(0,0);run_one(1,0);ck(g::stream_synchronize(s));
                    auto ref=y0.read(size_t(rows)*sh.no),got=y1.read(size_t(rows)*sh.no);
                    float top=0,mdiff=0;
                    for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
                    const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
                    int reps=std::max(10,std::min(reps0,200));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_one(0,i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(8,int(reps*40000.0/us0));
                    double best[2]={1e30,1e30};
                    for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                        run_one(v,0);ck(g::stream_synchronize(s));
                        const auto a0=std::chrono::steady_clock::now();
                        for(int i=1;i<=reps;++i) run_one(v,i);
                        ck(g::stream_synchronize(s));
                        best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                    }
                    const double bytes=double(per)+double(k::native_q8_1_bytes(sh.ni,rows))+4.0*double(sh.no)*rows;
                    char shs[32];std::snprintf(shs,sizeof shs,"%d->%d",sh.ni,sh.no);
                    std::printf("%-8s %-16s %4d %4d %9.1f %9.1f %10.2f %10.2f %6.2fx %6s\n",
                                ggml_type_name(ggml_type(type)),shs,rows,max_rows,best[0],best[1],
                                bytes/best[0]/1e3,bytes/best[1]/1e3,best[0]/best[1],ok?"OK":"FAIL");
                    std::fflush(stdout);
                }
            }
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    // rows_mpp: head-to-head dense micro-bench for rows in {4, 8, 12, 16}:
    //   1) native_mmvq (chunk8: current default / mma256 / IQ3_MMA depending on env)
    //   2) mulr16 (single launch for rows=12,16 when native_mmvq_max_rows == 16)
    //   3) Metal 4 MPP Mmq::mul (TM=16, TN=64, TK=64, SG=2) alone and with to_half conversion
    if(only=="rows_mpp"){
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Sh{int ni,no;};
        const Sh shapes[]={{2048,2048},{2048,8192},{2048,12288},{4096,2048},{2048,512},{2048,248320}};
        md::allow_mm_rows(true);
        md::set_mm_tile("16,64,64,2");
        p::Mmq mmq;
        std::printf("%-8s %-13s %3s %8s %7s %8s %7s %8s %8s %7s %7s %8s\n",
                    "type","shape","r","mmvq us","GB/s","r16 us","r16/mv","mpp us","mpp+h","GB/s","mv/mpp","max|d|");
        for(int type:{8,12,13,14,18,21}){
            if(!want_type(type)) continue;
            for(const Sh& sh:shapes){
                const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
                const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,16);
                auto one=make_quant_rows(type,sh.ni,sh.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                const int maxr=16;
                Buffer dx(values(size_t(maxr)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,maxr)),
                       xh(size_t(maxr)*sh.ni*2),
                       y_mv(size_t(maxr)*sh.no*4),y_r16(size_t(maxr)*sh.no*4),y_mpp(size_t(maxr)*sh.no*4);
                k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,maxr,s);
                md::to_half(dx.as(),xh.ptr,sh.ni,sh.ni,maxr,s);
                ck(g::stream_synchronize(s));
                const size_t token=k::native_q8_1_bytes(sh.ni);
                const int max_rows=k::native_mmvq_max_rows(type,sh.ni,sh.no);
                const bool have_mpp=md::mm_rows(sh.ni) && p::Mmq::fits(type,sh.no,sh.ni);
                for(int rows:{4,8,12,16}){
                    const bool have_r16=(rows>8 && max_rows==16);
                    auto run_mv=[&](int i){
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        for(int at=0;at<rows;at+=8)
                            k::native_mmvq(type,w,static_cast<unsigned char*>(q.ptr)+size_t(at)*token,
                                           y_mv.as()+size_t(at)*sh.no,sh.ni,sh.no,std::min(8,rows-at),s);
                    };
                    auto run_r16=[&](int i){
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        k::native_mmvq(type,w,q.ptr,y_r16.as(),sh.ni,sh.no,rows,s);
                    };
                    auto run_mpp=[&](int i,bool with_half){
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        if(with_half) md::to_half(dx.as(),xh.ptr,sh.ni,sh.ni,rows,s);
                        mmq.mul(w,type,sh.no,sh.ni,0,1,xh.ptr,nullptr,nullptr,rows,rows,y_mpp.as(),sh.no,s);
                    };
                    run_mv(0);
                    if(have_r16) run_r16(0);
                    if(have_mpp) run_mpp(0,true);
                    ck(g::stream_synchronize(s));
                    auto ref=y_mv.read(size_t(rows)*sh.no);
                    float mdiff=0;
                    if(have_r16){
                        auto g16=y_r16.read(size_t(rows)*sh.no);
                        for(size_t i=0;i<ref.size();++i) mdiff=std::max(mdiff,std::fabs(g16[i]-ref[i]));
                    }
                    if(have_mpp){
                        auto gmpp=y_mpp.read(size_t(rows)*sh.no);
                        for(size_t i=0;i<ref.size();++i) mdiff=std::max(mdiff,std::fabs(gmpp[i]-ref[i]));
                    }
                    int reps=std::max(10,std::min(reps0,200));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_mv(i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(8,int(reps*40000.0/us0));
                    double best[4]={1e30,1e30,1e30,1e30}; // 0:mv, 1:r16, 2:mpp, 3:mpp+h
                    for(int r=0;r<rounds;++r){
                        for(int v=0;v<4;++v){
                            if(v==1 && !have_r16) continue;
                            if((v==2 || v==3) && !have_mpp) continue;
                            if(v==0) run_mv(0); else if(v==1) run_r16(0); else run_mpp(0,v==3);
                            ck(g::stream_synchronize(s));
                            const auto a0=std::chrono::steady_clock::now();
                            for(int i=1;i<=reps;++i){
                                if(v==0) run_mv(i); else if(v==1) run_r16(i); else run_mpp(i,v==3);
                            }
                            ck(g::stream_synchronize(s));
                            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                        }
                    }
                    const double bytes_mv=double(per)+double(k::native_q8_1_bytes(sh.ni,rows))+4.0*double(sh.no)*rows;
                    const double bytes_mpp=double(per)+2.0*double(sh.ni)*rows+4.0*double(sh.no)*rows;
                    char shs[24];std::snprintf(shs,sizeof shs,"%d->%d",sh.ni,sh.no);
                    char r16s[16],r16r[16],mpps[16],mpphs[16],mppgb[16],mppr[16];
                    if(have_r16){
                        std::snprintf(r16s,sizeof r16s,"%8.1f",best[1]);
                        std::snprintf(r16r,sizeof r16r,"%6.2fx",best[0]/best[1]);
                    }else{
                        std::snprintf(r16s,sizeof r16s,"%8s","-");
                        std::snprintf(r16r,sizeof r16r,"%7s","-");
                    }
                    if(have_mpp){
                        std::snprintf(mpps,sizeof mpps,"%8.1f",best[2]);
                        std::snprintf(mpphs,sizeof mpphs,"%8.1f",best[3]);
                        std::snprintf(mppgb,sizeof mppgb,"%7.1f",bytes_mpp/best[3]/1e3);
                        std::snprintf(mppr,sizeof mppr,"%6.2fx",best[0]/best[3]);
                    }else{
                        std::snprintf(mpps,sizeof mpps,"%8s","-");
                        std::snprintf(mpphs,sizeof mpphs,"%8s","-");
                        std::snprintf(mppgb,sizeof mppgb,"%7s","-");
                        std::snprintf(mppr,sizeof mppr,"%7s","-");
                    }
                    std::printf("%-8s %-13s %3d %8.1f %7.1f %s %s %s %s %s %s %8.2e\n",
                                ggml_type_name(ggml_type(type)),shs,rows,best[0],bytes_mv/best[0]/1e3,
                                r16s,r16r,mpps,mpphs,mppgb,mppr,mdiff);
                    std::fflush(stdout);
                }
            }
        }
        md::set_mm_tile(nullptr);
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    // moe_batch: grouped MoE micro-bench for count={64,128,256} (rows=8,16,32 x top-8 across 256 experts, Zipfian)
    // comparing ungrouped vs grouped (k1g / k1g_mma) on Gate+Up+SwiGLU->Q8_1 (2048->512) and Down (512->2048).
    if(only=="moe_batch"){
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        constexpr int n_exp=256, n_used=8, n_sets=8;
        // Precompute Zipfian cumulative distribution over 256 experts (exponent 0.8)
        std::vector<double> cdf(n_exp);
        double csum=0;
        for(int e=0;e<n_exp;++e){ csum+=1.0/std::pow(double(e+1),0.8); cdf[e]=csum; }
        for(int e=0;e<n_exp;++e) cdf[e]/=csum;
        auto gen_zipf_ids=[&](int count,uint32_t seed){
            std::mt19937 rng(seed);
            std::uniform_real_distribution<double> u01(0.0,1.0);
            std::vector<int32_t> out((size_t) count);
            const int n_tok=count/n_used;
            for(int t=0;t<n_tok;++t){
                int picked[n_used];
                for(int k=0;k<n_used;++k){
                    int e=0;
                    for(int tries=0;tries<64;++tries){
                        double u=u01(rng);
                        e=int(std::lower_bound(cdf.begin(),cdf.end(),u)-cdf.begin());
                        if(e>=n_exp) e=n_exp-1;
                        bool dup=false;
                        for(int j=0;j<k;++j) if(picked[j]==e){ dup=true; break; }
                        if(!dup) break;
                    }
                    picked[k]=e;
                    out[size_t(t*n_used+k)]=e;
                }
            }
            return out;
        };
        std::printf("%-8s %-7s %4s %5s %4s %9s %9s %9s %7s %8s\n",
                    "type","op","rows","cnt","uniq","ungrp us","grp us","grp GB/s","ratio","max|d|");
        for(int type:{12,13,14,18,21}){
            if(!want_type(type)) continue;
            const int ni_gu=2048, n_ff=512, ni_dn=512, no_dn=2048;
            const size_t gu_half=k::native_mmvq_weight_bytes(type,ni_gu,n_ff);
            const size_t gu_per=2*gu_half;
            const size_t dn_per=k::native_mmvq_weight_bytes(type,ni_dn,no_dn);
            auto one_gu=make_quant_rows(type,ni_gu,2*n_ff);
            auto one_dn=make_quant_rows(type,ni_dn,no_dn);
            Buffer dw_gu(gu_per*n_exp), dw_dn(dn_per*n_exp);
            std::vector<const void*> tab_gu_h(n_exp), tab_dn_h(n_exp);
            for(int e=0;e<n_exp;++e){
                unsigned char* pg=static_cast<unsigned char*>(dw_gu.ptr)+size_t(e)*gu_per;
                unsigned char* pd=static_cast<unsigned char*>(dw_dn.ptr)+size_t(e)*dn_per;
                ck(g::memcpy_sync(pg,one_gu.data(),gu_per,g::kHostToDevice));
                ck(g::memcpy_sync(pd,one_dn.data(),dn_per,g::kHostToDevice));
                tab_gu_h[e]=pg; tab_dn_h[e]=pd;
            }
            Buffer tab_gu(size_t(n_exp)*sizeof(void*)), tab_dn(size_t(n_exp)*sizeof(void*));
            tab_gu.put(tab_gu_h.data(),size_t(n_exp)*sizeof(void*));
            tab_dn.put(tab_dn_h.data(),size_t(n_exp)*sizeof(void*));
            Buffer dgrp(k::kMmvqIdsGroupBytes);

            const bool can_gu=p::native_mmvq_ids_gu_swiglu_q8_supported(type);
            for(int count:{64,128,256}){
                const int n_tok=count/n_used;
                std::vector<int32_t> all_ids(size_t(n_sets)*size_t(count));
                int uniq0=0;
                for(int st=0;st<n_sets;++st){
                    auto ids_s=gen_zipf_ids(count,uint32_t(type*1009+count*37+st));
                    std::memcpy(all_ids.data()+size_t(st)*size_t(count),ids_s.data(),size_t(count)*4);
                    if(st==0){
                        std::sort(ids_s.begin(),ids_s.end());
                        uniq0=int(std::unique(ids_s.begin(),ids_s.end())-ids_s.begin());
                    }
                }
                Buffer di(all_ids.size()*4);
                di.put(all_ids.data(),all_ids.size()*4);

                // 1) Fused Gate+Up+SwiGLU -> Q8_1
                if(can_gu){
                    Buffer dx(values(size_t(n_tok)*ni_gu,0.6f)), qx(k::native_q8_1_bytes(ni_gu,n_tok));
                    k::native_quantize_q8_1(dx.as(),qx.ptr,ni_gu,n_tok,s);
                    const size_t qout_b=k::native_q8_1_bytes(n_ff,count);
                    Buffer qout0(qout_b), qout1(qout_b);
                    ck(g::stream_synchronize(s));
                    auto run_gu=[&](bool grp,int i){
                        const int32_t* idp=di.as<int32_t>()+size_t(i%n_sets)*size_t(count);
                        if(grp) k::native_mmvq_ids_group(idp,count,dgrp.ptr,s);
                        p::MmvqIdsGuSwiglu gu{tab_gu.as<const void*>(),idp,0,gu_half,qx.ptr,
                                              k::native_q8_1_bytes(ni_gu),n_used,
                                              grp?qout1.ptr:qout0.ptr,grp?dgrp.ptr:nullptr,grp};
                        p::native_mmvq_ids_gu_swiglu_q8(type,gu,count,ni_gu,n_ff,s);
                    };
                    run_gu(false,0); run_gu(true,0); ck(g::stream_synchronize(s));
                    auto b0=qout0.read<unsigned char>(qout_b), b1=qout1.read<unsigned char>(qout_b);
                    float mdiff=0;
                    for(size_t i=0;i<size_t(count)*n_ff;++i){
                        _Float16 d0,d1;
                        std::memcpy(&d0,b0.data()+(i/32)*36,2); std::memcpy(&d1,b1.data()+(i/32)*36,2);
                        const float v0=float(d0)*reinterpret_cast<int8_t*>(b0.data())[(i/32)*36+4+i%32];
                        const float v1=float(d1)*reinterpret_cast<int8_t*>(b1.data())[(i/32)*36+4+i%32];
                        mdiff=std::max(mdiff,std::fabs(v0-v1));
                    }
                    int reps=std::max(10,std::min(reps0,100));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_gu(true,i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(6,int(reps*40000.0/us0));
                    double best[2]={1e30,1e30};
                    for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                        run_gu(v!=0,0); ck(g::stream_synchronize(s));
                        const auto a0=std::chrono::steady_clock::now();
                        for(int i=1;i<=reps;++i) run_gu(v!=0,i);
                        ck(g::stream_synchronize(s));
                        best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                    }
                    const double bytes=double(gu_per)*uniq0+double(k::native_q8_1_bytes(ni_gu,n_tok))+double(qout_b);
                    std::printf("%-8s %-7s %4d %5d %4d %9.1f %9.1f %9.1f %6.2fx %8.2e\n",
                                ggml_type_name(ggml_type(type)),"gu_q8",n_tok,count,uniq0,
                                best[0],best[1],bytes/best[1]/1e3,best[0]/best[1],mdiff);
                    std::fflush(stdout);
                }

                // 2) Down projection (512 -> 2048)
                {
                    Buffer dx(values(size_t(count)*ni_dn,0.6f)), qx(k::native_q8_1_bytes(ni_dn,count));
                    k::native_quantize_q8_1(dx.as(),qx.ptr,ni_dn,count,s);
                    Buffer y0(size_t(count)*no_dn*4), y1(size_t(count)*no_dn*4);
                    ck(g::stream_synchronize(s));
                    auto run_dn=[&](bool grp,int i){
                        const int32_t* idp=di.as<int32_t>()+size_t(i%n_sets)*size_t(count);
                        if(grp) k::native_mmvq_ids_group(idp,count,dgrp.ptr,s);
                        k::MmvqIds a{tab_dn.as<const void*>(),idp,0,qx.ptr,k::native_q8_1_bytes(ni_dn),1,
                                     grp?y1.as():y0.as(),size_t(no_dn),false,grp?dgrp.ptr:nullptr,grp};
                        k::native_mmvq_ids(type,a,count,ni_dn,no_dn,s);
                    };
                    run_dn(false,0); run_dn(true,0); ck(g::stream_synchronize(s));
                    auto r0=y0.read(size_t(count)*no_dn), r1=y1.read(size_t(count)*no_dn);
                    float mdiff=0;
                    for(size_t i=0;i<r0.size();++i) mdiff=std::max(mdiff,std::fabs(r0[i]-r1[i]));
                    int reps=std::max(10,std::min(reps0,100));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_dn(true,i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(6,int(reps*40000.0/us0));
                    double best[2]={1e30,1e30};
                    for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                        run_dn(v!=0,0); ck(g::stream_synchronize(s));
                        const auto a0=std::chrono::steady_clock::now();
                        for(int i=1;i<=reps;++i) run_dn(v!=0,i);
                        ck(g::stream_synchronize(s));
                        best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                    }
                    const double bytes=double(dn_per)*uniq0+double(k::native_q8_1_bytes(ni_dn,count))+4.0*double(no_dn)*count;
                    std::printf("%-8s %-7s %4d %5d %4d %9.1f %9.1f %9.1f %6.2fx %8.2e\n",
                                ggml_type_name(ggml_type(type)),"down",n_tok,count,uniq0,
                                best[0],best[1],bytes/best[1]/1e3,best[0]/best[1],mdiff);
                    std::fflush(stdout);
                }
            }
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    if(only=="qwen4"){
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Q4Dense{int type;int ni,no,rows;};
        const Q4Dense dense_cases[]={
            {13,2048,6144,1},{13,2048,6144,2},{13,2048,6144,4},
            {13,2048,12288,1},{13,2048,12288,2},
            {14,2048,248320,1},{14,2048,248320,2},
            {14,2048,4096,1},{14,2048,4096,2},
            {14,4096,2048,1},{14,4096,2048,2},
            {12,2048,6144,1},{12,2048,6144,2},{12,2048,6144,4},
            {12,2048,248320,1},{12,2048,248320,2},
        };
        std::printf("%-10s %-20s %8s %8s %9s %9s %7s\n",
                    "type","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(const Q4Dense& c:dense_cases){
            if(!want_type(c.type)) continue;
            const size_t per=k::native_mmvq_weight_bytes(c.type,c.ni,c.no);
            // Target ~40 MiB across copies to flush M4 SLC; keep copies=1 for large LM head (>64 MiB).
            const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,16);
            auto one=make_quant_rows(c.type,c.ni,c.no);
            Buffer dw(per*copies);
            for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
            Buffer dx(values(size_t(c.rows)*c.ni)),q(k::native_q8_1_bytes(c.ni,c.rows)),y(size_t(c.rows)*c.no*4);
            k::native_quantize_q8_1(dx.as(),q.ptr,c.ni,c.rows,s);
            ck(g::stream_synchronize(s));
            auto run_one=[&](bool opt,int i){
                g::metal::set_optimize(opt);
                const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                k::native_mmvq(c.type,w,q.ptr,y.as(),c.ni,c.no,c.rows,s);
            };
            // Warmup & parity check opt=0 vs opt=1
            run_one(false,0);ck(g::stream_synchronize(s));
            auto ref=y.read(size_t(c.rows)*c.no);
            run_one(true,0);ck(g::stream_synchronize(s));
            auto got=y.read(size_t(c.rows)*c.no);
            float top=0,mdiff=0;
            for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
            const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
            // Calibrate reps to >=25 ms
            int reps=std::max(10,std::min(reps0,200));
            const auto t0=std::chrono::steady_clock::now();
            for(int i=0;i<reps;++i) run_one(true,i);
            ck(g::stream_synchronize(s));
            const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
            else if(us0>100000) reps=std::max(8,int(reps*40000.0/us0));
            double best[2]={1e30,1e30};
            for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                run_one(v!=0,0);ck(g::stream_synchronize(s));
                const auto a0=std::chrono::steady_clock::now();
                for(int i=1;i<=reps;++i) run_one(v!=0,i);
                ck(g::stream_synchronize(s));
                best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
            }
            const double bytes=double(per)+double(k::native_q8_1_bytes(c.ni,c.rows))+4.0*double(c.no)*c.rows;
            char sh[32];std::snprintf(sh,sizeof sh,"%d->%d r=%d",c.ni,c.no,c.rows);
            std::printf("%-10s %-20s %8.1f %8.1f %9.2f %9.2f %7s\n",
                        ggml_type_name(ggml_type(c.type)),sh,best[0],best[1],
                        bytes/best[0]/1e3,bytes/best[1]/1e3,ok?"OK":"FAIL");
            std::fflush(stdout);
        }
        // MoE k1 (count=8, [512->2048] down & [2048->512] gate/up)
        std::printf("\n%-10s %-20s %8s %8s %9s %9s %7s\n",
                    "type","moe shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(int type:{17,22,18,12,21,16}){
            if(!want_type(type)) continue;
            if((type==21 || type==16) && !strata::poly::native_mmvq_ids_gu_swiglu_q8_supported(type)) continue;
            struct MoeCase{const char* tag;int ni,no,count;};
            const MoeCase mcs[]={
                {"k1 512->2048 c=8",512,2048,8},
                {"k1 2048->512 c=8",2048,512,8},
            };
            for(const MoeCase& mc:mcs){
                const size_t per=k::native_mmvq_weight_bytes(type,mc.ni,mc.no);
                const int copies=std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),16,128);
                auto one=make_quant_rows(type,mc.ni,mc.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                std::vector<const void*> table(copies);
                for(int e=0;e<copies;++e) table[e]=static_cast<unsigned char*>(dw.ptr)+per*e;
                Buffer tab(copies*sizeof(void*)),di(size_t(kMaxReps+2)*mc.count*4);
                tab.put(table.data(),copies*sizeof(void*));
                std::vector<int32_t> ids(size_t(kMaxReps+2)*mc.count);
                for(size_t i=0;i<ids.size();++i) ids[i]=int((i*13+(i/mc.count)*7)%copies);
                di.put(ids.data(),ids.size()*4);
                Buffer dx(values(size_t(mc.count)*mc.ni)),q(k::native_q8_1_bytes(mc.ni,mc.count));
                k::native_quantize_q8_1(dx.as(),q.ptr,mc.ni,mc.count,s);
                Buffer y(size_t(mc.count)*mc.no*4);
                ck(g::stream_synchronize(s));
                auto run_moe=[&](bool opt,int i){
                    g::metal::set_optimize(opt);
                    k::MmvqIds a{tab.as<const void*>(),di.as<int32_t>()+size_t(i)*mc.count,0,q.ptr,
                                 k::native_q8_1_bytes(mc.ni),1,y.as(),size_t(mc.no)};
                    k::native_mmvq_ids(type,a,mc.count,mc.ni,mc.no,s);
                };
                run_moe(false,0);ck(g::stream_synchronize(s));
                auto ref=y.read(size_t(mc.count)*mc.no);
                run_moe(true,0);ck(g::stream_synchronize(s));
                auto got=y.read(size_t(mc.count)*mc.no);
                float top=0,mdiff=0;
                for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
                const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
                int reps=std::max(50,reps0);
                const auto t0=std::chrono::steady_clock::now();
                for(int i=0;i<reps;++i) run_moe(true,i);
                ck(g::stream_synchronize(s));
                const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                double best[2]={1e30,1e30};
                for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                    run_moe(v!=0,0);ck(g::stream_synchronize(s));
                    const auto a0=std::chrono::steady_clock::now();
                    for(int i=1;i<=reps;++i) run_moe(v!=0,i);
                    ck(g::stream_synchronize(s));
                    best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                }
                const double bytes=double(per)*mc.count+double(k::native_q8_1_bytes(mc.ni,mc.count))+4.0*double(mc.no)*mc.count;
                std::printf("%-10s %-20s %8.1f %8.1f %9.2f %9.2f %7s\n",
                            ggml_type_name(ggml_type(type)),mc.tag,best[0],best[1],
                            bytes/best[0]/1e3,bytes/best[1]/1e3,ok?"OK":"FAIL");
                std::fflush(stdout);
            }
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    struct Shape{const char* model;const char* name;int ni,no,used,copies,xr=1;};   // used 0: a dense matrix; xr: the rows of x
    const Shape ink[]={{"inkling","experts gate|up",2304,2304,8,64},{"inkling","experts down",1152,2304,8,64},
                       {"inkling","dense 2304->4096",2304,4096,0,32},{"inkling","dense 4096->2304",4096,2304,0,32}};
    const Shape qwen[]={{"qwen","experts gate|up",2048,1024,8,128},{"qwen","experts down",512,2048,8,128},
                        {"qwen","dense 2048->4096",2048,4096,0,32}};
    std::vector<Shape> shapes;
    if(only=="sweep")shapes={ink[0],ink[1],ink[2],qwen[1]};
    if(only=="dense")shapes={ink[2],ink[3],qwen[2]};
    // a short prompt's launches (lin() takes up to 8 tokens a launch below 32): LFM2.5's dense matrices on 8 tokens and
    // its experts on 20 tokens of 4 experts
    if(only=="prompt")shapes={{"lfm2.5","dense 2048->6144 x8",2048,6144,0,16,8},{"lfm2.5","dense 6144->2048 x8",6144,2048,0,16,8},
                              {"lfm2.5","dense 2048->2048 x8",2048,2048,0,16,8},{"lfm2.5","experts x80",2048,1536,80,64,20}};
    if(only.empty()||only=="inkling")shapes.insert(shapes.end(),std::begin(ink),std::end(ink));
    if(only.empty()||only=="qwen")shapes.insert(shapes.end(),std::begin(qwen),std::end(qwen));
    std::printf("%-8s %-18s %-8s","model","shape","type");
    for(const Col& c:cols)std::printf(" %8s",c.head);
    std::printf("  GB/s now (us)\n");
    for(const Shape& sh:shapes)for(int type:types){
        if(!k::native_mmvq_supported(type) || sh.ni%int(ggml_blck_size(ggml_type(type)))) continue;
        const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
        std::vector<unsigned char> one(per);std::mt19937 rng(1);
        const std::string file=cache?std::string(cache)+"/"+std::to_string(type)+"_"+std::to_string(sh.ni)+"_"+std::to_string(sh.no):"";
        FILE* f=cache?std::fopen(file.c_str(),"rb"):nullptr;
        if(f && std::fread(one.data(),1,per,f)==per) std::fclose(f);
        else {
            if(f) std::fclose(f);
            if(type==40){for(size_t i=0;i<per;++i)one[i]=uint8_t(i%36<4?0x30+rng()%8:rng());}
            else{auto t=ggml_type(type);ggml_quantize_init(t);std::vector<float> w(size_t(sh.no)*sh.ni);for(size_t i=0;i<w.size();++i)w[i]=std::sin(i*.37f);
                 std::vector<float> imp(sh.ni,1);ggml_quantize_chunk(t,w.data(),one.data(),0,sh.no,sh.ni,imp.data());}
            if(cache && (f=std::fopen(file.c_str(),"wb"))){std::fwrite(one.data(),1,per,f);std::fclose(f);}
        }
        Buffer dw(per*sh.copies);for(int e=0;e<sh.copies;++e)ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
        std::vector<const void*> table(sh.copies);for(int e=0;e<sh.copies;++e)table[e]=static_cast<unsigned char*>(dw.ptr)+per*e;
        const int used=std::max(sh.used,1);
        Buffer tab(sh.copies*sizeof(void*)),di(size_t(kMaxReps+1)*used*4),dx(values(size_t(sh.xr)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,sh.xr)),
               y(std::max(used,sh.xr)*sh.no*4);
        tab.put(table.data(),sh.copies*sizeof(void*));
        k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,sh.xr,s);
        std::vector<int32_t> ids(size_t(kMaxReps+1)*used);for(size_t r=0;r<ids.size();++r)ids[r]=int((r*13+r/used*5)%sh.copies);
        di.put(ids.data(),ids.size()*4);
        auto call=[&](const Col& c,int i){
            if(!c.nr){
                if(sh.used){k::MmvqIds a{tab.as<const void*>(),di.as<int32_t>()+size_t(i)*used,0,q.ptr,k::native_q8_1_bytes(sh.ni),used/sh.xr,y.as(),size_t(sh.no)};k::native_mmvq_ids(type,a,used,sh.ni,sh.no,s);}
                else k::native_mmvq(type,table[ids[size_t(i)*used]],q.ptr,y.as(),sh.ni,sh.no,sh.xr,s);
                return;
            }
            md::QArgs a;a.p[1]=q.ptr;a.p[2]=y.ptr;a.ni=sh.ni;a.no=sh.no;a.rows=sh.used?used:sh.xr;a.xstride=k::native_q8_1_bytes(sh.ni);a.ystride=sh.no;
            if(sh.used){a.p[0]=tab.ptr;a.p[3]=di.as<int32_t>()+size_t(i)*used;a.every=used/sh.xr;a.kind=1;}
            else a.p[0]=table[ids[size_t(i)*used]];
            const std::string name="poly_mul_"+std::string(md::quant_name(type))+c.suffix;
            const int nr=c.nr>0?c.nr:type==40?4:1;
            md::dispatch(c.lib,c.nr>0?source:old_source,name.c_str(),a,s,{uint32_t((sh.no+nr-1)/nr),uint32_t(a.rows),1},32,
                         {a.p,6,true,sh.used?a.p[0]:nullptr});
        };
        // enough calls for 20 ms a column: a short burst left the GPU's clocks low and the times twice as far apart
        int reps=reps0;
        std::vector<double> first_us(cols.size());   // each column's first call, its pipeline made then (MV_FIRST=1 prints them)
        {
            const auto f0=std::chrono::steady_clock::now();
            call(cols[0],0);ck(g::stream_synchronize(s));
            first_us[0]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-f0).count();
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=reps;++i)call(cols[0],i);
            ck(g::stream_synchronize(s));
            const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if(us<20000)reps=std::min(kMaxReps,int(reps*20000/us)+1);
        }
        std::vector<double> best(cols.size(),1e30);
        std::vector<float> first;std::string wrong;   // each column's first call against the engine's: the same sums
        for(int round=0;round<rounds;++round)for(size_t v=0;v<cols.size();++v){
            const auto f0=std::chrono::steady_clock::now();
            call(cols[v],0);ck(g::stream_synchronize(s));
            if(!round && v)first_us[v]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-f0).count();
            if(!round){
                auto out=y.read(size_t(std::max(used,sh.xr))*sh.no);
                if(!v)first=out;
                else{float top=0,d=0;for(size_t i=0;i<out.size();++i){top=std::max(top,std::fabs(first[i]));d=std::max(d,std::fabs(out[i]-first[i]));}
                     if(!(d<=1e-4f*top))wrong+=std::string(" WRONG ")+cols[v].head;}
            }
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=reps;++i)call(cols[v],i);
            ck(g::stream_synchronize(s));
            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps);
        }
        std::printf("%-8s %-18s %-8s",sh.model,sh.name,ggml_type_name(ggml_type(type)));
        for(double b:best)std::printf(" %8.1f",b);
        std::printf("  %7.1f%s",double(per)*used/best[0]/1e3,wrong.c_str());
        if(std::getenv("MV_FIRST")){std::printf("  first calls");for(double f:first_us)std::printf(" %.0f",f);}
        std::printf("\n");
        std::fflush(stdout);
    }
    // Inkling 2's q, k, v, relative positions' and gate's products of a token (3072, 1024, 1024, 384, 3072 outputs of
    // 2304, three inputs): one native_mmvq_many() against five native_mmvq() calls, 32 copies of the five in turn
    if(only.empty()||only=="inkling"||only=="many")for(int type:types){
        constexpr int ni=2304,copies=32;const int outs[5]={3072,1024,1024,384,3072};
        if(!k::native_mmvq_supported(type)||ni%int(ggml_blck_size(ggml_type(type))))continue;
        std::vector<std::unique_ptr<Buffer>> mats,ys;size_t bytes=0;
        for(int j=0;j<5;++j){
            const size_t per=k::native_mmvq_weight_bytes(type,ni,outs[j]);bytes+=per;
            std::vector<unsigned char> w(per);std::mt19937 rng(j);for(size_t i=0;i<per;++i)w[i]=uint8_t(rng());
            if(type!=40)for(size_t b=0;b<per/ggml_type_size(ggml_type(type));++b){   // the blocks' leading half scale, if any, a small one
                unsigned char* blk=w.data()+b*ggml_type_size(ggml_type(type));blk[0]=0;blk[1]=0x20;}
            mats.push_back(std::make_unique<Buffer>(per*copies));
            for(int c=0;c<copies;++c)ck(g::memcpy_sync(static_cast<unsigned char*>(mats.back()->ptr)+per*c,w.data(),per,g::kHostToDevice));
            ys.push_back(std::make_unique<Buffer>(outs[j]*4));
        }
        Buffer dx(values(3*ni)),q(3*k::native_q8_1_bytes(ni));k::native_quantize_q8_1(dx.as(),q.ptr,ni,3,s);
        auto call=[&](bool many,int i){
            k::NativeMmvqMany m{};m.count=5;
            for(int j=0;j<5;++j){m.w[j]=static_cast<unsigned char*>(mats[j]->ptr)+k::native_mmvq_weight_bytes(type,ni,outs[j])*(i%copies);
                                 m.x_q8_1[j]=static_cast<unsigned char*>(q.ptr)+(j<3?j:0)*k::native_q8_1_bytes(ni);m.y[j]=ys[j]->as();m.n_out[j]=outs[j];}
            if(many)k::native_mmvq_many(type,m,ni,s);
            else for(int j=0;j<5;++j)k::native_mmvq(type,m.w[j],m.x_q8_1[j],m.y[j],ni,outs[j],1,s);
        };
        double best[2]={1e30,1e30};const int n=400;
        for(int round=0;round<rounds;++round)for(int v=0;v<2;++v){
            call(v,0);ck(g::stream_synchronize(s));
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=n;++i)call(v,i);
            ck(g::stream_synchronize(s));
            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/n);
        }
        std::printf("inkling  attention q|k|v|rel|gate %-8s  five native_mmvq %6.1f us, native_mmvq_many %6.1f us  (%.1f MB)\n",
                    ggml_type_name(ggml_type(type)),best[0],best[1],bytes/1e6);
        std::fflush(stdout);
    }
    ck(g::stream_destroy(s));ggml_quantize_free();return 0;
}
