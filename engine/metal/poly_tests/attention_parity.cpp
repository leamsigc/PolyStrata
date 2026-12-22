#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
namespace p=strata::poly;
int main(int argc,char** argv){
    bool bench_flash128=false;
    for(int i=1;i<argc;++i) if(std::strcmp(argv[i],"--bench-flash128")==0) bench_flash128=true;
    int bad=0; g::Stream s;ck(g::stream_create(&s));
    bool bench_attn256=false;
    for(int ai=1;ai<argc;++ai) if(std::strcmp(argv[ai],"--bench-attn256")==0) bench_attn256=true;
    if(bench_attn256){
        const char* fast_env=std::getenv("STRATA_METAL_ATTN256_FAST");
        const auto& topo=p::metal_detail::hw_topo();
        std::printf("attn256_bench device=\"%s\" gpu_cores=%d STRATA_METAL_ATTN256_FAST=%s\n",
                    topo.device_name.c_str(),topo.gpu_cores,fast_env?fast_env:"unset(default=1)");
        constexpr int dim=256,heads=16,kv=4,n=kv*dim;
        constexpr int max_total=12804;
        auto ksrc=values(size_t(max_total)*n),vsrc=values(size_t(max_total)*n,.63f),
             qsrc=values(size_t(4)*heads*dim,.42f);
        Buffer dk(ksrc),dv(vsrc),dq(qsrc),
               kf16(size_t(max_total)*n*2),vf16(size_t(max_total)*n*2),
               kq8(size_t(max_total)*n),vq8(size_t(max_total)*n),
               ks(size_t(max_total)*(n/32)*2),vs(size_t(max_total)*(n/32)*2),
               out(size_t(4)*heads*dim*4);
        p::store_f16(dk.as(),kf16.as<uint16_t>(),n,0,max_total,s);
        p::store_f16(dv.as(),vf16.as<uint16_t>(),n,0,max_total,s);
        p::store_q8(dk.as(),kq8.as<int8_t>(),ks.as<uint16_t>(),n,0,max_total,s);
        p::store_q8(dv.as(),vq8.as<int8_t>(),vs.as<uint16_t>(),n,0,max_total,s);
        ck(g::stream_synchronize(s));
        const bool prev_opt=g::metal::optimize();
        g::metal::set_optimize(true);
        struct BenchCase { const char* tag; int keys; int rows; int window; int ring; int pos; };
        const BenchCase cases[]={
            {"swa_lin     ",   512, 1,   0,    0,   511},
            {"swa_ring    ",   512, 1, 512, 1536,  2048},
            {"swa_lin     ",   512, 2,   0,    0,   510},
            {"swa_ring    ",   512, 2, 512, 1536,  2048},
            {"swa_lin     ",   512, 4,   0,    0,   508},
            {"swa_ring    ",   512, 4, 512, 1536,  2048},
            {"full_4k     ",  4096, 1,   0,    0,  4095},
            {"full_4k     ",  4096, 2,   0,    0,  4094},
            {"verify4_4k  ",  4096, 4,   0,    0,  4092},
            {"full_12k    ", 12800, 1,   0,    0, 12799},
            {"full_12k    ", 12800, 2,   0,    0, 12798},
            {"verify4_12k ", 12800, 4,   0,    0, 12796},
        };
        const int warmup=5,iters=30;
        // Spin up GPU clocks to steady peak frequency before timing.
        {
            p::Kvq8 kq_w{kq8.as<int8_t>(),ks.as<uint16_t>()},vq_w{vq8.as<int8_t>(),vs.as<uint16_t>()};
            for(int w=0;w<20;++w)
                p::attend(dq.as(),nullptr,nullptr,12799,1,nullptr,2,out.as(),dim,heads,kv,.0625f,s,0,0,false,nullptr,0,0,kq_w,vq_w);
            ck(g::stream_synchronize(s));
        }
        for(bool quant:{true,false}){
            std::printf("--- %s (dim=256 heads=%d kv=%d) ---\n",quant?"Q8_0":"FP16",heads,kv);
            p::Kvq8 kq{quant?kq8.as<int8_t>():nullptr,quant?ks.as<uint16_t>():nullptr};
            p::Kvq8 vq{quant?vq8.as<int8_t>():nullptr,quant?vs.as<uint16_t>():nullptr};
            const uint16_t* kp=quant?nullptr:kf16.as<uint16_t>();
            const uint16_t* vp=quant?nullptr:vf16.as<uint16_t>();
            for(const auto& c:cases){
                for(int w=0;w<warmup;++w)
                    p::attend(dq.as(),kp,vp,c.pos,c.rows,nullptr,2,out.as(),dim,heads,kv,.0625f,s,c.window,c.ring,false,nullptr,0,0,kq,vq);
                ck(g::stream_synchronize(s));
                auto check_v=out.read(size_t(c.rows)*heads*dim);
                for(float v:check_v) if(!std::isfinite(v)){ ++bad; break; }
                const auto t0=std::chrono::steady_clock::now();
                for(int i=0;i<iters;++i)
                    p::attend(dq.as(),kp,vp,c.pos,c.rows,nullptr,2,out.as(),dim,heads,kv,.0625f,s,c.window,c.ring,false,nullptr,0,0,kq,vq);
                ck(g::stream_synchronize(s));
                const auto t1=std::chrono::steady_clock::now();
                const double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/double(iters);
                const double kv_bytes=quant?(double(c.keys)*kv*(dim+dim/16)*2.0):(double(c.keys)*kv*dim*4.0);
                const double gbps=kv_bytes/(ms*1e6);
                std::printf("  %s keys=%5d rows=%d w=%3d ring=%4d : %7.4f ms  (%6.1f GB/s eff)\n",
                            c.tag,c.keys,c.rows,c.window,c.ring,ms,gbps);
            }
        }
        g::metal::set_optimize(prev_opt);
        ck(g::stream_destroy(s));
        return bad?1:0;
    }
    if(const char* bench=std::getenv("STRATA_FLASH256_BENCH"); bench && std::strcmp(bench,"1")==0){
        const int dim=256,heads=16,kv=2,rows=256,pos=3840,total=pos+rows,n=kv*dim;
        const char* mode=std::getenv("STRATA_METAL_FLASH256_FAST");
        const char* be=p::metal_detail::metal_flash_backend_name();
        std::printf("flash256_bench backend=%s STRATA_METAL_FLASH256_FAST=%s rows=%d heads=%d kv=%d dim=%d pos=%d\n",
                    be,mode?mode:"unset",rows,heads,kv,dim,pos);
        auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
        Buffer dk(keys),dv(vals),dq(query),k_f16(size_t(total)*n*2),v_f16(size_t(total)*n*2),
               k_q8(size_t(total)*n),v_q8(size_t(total)*n),k_sc(size_t(total)*n/32*2),v_sc(size_t(total)*n/32*2),
               out(size_t(rows)*heads*dim*4);
        p::store_f16(dk.as(),k_f16.as<uint16_t>(),n,0,total,s);
        p::store_f16(dv.as(),v_f16.as<uint16_t>(),n,0,total,s);
        p::store_q8(dk.as(),k_q8.as<int8_t>(),k_sc.as<uint16_t>(),n,0,total,s);
        p::store_q8(dv.as(),v_q8.as<int8_t>(),v_sc.as<uint16_t>(),n,0,total,s);
        ck(g::stream_synchronize(s));
        g::metal::set_optimize(true);
        const int warmup=5,iters=20;
        for(bool quant:{false,true})for(bool whole:{false,true}){
            p::Kvq8 kq{quant?k_q8.as<int8_t>():nullptr,quant?k_sc.as<uint16_t>():nullptr};
            p::Kvq8 vq{quant?v_q8.as<int8_t>():nullptr,quant?v_sc.as<uint16_t>():nullptr};
            const uint16_t* kp=quant?nullptr:k_f16.as<uint16_t>();
            const uint16_t* vp=quant?nullptr:v_f16.as<uint16_t>();
            for(int i=0;i<warmup;++i)
                p::attend_batch(nullptr,dq.as(),kp,vp,pos,rows,nullptr,0,nullptr,out.as(),dim,heads,kv,.0625f,s,0,0,whole,kq,vq);
            ck(g::stream_synchronize(s));
            const auto t0=std::chrono::steady_clock::now();
            for(int i=0;i<iters;++i)
                p::attend_batch(nullptr,dq.as(),kp,vp,pos,rows,nullptr,0,nullptr,out.as(),dim,heads,kv,.0625f,s,0,0,whole,kq,vq);
            ck(g::stream_synchronize(s));
            const auto t1=std::chrono::steady_clock::now();
            const double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/double(iters);
            const double pairs=whole?(double(rows)*double(total)):(double(rows)*double(pos)+double(rows)*double(rows+1)*0.5);
            const double flops=4.0*double(heads)*double(dim)*pairs;
            const double tflops=flops/(ms*1e9);
            std::printf("  %-6s %-4s : %7.3f ms   %6.2f TFLOP/s\n",whole?"whole":"causal",quant?"q8_0":"fp16",ms,tflops);
        }
        g::metal::set_optimize(false);
        ck(g::stream_destroy(s));
        return 0;
    }
    if(bench_flash128){
        struct Case { const char* name; int heads,kv,dim,pos,rows; bool quant; };
        const Case cases[]={
            {"nanbeige_c1_q8   (24/4 pos=0     rows=2048)",24,4,128,0,2048,true},
            {"nanbeige_c6_q8   (24/4 pos=10752 rows=2048)",24,4,128,10752,2048,true},
            {"nanbeige_c6_fp16 (24/4 pos=10752 rows=2048)",24,4,128,10752,2048,false},
            {"gqa4_4k_q8       (16/4 pos=2048  rows=2048)",16,4,128,2048,2048,true},
            {"nanbeige_r64_q8  (24/4 pos=2048  rows=64  )",24,4,128,2048,64,true},
            {"nanbeige_r32_q8  (24/4 pos=2048  rows=32  )",24,4,128,2048,32,true},
        };
        const char* env=std::getenv("STRATA_METAL_FLASH128_FAST");
        std::printf("bench-flash128: backend=%s STRATA_METAL_FLASH128_FAST=%s\n",
                    p::metal_detail::metal_flash_backend_name(),env?env:"unset");
        {
            std::string fp(STRATA_POLY_FLASH_MMA_SOURCE);
            const auto sl=fp.find_last_of('/');
            fp=(sl==std::string::npos?std::string():fp.substr(0,sl+1))+"flash.metal";
            std::ifstream f(fp);
            const std::string src{std::istreambuf_iterator<char>(f),{}};
            for(const char* fn:{"poly_flash_g_128_4_1","poly_flash_pack_q_128",
                                "poly_flash_128_32x32d_1","poly_flash_128_64x64_1",
                                "poly_flash_128_64x32_1","poly_flash_128_32x64_1"}){
                std::string err;
                auto* ps=g::metal::pipeline("poly_flash",src.c_str(),fn,err);
                if(ps) std::printf("  pipeline %-26s maxThreads=%u tgMem=%zu B\n",
                                   fn,unsigned(ps->maxTotalThreadsPerThreadgroup()),
                                   size_t(ps->staticThreadgroupMemoryLength()));
            }
        }
        g::metal::set_optimize(true);
        for(const auto& c:cases){
            const int total=c.pos+c.rows,n=c.kv*c.dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(c.rows)*c.heads*c.dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),out(size_t(c.rows)*c.heads*c.dim*4);
            Buffer kcache(size_t(total)*n*(c.quant?1:2)),vcache(size_t(total)*n*(c.quant?1:2));
            Buffer kscale(c.quant?size_t(total)*n/32*2:16),vscale(c.quant?size_t(total)*n/32*2:16);
            if(c.quant){
                p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);
            } else {
                p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);
            }
            ck(g::stream_synchronize(s));
            p::Kvq8 kq{c.quant?kcache.as<int8_t>():nullptr,c.quant?kscale.as<uint16_t>():nullptr};
            p::Kvq8 vq{c.quant?vcache.as<int8_t>():nullptr,c.quant?vscale.as<uint16_t>():nullptr};
            const float sc=1.0f/std::sqrt(float(c.dim));
            for(int w=0;w<3;++w){
                p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),c.pos,c.rows,nullptr,0,nullptr,
                                out.as(),c.dim,c.heads,c.kv,sc,s,0,0,false,kq,vq);
            }
            ck(g::stream_synchronize(s));
            constexpr int kIters=10;
            std::vector<double> ms(kIters);
            for(int it=0;it<kIters;++it){
                const auto t0=std::chrono::steady_clock::now();
                p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),c.pos,c.rows,nullptr,0,nullptr,
                                out.as(),c.dim,c.heads,c.kv,sc,s,0,0,false,kq,vq);
                ck(g::stream_synchronize(s));
                const auto t1=std::chrono::steady_clock::now();
                ms[it]=std::chrono::duration<double,std::milli>(t1-t0).count();
            }
            std::sort(ms.begin(),ms.end());
            const double med=0.5*(ms[kIters/2-1]+ms[kIters/2]);
            double sum=0;for(double x:ms) sum+=x;
            const double avg=sum/kIters;
            const double causal_pairs=double(c.rows)*double(c.pos)+0.5*double(c.rows)*double(c.rows+1);
            const double causal_flops=4.0*double(c.heads)*double(c.dim)*causal_pairs;
            const double rect_flops=4.0*double(c.heads)*double(c.dim)*double(c.rows)*double(total);
            std::printf("  %s: med=%7.2f ms  avg=%7.2f ms  min=%7.2f ms  causal=%5.2f TF/s  rect=%5.2f TF/s\n",
                        c.name,med,avg,ms.front(),causal_flops/(med*1e9),rect_flops/(med*1e9));
        }
        g::metal::set_optimize(false);
        ck(g::stream_destroy(s));
        return 0;
    }
    // Explicit MSL 3.1 compile gate: flash_mma.metal must compile cleanly without Metal 4 / MPP.
    {
        NS::AutoreleasePool* pool=NS::AutoreleasePool::alloc()->init();
        std::ifstream f(STRATA_POLY_FLASH_MMA_SOURCE);
        if(!f){ std::fprintf(stderr,"FAIL cannot read %s\n",STRATA_POLY_FLASH_MMA_SOURCE); ++bad; }
        else {
            const std::string src{std::istreambuf_iterator<char>(f),{}};
            MTL::Device* dev=g::metal::device();
            MTL::CompileOptions* co=MTL::CompileOptions::alloc()->init();
            co->setLanguageVersion(MTL::LanguageVersion3_1);
            co->setMathMode(MTL::MathModeSafe);
            NS::Error* err=nullptr;
            MTL::Library* lib=dev->newLibrary(NS::String::string(src.c_str(),NS::UTF8StringEncoding),co,&err);
            co->release();
            if(!lib){
                std::fprintf(stderr,"FAIL flash_mma.metal MSL 3.1 compile: %s\n",err?err->localizedDescription()->utf8String():"unknown");
                ++bad;
            } else {
                for(const char* fn:{"poly_flash_64_mma_0","poly_flash_64_mma_1","poly_flash_128_mma_0","poly_flash_128_mma_1",
                                    "poly_flash_256_mma_0","poly_flash_256_mma_1"}){
                    MTL::Function* k=lib->newFunction(NS::String::string(fn,NS::UTF8StringEncoding));
                    if(!k){ std::fprintf(stderr,"FAIL flash_mma.metal missing kernel %s\n",fn); ++bad; }
                    else k->release();
                }
                std::printf("flash_mma.metal MSL 3.1 compile gate: OK\n");
                lib->release();
            }
        }
        pool->release();
        const char* be=p::metal_detail::metal_flash_backend_name();
        const char* no_mpp=std::getenv("STRATA_METAL_FLASH_NO_MPP");
        std::printf("metal_flash_backend_name=%s (STRATA_METAL_FLASH_NO_MPP=%s)\n",be,no_mpp?no_mpp:"unset");
        if(no_mpp && std::strcmp(no_mpp,"1")==0 && std::strcmp(be,"metal3-mma")!=0){
            std::fprintf(stderr,"FAIL expected metal3-mma with STRATA_METAL_FLASH_NO_MPP=1, got %s\n",be);
            ++bad;
        }
    }
    // One attend() call against a CPU reference over the cache as store wrote it: `total` rows, the last `rows` of
    // them the call's tokens.  recorded: captured, with the position on the card and the launch sized for `room` rows.
    // batch: attend_batch() instead, whose products take the queries and the weights in fp16 (flash.metal): the
    // reference takes the queries rounded so, and the weights' rounding is within the looser bound.
    auto attention=[&](int dim,bool quant,int window,int ring,bool whole,int heads,int kv,int rows,int total,
                       bool recorded,int room,bool batch=false){
        const int pos=total-rows,n=kv*dim;
        auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
        Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),kscale(size_t(total)*n/32*2),
               vscale(size_t(total)*n/32*2),out(size_t(rows)*heads*dim*4),at(8);
        long long position=0;at.put(&position,8);
        if(quant){p::store_q8_at(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);p::store_q8_at(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
        else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);p::store_f16_at(dv.as(),vcache.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
        ck(g::stream_synchronize(s));
        // Independent CPU decoding of what store wrote, checked against FP16/Q8 rounding.
        auto decode=[&](Buffer& c,Buffer& scale,const std::vector<float>& original){
            auto half=c.read<_Float16>(size_t(total)*n);auto codes=c.read<int8_t>(size_t(total)*n);auto scales=scale.read<_Float16>(size_t(total)*n/32);
            std::vector<float> result(size_t(total)*n);
            for(int i=0;i<total*n;++i){
                if(!quant){bad+=float(half[i])!=float(_Float16(original[i]));result[i]=float(half[i]);}
                else {float mx=0;for(int j=i/32*32;j<i/32*32+32;++j)mx=std::max(mx,std::abs(original[j]));float d=mx/127;
                    bad+=codes[i]!=int(std::round(original[i]/d));bad+=float(scales[i/32])!=float(_Float16(d));result[i]=codes[i]*float(scales[i/32]);}
            }return result;
        };
        auto k=decode(kcache,kscale,keys),v=decode(vcache,vscale,vals);
        auto qr=query;if(batch)for(auto& x:qr)x=float(_Float16(x));
        if(batch&&quant){for(auto& x:k)x=float(_Float16(x));for(auto& x:v)x=float(_Float16(x));}
        // Ring reads are tested against explicitly wrapped physical cache indices.
        std::vector<float> ref(size_t(rows)*heads*dim);
        for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
            int lo=window?std::max(0,pos+t-window+1):0,hi=whole?total-1:pos+t;
            std::vector<double> scores;double mx=-1e100;
            for(int j=lo;j<=hi;++j){int off=((ring?j%ring:j)*kv+h/(heads/kv))*dim;double dot=0;for(int d=0;d<dim;++d)dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];scores.push_back(dot*.125);mx=std::max(mx,dot*.125);}
            double denom=0;for(auto& a:scores){a=std::exp(a-mx);denom+=a;}
            for(int d=0;d<dim;++d){double sum=0;for(int j=lo;j<=hi;++j)sum+=scores[j-lo]*v[((ring?j%ring:j)*kv+h/(heads/kv))*dim+d];ref[(t*heads+h)*dim+d]=sum/denom;}
        }
        p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
        if(batch){
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,out.as(),dim,heads,kv,.125f,s,window,ring,whole,kq,vq);
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
        } else if(recorded){
            position=pos;at.put(&position,8);
            ck(g::begin_capture(s));p::attend(dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),0,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,window,ring,whole,at.as<long long>(),room,0,kq,vq);
            g::Graph graph;ck(g::end_capture(s,&graph));g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            g::graph_exec_destroy(exec);g::graph_destroy(graph);
        } else {
            p::attend(dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,window,ring,whole,nullptr,0,0,kq,vq);
            ck(g::stream_synchronize(s));
        }
        char label[96];
        std::snprintf(label,sizeof label,"%s dim %d%s window %d%s, %d keys%s",batch?"attend_batch":"attention",dim,quant?" q8":"",window,whole?" whole":"",total,recorded?" recorded":"");
        bad+=compare(out.read(size_t(rows)*heads*dim),ref,label,batch?2e-3f:3e-5f);
    };
    for(int dim:{32,64,128})for(bool quant:{false,true})for(int window:{0,7})for(bool whole:{false,true})
        attention(dim,quant,window,window?11:0,whole,4,2,3,19,true,19);
    // Long contexts, whose keys a call splits among up to 16 SIMD groups (attend() picks them from the keys)
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int window:{0,700})for(bool recorded:{false,true})
        attention(dim,quant,window,window?1024:0,false,8,2,3,2600,recorded,4096);
    // 300 keys: a recorded launch has 16 SIMD groups and gives keys to 3 of them, a direct one has 2
    for(int dim:{128,256})for(bool quant:{false,true})for(bool recorded:{false,true})
        attention(dim,quant,0,0,false,8,2,3,300,recorded,4096);
    // A prompt batch: 70 tokens (16 a threadgroup, the last 6 alone) after 2,530 keys, and 40 from the first row
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int window:{0,700})for(bool whole:{false,true}){
        attention(dim,quant,window,window?1024:0,whole,8,2,70,2600,false,0,true);
        attention(dim,quant,window?7:0,window?11:0,whole,8,2,40,40,false,0,true);
    }
    // Per-head RMS, NeoX pairs, frequencies, image axes, and an in-place output.
    for(bool axes:{false,true}){
        int dim=64,heads=2,rows=3,rot=32;auto x=values(dim*heads*rows),w=values(dim,.2f);for(auto& v:w)v+=1;
        std::vector<float> freq(rot/2,1.3f),ref(x.size());std::vector<int32_t> axis={3,2,1,4,2,2,5,3,2};
        Buffer dx(x),dw(w),df(freq),da(axis.size()*4);da.put(axis.data(),axis.size()*4);
        for(int h=0;h<heads*rows;++h){double ss=0;for(int i=0;i<dim;++i)ss+=double(x[h*dim+i])*x[h*dim+i];double inv=1/std::sqrt(ss/dim+1e-5);
            for(int i=0;i<dim;++i){double value=x[h*dim+i]*inv*w[i];if(i<rot){int j=i%(rot/2);double theta=(axes?axis[(h/heads)*3+(j%6)%3]:7+h/heads)*std::pow(.91,j)/freq[j];double a=x[h*dim+j]*inv*w[j],b=x[h*dim+j+rot/2]*inv*w[j+rot/2];value=i<rot/2?a*std::cos(theta)-b*std::sin(theta):a*std::sin(theta)+b*std::cos(theta);}ref[h*dim+i]=value;}}
        p::head_norm_rope(dx.as(),dim,dw.as(),dx.as(),dim,heads,rot,.91f,7,rows,1e-5f,s,df.as(),axes?da.as<int32_t>():nullptr,6);ck(g::stream_synchronize(s));bad+=compare(dx.read(x.size()),ref,"rope");
    }
    // GQA grouping per=3,4,8 for both attend() and attend_batch()
    for(int per:{3,4,8})for(bool quant:{false,true})for(bool batch:{false,true}){
        attention(128,quant,700,1024,false,per*2,2,batch?40:3,1200,false,0,batch);
    }
    // D=256 attend_batch (poly_flash_256_mma): per=1,3,8 with non-power-of-two rows=37, FP16/Q8_0, window & whole
    for(int per:{1,3,8})for(bool quant:{false,true})for(int window:{0,70})for(bool whole:{false,true}){
        attention(256,quant,window,window?96:0,whole,per*2,2,37,160,false,0,true);
        attention(256,quant,window?7:0,window?11:0,whole,per*2,2,37,37,false,0,true);
    }
    // D=64/128/256 attend_batch odd row counts (1, 7, 17, 33) + large per (12, 20) + window/ring/whole
    for(int dim:{64,128,256})for(bool quant:{false,true})for(int rows:{1,7,17,33})for(bool whole:{false,true}){
        attention(dim,quant,0,0,whole,8,2,rows,rows+75,false,0,true);
        attention(dim,quant,19,24,whole,8,2,rows,rows+35,false,0,true);
    }
    for(int dim:{64,128})for(int per:{1,3,8,12,20})for(bool quant:{false,true})for(bool whole:{false,true}){
        attention(dim,quant,37,48,whole,per*2,2,17,110,false,0,true);
    }
    // D=128 fast flash matrix: per={1,2,3,4,6,8}, non-multiple rows={1,15,17,33,63,64,65,130}, pos={0,1,31,65,2530},
    // FP16/Q8_0, causal/whole, window={0,7,700}, ring={0,11,1024}, plus sliding-window all-masked-first-block edge cases.
    for(int per:{1,2,3,4,6,8})for(bool quant:{false,true})for(bool whole:{false,true}){
        attention(128,quant,0,0,whole,per*2,2,65,130,false,0,true);
        attention(128,quant,7,11,whole,per*2,2,33,98,false,0,true);
    }
    for(int rows:{1,15,17,33,63,64,65,130})for(bool quant:{false,true}){
        attention(128,quant,0,0,false,12,2,rows,rows+31,false,0,true);
        attention(128,quant,0,0,true,12,2,rows,rows+1,false,0,true);
    }
    for(int pos:{0,1,31,65,2530})for(bool quant:{false,true}){
        const int rows=(pos==0)?65:33;
        const int win=(pos>=2530)?700:((pos>=31)?7:0);
        const int rng=(win==700)?1024:((win==7)?11:0);
        attention(128,quant,win,rng,false,12,2,rows,pos+rows,false,0,true);
    }
    // Sliding-window all-masked-first-block & sparse window=1 edge cases (verify zero NaNs and exact values).
    for(bool quant:{false,true})for(int win:{1,3,7}){
        attention(128,quant,win,0,false,12,2,70,200,false,0,true);
        attention(128,quant,win,17,false,12,2,130,200,false,0,true);
    }
    // D=64/128/256 attend_batch with non-null ml_out (vs CPU ref) + multi-chunk merge_attn_piece
    {
        auto test_ml=[&](int dim,int heads,int kv,int rows,int total,bool quant,bool whole){
            const int pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                   kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8),at(8);
            long long z=0;at.put(&z,8);
            if(quant){p::store_q8_at(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);
                      p::store_q8_at(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
            else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref_out(size_t(rows)*heads*dim),ref_ml(size_t(rows)*heads*2);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                int hi=whole?total-1:pos+t;
                std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                    vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                            out.as(),dim,heads,kv,.125f,s,0,0,whole,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[128];
            std::snprintf(lbl,sizeof lbl,"flash%d_ml per=%d%s%s rows=%d total=%d",dim,heads/kv,quant?" q8":"",whole?" whole":"",rows,total);
            bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
            auto got_ml=ml.read(ref_ml.size());
            float max_m=0,max_l_rel=0;
            for(size_t i=0;i<size_t(rows)*heads;++i){
                max_m=std::max(max_m,std::abs(got_ml[2*i]-ref_ml[2*i]));
                max_l_rel=std::max(max_l_rel,std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1])));
            }
            if(max_m>5e-3f||max_l_rel>5e-3f){
                std::fprintf(stderr,"FAIL %s ml: max_m=%.6g max_l_rel=%.6g\n",lbl,max_m,max_l_rel);
                ++bad;
            }
        };
        for(int dim:{64,128,256})for(int per:{3,8})for(bool quant:{false,true})for(bool whole:{false,true}){
            test_ml(dim,per*2,2,37,160,quant,whole);
            test_ml(dim,per*2,2,17,17,quant,whole);
        }
        // D=128 ml_out with per=6 (Nanbeige) and rows spanning >1 QB tile (65) + partial rows (1, 63, 64)
        for(int per:{1,4,6})for(int rows:{1,63,64,65})for(bool quant:{false,true})for(bool whole:{false,true}){
            test_ml(128,per*2,2,rows,rows+97,quant,whole);
        }
        // D=128 Apple10 auto-routing threshold (rows=128 -> Dev32x32, rows=129 -> Dev64x64 on Apple10)
        {
            const p::metal_detail::MetalHwTopo base_topo=p::metal_detail::hw_topo();
            for(bool sim_apple10:{false,true}){
                p::metal_detail::MetalHwTopo sim=base_topo;
                sim.is_apple10=sim_apple10;
                p::metal_detail::set_hw_topo_override_for_test(&sim);
                for(int rows:{128,129})for(bool quant:{false,true})for(bool whole:{false,true}){
                    test_ml(128,12,2,rows,rows+67,quant,whole);
                }
            }
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
        // D=128 all-masked rows & 0-iteration tiles (pos=-70, rows=140 -> 0-iter tiles for both QB=32 and QB=64)
        // Pre-fill out/ml with non-zero sentinel to prove 0-iter tiles overwrite out with 0.0f and ml with {-INF, 0}.
        for(bool quant:{false,true}){
            const int dim=128,heads=12,kv=2,rows=140,total=75,pos=-70,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                   kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8);
            std::vector<float> sentinel_o(size_t(rows)*heads*dim,123.45f),sentinel_m(size_t(rows)*heads*2,123.45f);
            out.put(sentinel_o.data(),sentinel_o.size()*4);
            ml.put(sentinel_m.data(),sentinel_m.size()*4);
            if(quant){p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                      p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);}
            else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref_out(size_t(rows)*heads*dim,0.0f),ref_ml(size_t(rows)*heads*2);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int hi=pos+t;
                if(hi<0){
                    ref_ml[2*(t*heads+h)]=-INFINITY;ref_ml[2*(t*heads+h)+1]=0.0f;
                    continue;
                }
                std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                    vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                            out.as(),dim,heads,kv,.125f,s,0,0,false,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[64];
            std::snprintf(lbl,sizeof lbl,"flash128_allmasked_%s",quant?"q8":"f16");
            bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
            auto got_ml=ml.read(ref_ml.size());
            int ml_bad=0;
            for(size_t i=0;i<size_t(rows)*heads;++i){
                if(ref_ml[2*i+1]==0.0f){
                    if(!(std::isinf(got_ml[2*i]) && got_ml[2*i]<0.0f) || got_ml[2*i+1]!=0.0f) ++ml_bad;
                } else {
                    if(!std::isfinite(got_ml[2*i]) || !std::isfinite(got_ml[2*i+1]) ||
                       std::abs(got_ml[2*i]-ref_ml[2*i])>5e-3f ||
                       std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1]))>5e-3f) ++ml_bad;
                }
            }
            if(ml_bad){ std::fprintf(stderr,"FAIL %s ml_bad=%d\n",lbl,ml_bad); bad+=ml_bad; }
        }
        // D=128 negative scale (-0.125) and extreme large-magnitude scores (dot ~ 1e7, verify zero NaN/INF & exact out)
        for(bool quant:{false,true}){
            // 1) Negative scale (-0.125f), causal and whole, with ml_out
            for(bool whole:{false,true}){
                const int dim=128,heads=12,kv=2,rows=65,total=130,pos=total-rows,n=kv*dim;
                const float sc_val=-0.125f;
                auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
                Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                       kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                       out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8);
                if(quant){p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                          p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);}
                else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                      p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
                ck(g::stream_synchronize(s));
                auto decode=[&](Buffer& c,Buffer& sc){
                    auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                    std::vector<float> r(size_t(total)*n);
                    for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                    return r;
                };
                auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
                for(auto& x:qr) x=float(_Float16(x));
                std::vector<float> ref_out(size_t(rows)*heads*dim),ref_ml(size_t(rows)*heads*2);
                for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                    const int hi=whole?total-1:pos+t;
                    std::vector<double> sc;double mx=-1e100;
                    for(int j=0;j<=hi;++j){
                        int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                        for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                        const double sv=dot*double(sc_val);
                        sc.push_back(sv);mx=std::max(mx,sv);
                    }
                    double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                    ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                    for(int d=0;d<dim;++d){
                        double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                        ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                    }
                }
                p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                        vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
                g::metal::set_optimize(true);
                p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                                out.as(),dim,heads,kv,sc_val,s,0,0,whole,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
                ck(g::stream_synchronize(s));
                g::metal::set_optimize(false);
                char lbl[80];
                std::snprintf(lbl,sizeof lbl,"flash128_neg_scale_%s%s",quant?"q8":"f16",whole?"_whole":"");
                bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
                auto got_ml=ml.read(ref_ml.size());
                float max_m=0,max_l_rel=0;
                for(size_t i=0;i<size_t(rows)*heads;++i){
                    max_m=std::max(max_m,std::abs(got_ml[2*i]-ref_ml[2*i]));
                    max_l_rel=std::max(max_l_rel,std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1])));
                }
                if(!std::isfinite(max_m) || !std::isfinite(max_l_rel) || max_m>5e-3f || max_l_rel>5e-3f){
                    std::fprintf(stderr,"FAIL %s ml: max_m=%.6g max_l_rel=%.6g\n",lbl,max_m,max_l_rel);
                    ++bad;
                }
            }
            // 2) Large-magnitude scores: (a) varied dot ~ 1e6-1e7 (different q/k frequencies to avoid accidental FP32 tie),
            //    and (b) uniform exact 2^27 dot (q=1024, k=1024 -> scaled logit = 1.678e7) checking exact out + ml[1] = hi+1
            //    (catches any fma(sp, scale_log2, -m_new) positive-residual overflow).
            for(int sub=0;sub<2;++sub){
                const int dim=128,heads=12,kv=2,rows=65,total=130,pos=total-rows,n=kv*dim;
                std::vector<float> keys(size_t(total)*n),query(size_t(rows)*heads*dim);
                auto vals=values(size_t(total)*n,.63f);
                if(sub==0){
                    keys=values(size_t(total)*n,1024.0f);
                    for(size_t i=0;i<query.size();++i) query[i]=1024.0f*std::sin(float(i)*.29f+.51f);
                } else {
                    std::fill(keys.begin(),keys.end(),1024.0f);
                    std::fill(query.begin(),query.end(),1024.0f);
                }
                Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                       kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                       out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8);
                if(quant){p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                          p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);}
                else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                      p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
                ck(g::stream_synchronize(s));
                auto decode=[&](Buffer& c,Buffer& sc){
                    auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                    std::vector<float> r(size_t(total)*n);
                    for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                    return r;
                };
                auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
                for(auto& x:qr) x=float(_Float16(x));
                std::vector<float> ref_out(size_t(rows)*heads*dim),ref_ml(size_t(rows)*heads*2);
                for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                    const int hi=pos+t;
                    std::vector<double> sc;double mx=-1e100;
                    for(int j=0;j<=hi;++j){
                        int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                        for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                        sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                    }
                    double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                    ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                    for(int d=0;d<dim;++d){
                        double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                        ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                    }
                }
                p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                        vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
                g::metal::set_optimize(true);
                p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                                out.as(),dim,heads,kv,.125f,s,0,0,false,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
                ck(g::stream_synchronize(s));
                g::metal::set_optimize(false);
                char lbl[80];
                std::snprintf(lbl,sizeof lbl,"flash128_large_scores_%s_%s",sub==0?"varied":"const2e27",quant?"q8":"f16");
                bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
                if(sub==1){
                    auto got_ml=ml.read(ref_ml.size());
                    float max_l_rel=0;
                    for(size_t i=0;i<size_t(rows)*heads;++i)
                        max_l_rel=std::max(max_l_rel,std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1.0f,ref_ml[2*i+1]));
                    if(!std::isfinite(max_l_rel) || max_l_rel>5e-3f){
                        std::fprintf(stderr,"FAIL %s ml_l_rel=%.6g\n",lbl,max_l_rel);
                        ++bad;
                    }
                }
            }
        }
        // D=128 Metal Graph capture & 2-launch replay test (proves FlashQStore + pack_q + flash128 graph safety)
        for(bool quant:{false,true}){
            const int dim=128,heads=12,kv=2,rows=65,total=130,pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                   kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                   out(size_t(rows)*heads*dim*4);
            if(quant){p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                      p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);}
            else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref_out(size_t(rows)*heads*dim);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int hi=pos+t;
                std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref_out[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,kscale.as<uint16_t>()},
                    vq{quant?vcache.as<int8_t>():nullptr,vscale.as<uint16_t>()};
            g::metal::set_optimize(true);
            ck(g::begin_capture(s));
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                            out.as(),dim,heads,kv,.125f,s,0,0,false,kq,vq);
            g::Graph graph;ck(g::end_capture(s,&graph));
            g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
            std::vector<float> sentinel(ref_out.size(),99.5f);
            out.put(sentinel.data(),sentinel.size()*4);
            ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            auto run1=out.read(ref_out.size());
            out.put(sentinel.data(),sentinel.size()*4);
            ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            auto run2=out.read(ref_out.size());
            g::graph_exec_destroy(exec);g::graph_destroy(graph);
            g::metal::set_optimize(false);
            char lbl[64];
            std::snprintf(lbl,sizeof lbl,"flash128_graph_run1_%s",quant?"q8":"f16");
            bad+=compare(run1,ref_out,lbl,2e-3f);
            std::snprintf(lbl,sizeof lbl,"flash128_graph_run2_%s",quant?"q8":"f16");
            bad+=compare(run2,run1,lbl,0.0f);
        }
        // D=128 dual-stream concurrent attend_batch test (proves per-stream FlashQStore isolation)
        {
            g::Stream s1,s2;ck(g::stream_create(&s1));ck(g::stream_create(&s2));
            const int dim=128,heads=12,kv=2,rows1=130,total1=260,pos1=total1-rows1;
            const int rows2=97,total2=220,pos2=total2-rows2,n=kv*dim;
            auto k1_h=values(size_t(total1)*n,1.0f),v1_h=values(size_t(total1)*n,.63f),q1_h=values(size_t(rows1)*heads*dim,.42f);
            auto k2_h=values(size_t(total2)*n,-.85f),v2_h=values(size_t(total2)*n,-.51f),q2_h=values(size_t(rows2)*heads*dim,-.73f);
            Buffer dk1(k1_h),dv1(v1_h),dq1(q1_h),kc1(size_t(total1)*n*2),vc1(size_t(total1)*n*2),
                   ks1(size_t(total1)*n/32*2),vs1(size_t(total1)*n/32*2),out1(size_t(rows1)*heads*dim*4);
            Buffer dk2(k2_h),dv2(v2_h),dq2(q2_h),kc2(size_t(total2)*n*2),vc2(size_t(total2)*n*2),
                   ks2(size_t(total2)*n/32*2),vs2(size_t(total2)*n/32*2),out2(size_t(rows2)*heads*dim*4);
            p::store_q8(dk1.as(),kc1.as<int8_t>(),ks1.as<uint16_t>(),n,0,total1,s1);
            p::store_q8(dv1.as(),vc1.as<int8_t>(),vs1.as<uint16_t>(),n,0,total1,s1);
            p::store_q8(dk2.as(),kc2.as<int8_t>(),ks2.as<uint16_t>(),n,0,total2,s2);
            p::store_q8(dv2.as(),vc2.as<int8_t>(),vs2.as<uint16_t>(),n,0,total2,s2);
            ck(g::stream_synchronize(s1));ck(g::stream_synchronize(s2));
            auto make_ref=[&](Buffer& kc,Buffer& ks,Buffer& vc,Buffer& vs,const std::vector<float>& qh,int rows,int total,int pos){
                auto c_k=kc.read<int8_t>(size_t(total)*n),c_v=vc.read<int8_t>(size_t(total)*n);
                auto s_k=ks.read<_Float16>(size_t(total)*n/32),s_v=vs.read<_Float16>(size_t(total)*n/32);
                std::vector<float> k(size_t(total)*n),v(size_t(total)*n),qr=qh;
                for(int i=0;i<total*n;++i){k[i]=float(_Float16(c_k[i]*float(s_k[i/32])));v[i]=float(_Float16(c_v[i]*float(s_v[i/32])));}
                for(auto& x:qr) x=float(_Float16(x));
                std::vector<float> ref(size_t(rows)*heads*dim);
                for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                    const int hi=pos+t;std::vector<double> sc;double mx=-1e100;
                    for(int j=0;j<=hi;++j){
                        int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                        for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                        sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                    }
                    double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                    for(int d=0;d<dim;++d){
                        double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                        ref[(t*heads+h)*dim+d]=float(sum/denom);
                    }
                }
                return ref;
            };
            auto ref1=make_ref(kc1,ks1,vc1,vs1,q1_h,rows1,total1,pos1);
            auto ref2=make_ref(kc2,ks2,vc2,vs2,q2_h,rows2,total2,pos2);
            p::Kvq8 kq1{kc1.as<int8_t>(),ks1.as<uint16_t>()},vq1{vc1.as<int8_t>(),vs1.as<uint16_t>()};
            p::Kvq8 kq2{kc2.as<int8_t>(),ks2.as<uint16_t>()},vq2{vc2.as<int8_t>(),vs2.as<uint16_t>()};
            g::metal::set_optimize(true);
            for(int rep=0;rep<4;++rep){
                p::attend_batch(nullptr,dq1.as(),kc1.as<uint16_t>(),vc1.as<uint16_t>(),pos1,rows1,nullptr,0,nullptr,
                                out1.as(),dim,heads,kv,.125f,s1,0,0,false,kq1,vq1);
                p::attend_batch(nullptr,dq2.as(),kc2.as<uint16_t>(),vc2.as<uint16_t>(),pos2,rows2,nullptr,0,nullptr,
                                out2.as(),dim,heads,kv,.125f,s2,0,0,false,kq2,vq2);
            }
            ck(g::stream_synchronize(s1));ck(g::stream_synchronize(s2));
            g::metal::set_optimize(false);
            bad+=compare(out1.read(ref1.size()),ref1,"flash128_dual_stream_s1",2e-3f);
            bad+=compare(out2.read(ref2.size()),ref2,"flash128_dual_stream_s2",2e-3f);
            ck(g::stream_destroy(s1));ck(g::stream_destroy(s2));
        }
        // Multi-chunk online softmax (simulating attn_basinkv_exact): 3 chunks [0,128), [128,256), [256,317)
        for(int dim:{64,128,256})for(bool quant:{false,true}){
            const int heads=16,kv=2,rows=37,total=317,pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dq(query),acc_out(size_t(rows)*heads*dim*4),acc_ml(size_t(rows)*heads*8),
                   part_out(size_t(rows)*heads*dim*4),piece_ml(size_t(rows)*heads*8);
            // Build full decoded reference
            Buffer dk_all(keys),dv_all(vals),kc_all(size_t(total)*n*2),vc_all(size_t(total)*n*2),
                   ks_all(size_t(total)*n/32*2),vs_all(size_t(total)*n/32*2),at(8);
            long long z=0;at.put(&z,8);
            if(quant){p::store_q8_at(dk_all.as(),kc_all.as<int8_t>(),ks_all.as<uint16_t>(),n,at.as<long long>(),total,0,s);
                      p::store_q8_at(dv_all.as(),vc_all.as<int8_t>(),vs_all.as<uint16_t>(),n,at.as<long long>(),total,0,s);}
            else {p::store_f16(dk_all.as(),kc_all.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv_all.as(),vc_all.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kc_all,ks_all),v=decode(vc_all,vs_all),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref(size_t(rows)*heads*dim);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                int hi=pos+t;std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    int off=(j*kv+h/(heads/kv))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(t*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.125);mx=std::max(mx,dot*.125);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[j]*v[(j*kv+h/(heads/kv))*dim+d];
                    ref[(t*heads+h)*dim+d]=float(sum/denom);
                }
            }
            const int chunks[3][2]={{0,128},{128,128},{256,61}};
            g::metal::set_optimize(true);
            for(int ci=0;ci<3;++ci){
                const int r0=chunks[ci][0],m=chunks[ci][1];
                const bool is_whole=(r0+m<=pos);
                const int64_t p_arg=is_whole?(int64_t(m)-rows):(pos-r0);
                p::Kvq8 kq{quant?(kc_all.as<int8_t>()+size_t(r0)*n):nullptr,ks_all.as<uint16_t>()+size_t(r0)*(n/32)},
                        vq{quant?(vc_all.as<int8_t>()+size_t(r0)*n):nullptr,vs_all.as<uint16_t>()+size_t(r0)*(n/32)};
                const uint16_t* kp=kc_all.as<uint16_t>()+size_t(r0)*n;
                const uint16_t* vp=vc_all.as<uint16_t>()+size_t(r0)*n;
                float* dst_o=(ci==0)?acc_out.as():part_out.as();
                float* dst_m=(ci==0)?acc_ml.as():piece_ml.as();
                p::attend_batch(nullptr,dq.as(),kp,vp,p_arg,rows,nullptr,0,nullptr,dst_o,dim,heads,kv,.125f,s,
                                0,0,is_whole,kq,vq,nullptr,nullptr,0,nullptr,dst_m);
                if(ci>0) p::merge_attn_piece(acc_out.as(),acc_ml.as(),part_out.as(),piece_ml.as(),rows,heads,dim,s);
            }
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[64];
            std::snprintf(lbl,sizeof lbl,"flash%d_multichunk_%s",dim,quant?"q8":"f16");
            bad+=compare(acc_out.read(ref.size()),ref,lbl,2e-3f);
        }
        // D=256 comprehensive parity: negative pos + whole, 0-iter masked tiles, non-pow2 rows, per={1,3,4,8,12},
        // window={0,64}, ring={0,128}, FP16/Q8_0, ml_out != nullptr, multi-chunk BasinKV (rows=256, 3 chunks),
        // Metal Graph capture/replay, and dual-stream concurrent isolation.
        auto test_flash256=[&](int heads,int kv,int rows,int total,int64_t pos,int window,int ring,bool quant,bool whole,
                               bool check_sentinel=false){
            const int dim=256,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kcache(size_t(total)*n*2),vcache(size_t(total)*n*2),
                   kscale(size_t(total)*n/32*2),vscale(size_t(total)*n/32*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8);
            if(check_sentinel){
                std::vector<float> so(size_t(rows)*heads*dim,123.45f),sm(size_t(rows)*heads*2,123.45f);
                out.put(so.data(),so.size()*4);
                ml.put(sm.data(),sm.size()*4);
            }
            if(quant){p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                      p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);}
            else {p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref_out(size_t(rows)*heads*dim,0.0f),ref_ml(size_t(rows)*heads*2);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int64_t own=pos+int64_t(t);
                const int64_t lo=window>0?std::max<int64_t>(0,own-window+1):0;
                const int64_t hi=whole?(pos+int64_t(rows)-1):own;
                if(hi<lo){
                    ref_ml[2*(t*heads+h)]=-INFINITY;ref_ml[2*(t*heads+h)+1]=0.0f;
                    continue;
                }
                std::vector<double> sc;double mx=-1e100;
                sc.reserve(size_t(hi-lo+1));
                for(int64_t j=lo;j<=hi;++j){
                    const int64_t cell=ring>0?(j%ring):j;
                    const size_t off=(size_t(cell)*kv+size_t(h/(heads/kv)))*dim;
                    double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(size_t(t)*heads+h)*dim+d])*k[off+d];
                    const double sv=dot*.0625;
                    sc.push_back(sv);mx=std::max(mx,sv);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                ref_ml[2*(t*heads+h)]=float(mx);ref_ml[2*(t*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0;
                    for(int64_t j=lo;j<=hi;++j){
                        const int64_t cell=ring>0?(j%ring):j;
                        sum+=sc[size_t(j-lo)]*v[(size_t(cell)*kv+size_t(h/(heads/kv)))*dim+d];
                    }
                    ref_out[(size_t(t)*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,quant?kscale.as<uint16_t>():nullptr},
                    vq{quant?vcache.as<int8_t>():nullptr,quant?vscale.as<uint16_t>():nullptr};
            g::metal::set_optimize(true);
            p::attend_batch(nullptr,dq.as(),kcache.as<uint16_t>(),vcache.as<uint16_t>(),pos,rows,nullptr,0,nullptr,
                            out.as(),dim,heads,kv,.0625f,s,window,ring,whole,kq,vq,nullptr,nullptr,0,nullptr,ml.as());
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[160];
            std::snprintf(lbl,sizeof lbl,"flash256 per=%d rows=%d pos=%lld tot=%d w=%d r=%d%s%s",
                          heads/kv,rows,(long long)pos,total,window,ring,quant?" q8":"",whole?" whole":"");
            bad+=compare(out.read(ref_out.size()),ref_out,lbl,2e-3f);
            auto got_ml=ml.read(ref_ml.size());
            int ml_bad=0;
            for(size_t i=0;i<size_t(rows)*heads;++i){
                if(ref_ml[2*i+1]==0.0f){
                    if(!(std::isinf(got_ml[2*i]) && got_ml[2*i]<0.0f) || got_ml[2*i+1]!=0.0f) ++ml_bad;
                } else {
                    if(!std::isfinite(got_ml[2*i]) || !std::isfinite(got_ml[2*i+1]) ||
                       std::abs(got_ml[2*i]-ref_ml[2*i])>5e-3f ||
                       std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1]))>5e-3f) ++ml_bad;
                }
            }
            if(ml_bad){ std::fprintf(stderr,"FAIL %s ml_bad=%d\n",lbl,ml_bad); bad+=ml_bad; }
        };
        // 1) whole=true with negative pos (rows=256, m=100 => pos=-156) + sentinel overwrite check
        for(int per:{1,8})for(bool quant:{false,true}){
            test_flash256(per*2,2,256,100,-156,0,0,quant,true,true);
        }
        // 2) causal with negative pos (0-iteration tiles + partially masked tiles + sentinel check)
        for(bool quant:{false,true}){
            test_flash256(16,2,140,75,-70,0,0,quant,false,true);
        }
        // 3) non-power-of-two rows (1, 7, 17, 37) x per={1,3,4,8} x window={0,64} x ring={0,128} x FP16/Q8_0 x ml_out
        for(int rows:{1,7,17,37})for(int per:{1,3,4,8})for(int window:{0,64})for(bool quant:{false,true}){
            const int ring=window?128:0;
            const int total=rows+130;
            test_flash256(per*2,2,rows,total,total-rows,window,ring,quant,false);
        }
        // 4) rows=256 x per={1,3,4,8} x window={0,64} x ring={0,128} x FP16/Q8_0 x ml_out (plus whole=true)
        for(int per:{1,3,4,8})for(int window:{0,64})for(bool quant:{false,true}){
            const int ring=window?128:0;
            const int total=256+130;
            test_flash256(per*2,2,256,total,total-256,window,ring,quant,false);
            if(window==0) test_flash256(per*2,2,256,total,total-256,0,0,quant,true);
        }
        // 5) large per=12 (beyond legacy use_256_mma per<=8 limit) + multi-kv (kv=1,2,4) non-multiple-of-64 total FP16
        for(bool quant:{false,true}){
            test_flash256(24,2,17,150,133,64,128,quant,false);
        }
        for(int kv_n:{1,2,4})for(bool whole:{false,true}){
            test_flash256(kv_n*4,kv_n,37,100,63,0,0,false,whole);
            test_flash256(kv_n*3,kv_n,17,147,130,64,0,false,whole);
        }
        // 6) Multi-chunk BasinKV merge with rows=256, chunks=3 (chunks 0 & 1 have whole=true & negative pos!)
        for(bool quant:{false,true}){
            const int dim=256,heads=16,kv=2,rows=256,total=620,pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dq(query),acc_out(size_t(rows)*heads*dim*4),acc_ml(size_t(rows)*heads*8),
                   part_out(size_t(rows)*heads*dim*4),piece_ml(size_t(rows)*heads*8);
            Buffer dk_all(keys),dv_all(vals),kc_all(size_t(total)*n*2),vc_all(size_t(total)*n*2),
                   ks_all(size_t(total)*n/32*2),vs_all(size_t(total)*n/32*2);
            if(quant){p::store_q8(dk_all.as(),kc_all.as<int8_t>(),ks_all.as<uint16_t>(),n,0,total,s);
                      p::store_q8(dv_all.as(),vc_all.as<int8_t>(),vs_all.as<uint16_t>(),n,0,total,s);}
            else {p::store_f16(dk_all.as(),kc_all.as<uint16_t>(),n,0,total,s);
                  p::store_f16(dv_all.as(),vc_all.as<uint16_t>(),n,0,total,s);}
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto hf=c.read<_Float16>(size_t(total)*n);auto cd=c.read<int8_t>(size_t(total)*n);auto sl=sc.read<_Float16>(size_t(total)*n/32);
                std::vector<float> r(size_t(total)*n);
                for(int i=0;i<total*n;++i) r[i]=quant?float(_Float16(cd[i]*float(sl[i/32]))):float(hf[i]);
                return r;
            };
            auto k=decode(kc_all,ks_all),v=decode(vc_all,vs_all),qr=query;
            for(auto& x:qr) x=float(_Float16(x));
            std::vector<float> ref(size_t(rows)*heads*dim);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int hi=pos+t;std::vector<double> sc;sc.reserve(size_t(hi+1));double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    const size_t off=(size_t(j)*kv+size_t(h/(heads/kv)))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(size_t(t)*heads+h)*dim+d])*k[off+d];
                    const double sv=dot*.0625;
                    sc.push_back(sv);mx=std::max(mx,sv);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[size_t(j)]*v[(size_t(j)*kv+size_t(h/(heads/kv)))*dim+d];
                    ref[(size_t(t)*heads+h)*dim+d]=float(sum/denom);
                }
            }
            const int chunks[3][2]={{0,128},{128,200},{328,292}};
            g::metal::set_optimize(true);
            for(int ci=0;ci<3;++ci){
                const int r0=chunks[ci][0],m=chunks[ci][1];
                const bool is_whole=(r0+m<=pos);
                const int64_t p_arg=is_whole?(int64_t(m)-rows):(pos-r0);
                p::Kvq8 kq{quant?(kc_all.as<int8_t>()+size_t(r0)*n):nullptr,quant?(ks_all.as<uint16_t>()+size_t(r0)*(n/32)):nullptr},
                        vq{quant?(vc_all.as<int8_t>()+size_t(r0)*n):nullptr,quant?(vs_all.as<uint16_t>()+size_t(r0)*(n/32)):nullptr};
                const uint16_t* kp=kc_all.as<uint16_t>()+size_t(r0)*n;
                const uint16_t* vp=vc_all.as<uint16_t>()+size_t(r0)*n;
                float* dst_o=(ci==0)?acc_out.as():part_out.as();
                float* dst_m=(ci==0)?acc_ml.as():piece_ml.as();
                p::attend_batch(nullptr,dq.as(),kp,vp,p_arg,rows,nullptr,0,nullptr,dst_o,dim,heads,kv,.0625f,s,
                                0,0,is_whole,kq,vq,nullptr,nullptr,0,nullptr,dst_m);
                if(ci>0) p::merge_attn_piece(acc_out.as(),acc_ml.as(),part_out.as(),piece_ml.as(),rows,heads,dim,s);
            }
            ck(g::stream_synchronize(s));
            g::metal::set_optimize(false);
            char lbl[64];
            std::snprintf(lbl,sizeof lbl,"flash256_basinkv_r256_%s",quant?"q8":"f16");
            bad+=compare(acc_out.read(ref.size()),ref,lbl,2e-3f);
        }
        // 7) D=256 Metal Graph capture & 2-launch replay + dual-stream FlashQStore isolation
        {
            const int dim=256,heads=16,kv=2,rows=37,total=160,pos=total-rows,n=kv*dim;
            auto keys=values(size_t(total)*n),vals=values(size_t(total)*n,.63f),query=values(size_t(rows)*heads*dim,.42f);
            Buffer dk(keys),dv(vals),dq(query),kc(size_t(total)*n*2),vc(size_t(total)*n*2),
                   ks(size_t(total)*n/32*2),vs(size_t(total)*n/32*2),out(size_t(rows)*heads*dim*4);
            p::store_q8(dk.as(),kc.as<int8_t>(),ks.as<uint16_t>(),n,0,total,s);
            p::store_q8(dv.as(),vc.as<int8_t>(),vs.as<uint16_t>(),n,0,total,s);
            ck(g::stream_synchronize(s));
            auto ck_d=kc.read<int8_t>(size_t(total)*n),cv_d=vc.read<int8_t>(size_t(total)*n);
            auto sk_d=ks.read<_Float16>(size_t(total)*n/32),sv_d=vs.read<_Float16>(size_t(total)*n/32);
            std::vector<float> k(size_t(total)*n),v(size_t(total)*n),qr=query,ref(size_t(rows)*heads*dim);
            for(int i=0;i<total*n;++i){k[i]=float(_Float16(ck_d[i]*float(sk_d[i/32])));v[i]=float(_Float16(cv_d[i]*float(sv_d[i/32])));}
            for(auto& x:qr) x=float(_Float16(x));
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int hi=pos+t;std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    const size_t off=(size_t(j)*kv+size_t(h/(heads/kv)))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr[(size_t(t)*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.0625);mx=std::max(mx,dot*.0625);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[size_t(j)]*v[(size_t(j)*kv+size_t(h/(heads/kv)))*dim+d];
                    ref[(size_t(t)*heads+h)*dim+d]=float(sum/denom);
                }
            }
            p::Kvq8 kq{kc.as<int8_t>(),ks.as<uint16_t>()},vq{vc.as<int8_t>(),vs.as<uint16_t>()};
            g::metal::set_optimize(true);
            ck(g::begin_capture(s));
            p::attend_batch(nullptr,dq.as(),nullptr,nullptr,pos,rows,nullptr,0,nullptr,out.as(),dim,heads,kv,.0625f,s,0,0,false,kq,vq);
            g::Graph graph;ck(g::end_capture(s,&graph));
            g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
            std::vector<float> sentinel(ref.size(),77.5f);
            out.put(sentinel.data(),sentinel.size()*4);
            ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            auto run1=out.read(ref.size());
            out.put(sentinel.data(),sentinel.size()*4);
            ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
            auto run2=out.read(ref.size());
            g::graph_exec_destroy(exec);g::graph_destroy(graph);
            g::metal::set_optimize(false);
            bad+=compare(run1,ref,"flash256_graph_run1_q8",2e-3f);
            bad+=compare(run2,run1,"flash256_graph_run2_q8",0.0f);

            g::Stream s1,s2;ck(g::stream_create(&s1));ck(g::stream_create(&s2));
            auto q2_h=values(size_t(rows)*heads*dim,-.73f);
            Buffer dq2(q2_h),out1(size_t(rows)*heads*dim*4),out2(size_t(rows)*heads*dim*4);
            std::vector<float> qr2=q2_h,ref2(size_t(rows)*heads*dim);
            for(auto& x:qr2) x=float(_Float16(x));
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int hi=pos+t;std::vector<double> sc;double mx=-1e100;
                for(int j=0;j<=hi;++j){
                    const size_t off=(size_t(j)*kv+size_t(h/(heads/kv)))*dim;double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(qr2[(size_t(t)*heads+h)*dim+d])*k[off+d];
                    sc.push_back(dot*.0625);mx=std::max(mx,dot*.0625);
                }
                double denom=0;for(auto& a:sc){a=std::exp(a-mx);denom+=a;}
                for(int d=0;d<dim;++d){
                    double sum=0;for(int j=0;j<=hi;++j) sum+=sc[size_t(j)]*v[(size_t(j)*kv+size_t(h/(heads/kv)))*dim+d];
                    ref2[(size_t(t)*heads+h)*dim+d]=float(sum/denom);
                }
            }
            g::metal::set_optimize(true);
            for(int rep=0;rep<4;++rep){
                p::attend_batch(nullptr,dq.as(),nullptr,nullptr,pos,rows,nullptr,0,nullptr,out1.as(),dim,heads,kv,.0625f,s1,0,0,false,kq,vq);
                p::attend_batch(nullptr,dq2.as(),nullptr,nullptr,pos,rows,nullptr,0,nullptr,out2.as(),dim,heads,kv,.0625f,s2,0,0,false,kq,vq);
            }
            ck(g::stream_synchronize(s1));ck(g::stream_synchronize(s2));
            g::metal::set_optimize(false);
            bad+=compare(out1.read(ref.size()),ref,"flash256_dual_stream_s1",2e-3f);
            bad+=compare(out2.read(ref2.size()),ref2,"flash256_dual_stream_s2",2e-3f);
            ck(g::stream_destroy(s1));ck(g::stream_destroy(s2));
        }
    }
    // store_q4, store_q4_at, dequant_q4_to_q8, merge_attn_piece parity
    {
        const int n=128,rows=4,ring=6,nb=n/32;
        auto x=values(size_t(rows)*n,1.2f);
        Buffer dx(x),q4(size_t(ring)*nb*18),codes(size_t(ring)*n),scales(size_t(ring)*nb*2),at(8);
        long long pos=4;at.put(&pos,8);
        p::store_q4_at(dx.as(),q4.as<p::block_q4_0>(),n,at.as<long long>(),rows,ring,s);
        ck(g::stream_synchronize(s));
        auto got_q4=q4.read<uint8_t>(size_t(ring)*nb*18);
        for(int r=0;r<rows;++r){
            const int cell=(int(pos)+r)%ring;
            for(int b=0;b<nb;++b){
                float amax=0,mval=0;
                for(int j=0;j<32;++j){float v=x[r*n+b*32+j],av=std::abs(v);if(av>amax||(av==amax&&v>mval)){amax=av;mval=v;}}
                float d=mval/-8.f,id=d!=0.f?1.f/d:0.f;
                const uint8_t* ptr=got_q4.data()+(size_t(cell)*nb+b)*18;
                _Float16 hd;std::memcpy(&hd,ptr,2);
                bad+=float(hd)!=float(_Float16(d));
                for(int j=0;j<16;++j){
                    int q0=std::clamp(int(std::trunc(x[r*n+b*32+j]*id+8.5f)),0,15);
                    int q1=std::clamp(int(std::trunc(x[r*n+b*32+j+16]*id+8.5f)),0,15);
                    bad+=ptr[2+j]!=uint8_t(q0|(q1<<4));
                }
            }
        }
        Buffer q4b(size_t(rows)*nb*18),c2(size_t(rows)*n),s2(size_t(rows)*nb*2);
        p::store_q4(dx.as(),q4b.as<p::block_q4_0>(),n,0,rows,s);
        p::dequant_q4_to_q8(q4b.as<p::block_q4_0>(),c2.as<int8_t>(),s2.as<uint16_t>(),n,rows,s,nullptr);
        ck(g::stream_synchronize(s));
        auto gb=q4b.read<uint8_t>(size_t(rows)*nb*18);
        auto gc=c2.read<int8_t>(size_t(rows)*n);
        auto gs=s2.read<_Float16>(size_t(rows)*nb);
        for(int r=0;r<rows;++r)for(int b=0;b<nb;++b){
            const uint8_t* ptr=gb.data()+(size_t(r)*nb+b)*18;
            _Float16 hd;std::memcpy(&hd,ptr,2);
            bad+=float(gs[r*nb+b])!=float(hd);
            for(int j=0;j<16;++j){
                bad+=gc[r*n+b*32+j]!=int8_t(int(ptr[2+j]&15)-8);
                bad+=gc[r*n+b*32+j+16]!=int8_t(int(ptr[2+j]>>4)-8);
            }
        }
        const int mr=2,mh=3,md=64;
        auto ao=values(mr*mh*md,1.f),po=values(mr*mh*md,.8f),am=values(mr*mh*2,1.5f),pm=values(mr*mh*2,1.2f);
        for(int i=0;i<mr*mh;++i){am[2*i+1]=std::abs(am[2*i+1])+0.5f;pm[2*i+1]=std::abs(pm[2*i+1])+0.5f;}
        std::vector<float> r_ao=ao,r_am=am;
        for(int i=0;i<mr*mh;++i){
            float m0=r_am[2*i],s0=r_am[2*i+1],m1=pm[2*i],s1=pm[2*i+1],mx=std::max(m0,m1);
            float w0=s0*std::exp(m0-mx),w1=s1*std::exp(m1-mx),ss=w0+w1;
            for(int d=0;d<md;++d) r_ao[i*md+d]=(w0*ao[i*md+d]+w1*po[i*md+d])/ss;
            r_am[2*i]=mx;r_am[2*i+1]=ss;
        }
        Buffer bao(ao),bam(am),bpo(po),bpm(pm);
        p::merge_attn_piece(bao.as(),bam.as(),bpo.as(),bpm.as(),mr,mh,md,s);
        ck(g::stream_synchronize(s));
        bad+=compare(bao.read(r_ao.size()),r_ao,"merge_attn_piece out",1e-5f);
        bad+=compare(bam.read(r_am.size()),r_am,"merge_attn_piece ml",1e-5f);
    }
    // Vectorized dim==128 Q8_0 decode/verify attention (poly_attention_128_q8_g8, _r2g6, _r4g4)
    // and hw_topo().gpu_cores-aware splits sizing parity + opt-in micro-timing.
    {
        auto compute_ref=[&](const std::vector<float>& query,const std::vector<float>& k,const std::vector<float>& v,
                             int heads,int kv,int rows,int pos,int window,int ring,bool whole,
                             std::vector<float>& ref_out,std::vector<float>& ref_ml,
                             double* min_delta_out=nullptr){
            constexpr int dim=128;
            const int per=heads/kv;
            ref_out.assign(size_t(rows)*heads*dim,0.0f);
            ref_ml.assign(size_t(rows)*heads*2,0.0f);
            double min_delta=0.0;
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int own=pos+t;
                const int lo=window>0?std::max(0,own-window+1):0;
                const int hi=whole?(pos+rows-1):own;
                const int kh=h/per;
                std::vector<double> sc;sc.reserve(size_t(std::max(0,hi-lo+1)));
                double mx=-1e100;
                for(int j=lo;j<=hi;++j){
                    const int slot=ring>0?(j%ring):j;
                    const size_t off=(size_t(slot)*kv+kh)*dim;
                    double dot=0;
                    for(int d=0;d<dim;++d) dot+=double(query[(size_t(t)*heads+h)*dim+d])*k[off+d];
                    const double s0=dot*0.125;
                    sc.push_back(s0);mx=std::max(mx,s0);
                }
                double denom=0;
                for(auto& a:sc){min_delta=std::min(min_delta,a-mx);a=std::exp(a-mx);denom+=a;}
                ref_ml[2*(size_t(t)*heads+h)]=denom>0?float(mx):-INFINITY;
                ref_ml[2*(size_t(t)*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0;
                    for(int j=lo;j<=hi;++j){
                        const int slot=ring>0?(j%ring):j;
                        sum+=sc[size_t(j-lo)]*v[(size_t(slot)*kv+kh)*dim+d];
                    }
                    ref_out[(size_t(t)*heads+h)*dim+d]=denom>0?float(sum/denom):0.0f;
                }
            }
            if(min_delta_out) *min_delta_out=min_delta;
        };
        auto check_results=[&](const Buffer& out,const Buffer& ml,const std::vector<float>& ref_out,
                               const std::vector<float>& ref_ml,int heads,int kv,int rows,int pos,
                               int window,int ring,bool whole,bool recorded,bool check_ml,bool quiet){
            auto got=out.read(ref_out.size());
            int mis=0;float most=0;
            for(size_t i=0;i<ref_out.size();++i){
                float d=std::abs(got[i]-ref_out[i]);most=std::max(most,d);
                mis+=!std::isfinite(got[i])||d>3e-5f*(1+std::abs(ref_out[i]));
            }
            if(mis||!quiet){
                std::printf("attn128_q8 %dQ/%dKV r=%d pos=%d w=%d ring=%d%s%s%s: %d mismatches, max error %g\n",
                            heads,kv,rows,pos,window,ring,whole?" whole":"",recorded?" rec":"",
                            check_ml?" ml":"",mis,most);
            }
            bad+=mis;
            if(check_ml){
                auto got_ml=ml.read(ref_ml.size());
                float max_m_rel=0,max_l_rel=0;int ml_bad=0;
                for(size_t i=0;i<size_t(rows)*heads;++i){
                    if(ref_ml[2*i+1]==0.0f){
                        ml_bad+=!(std::isinf(got_ml[2*i]) && got_ml[2*i]<0.0f) || got_ml[2*i+1]!=0.0f;
                    } else {
                        const float dm=std::abs(got_ml[2*i]-ref_ml[2*i])/(1.0f+std::abs(ref_ml[2*i]));
                        const float dl=std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1]));
                        max_m_rel=std::max(max_m_rel,dm);max_l_rel=std::max(max_l_rel,dl);
                        ml_bad+=!std::isfinite(got_ml[2*i])||!std::isfinite(got_ml[2*i+1])||dm>5e-5f||dl>1e-4f;
                    }
                }
                if(ml_bad){
                    std::fprintf(stderr,"FAIL attn128_q8 ml %dQ/%dKV r=%d pos=%d w=%d%s%s: max_m_rel=%.6g max_l_rel=%.6g\n",
                                 heads,kv,rows,pos,window,whole?" whole":"",recorded?" rec":"",max_m_rel,max_l_rel);
                    bad+=ml_bad;
                }
            }
        };
        auto test_attn128_q8=[&](int heads,int kv,int rows,int pos,int window,int ring,bool whole,
                                 bool run_direct,bool run_recorded,int room,bool check_ml,
                                 bool quiet=true,float q_scale=.42f){
            constexpr int dim=128;
            const int total=pos+rows,n=kv*dim;
            const int cache_rows=ring>0?ring:std::max(total,1);
            auto ksrc=values(size_t(cache_rows)*n),vsrc=values(size_t(cache_rows)*n,.63f),
                 query=values(size_t(rows)*heads*dim,q_scale);
            Buffer dk(ksrc),dv(vsrc),dq(query),
                   kcache(size_t(cache_rows)*n),vcache(size_t(cache_rows)*n),
                   kscale(size_t(cache_rows)*(n/32)*2),vscale(size_t(cache_rows)*(n/32)*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8),at(8);
            p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,cache_rows,s);
            p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,cache_rows,s);
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto cd=c.read<int8_t>(size_t(cache_rows)*n);
                auto sl=sc.read<_Float16>(size_t(cache_rows)*(n/32));
                std::vector<float> r(size_t(cache_rows)*n);
                for(size_t i=0;i<r.size();++i) r[i]=float(cd[i])*float(sl[i/32]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale);
            std::vector<float> ref_out,ref_ml;
            double min_delta=0.0;
            compute_ref(query,k,v,heads,kv,rows,pos,window,ring,whole,ref_out,ref_ml,&min_delta);
            if(q_scale>=16.0f && min_delta>=-126.0){
                std::fprintf(stderr,"FAIL high-dynamic-range test did not reach s-max < -126 (got %.3f)\n",min_delta);
                ++bad;
            }
            p::Kvq8 kq{kcache.as<int8_t>(),kscale.as<uint16_t>()},vq{vcache.as<int8_t>(),vscale.as<uint16_t>()};
            float* ml_ptr=check_ml?ml.as():nullptr;
            const bool prev_opt=g::metal::optimize();
            g::metal::set_optimize(true);
            auto fill_sentinel=[&](){
                if(pos<0 && !whole){
                    std::vector<float> so(size_t(rows)*heads*dim,123.45f),sm(size_t(rows)*heads*2,123.45f);
                    out.put(so.data(),so.size()*4);
                    if(check_ml) ml.put(sm.data(),sm.size()*4);
                }
            };
            if(run_direct){
                fill_sentinel();
                p::attend(dq.as(),nullptr,nullptr,pos,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,
                          window,ring,whole,nullptr,0,0,kq,vq,nullptr,0,ml_ptr);
                ck(g::stream_synchronize(s));
                check_results(out,ml,ref_out,ref_ml,heads,kv,rows,pos,window,ring,whole,false,check_ml,quiet);
            }
            if(run_recorded){
                fill_sentinel();
                long long position=pos;at.put(&position,8);
                ck(g::begin_capture(s));
                p::attend(dq.as(),nullptr,nullptr,0,rows,nullptr,2,out.as(),dim,heads,kv,.125f,s,
                          window,ring,whole,at.as<long long>(),room,0,kq,vq,nullptr,0,ml_ptr);
                g::Graph graph;ck(g::end_capture(s,&graph));
                g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
                ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
                g::graph_exec_destroy(exec);g::graph_destroy(graph);
                check_results(out,ml,ref_out,ref_ml,heads,kv,rows,pos,window,ring,whole,true,check_ml,quiet);
            }
            g::metal::set_optimize(prev_opt);
        };
        // 1) All GQA ratios (1, 2, 4, 6=Nanbeige 48Q/8KV, 8=32Q/4KV, 12) x rows={1,2,4,7,8} x pos={0,15,63,128,513}
        //    (reuse one Q8 KV cache per shape to avoid 150 redundant allocations/quantizations)
        const std::pair<int,int> gqa_shapes[]={{4,4},{8,4},{16,4},{48,8},{32,4},{24,2}};
        for(auto [h,kv]:gqa_shapes){
            constexpr int dim=128;
            const int cache_rows=513+8,n=kv*dim;
            auto ksrc=values(size_t(cache_rows)*n),vsrc=values(size_t(cache_rows)*n,.63f);
            Buffer dk(ksrc),dv(vsrc),kcache(size_t(cache_rows)*n),vcache(size_t(cache_rows)*n),
                   kscale(size_t(cache_rows)*(n/32)*2),vscale(size_t(cache_rows)*(n/32)*2);
            p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,cache_rows,s);
            p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,cache_rows,s);
            ck(g::stream_synchronize(s));
            auto decode=[&](Buffer& c,Buffer& sc){
                auto cd=c.read<int8_t>(size_t(cache_rows)*n);
                auto sl=sc.read<_Float16>(size_t(cache_rows)*(n/32));
                std::vector<float> r(size_t(cache_rows)*n);
                for(size_t i=0;i<r.size();++i) r[i]=float(cd[i])*float(sl[i/32]);
                return r;
            };
            auto k=decode(kcache,kscale),v=decode(vcache,vscale);
            p::Kvq8 kq{kcache.as<int8_t>(),kscale.as<uint16_t>()},vq{vcache.as<int8_t>(),vscale.as<uint16_t>()};
            const bool prev_opt=g::metal::optimize();
            g::metal::set_optimize(true);
            for(int rows:{1,2,4,7,8}){
                auto query=values(size_t(rows)*h*dim,.42f);
                Buffer dq(query),out(size_t(rows)*h*dim*4),ml(size_t(rows)*h*8);
                for(int pos:{0,15,63,128,513}){
                    const bool check_ml=(pos==15||pos==513);
                    std::vector<float> ref_out,ref_ml;
                    compute_ref(query,k,v,h,kv,rows,pos,0,0,false,ref_out,ref_ml);
                    p::attend(dq.as(),nullptr,nullptr,pos,rows,nullptr,2,out.as(),dim,h,kv,.125f,s,
                              0,0,false,nullptr,0,0,kq,vq,nullptr,0,check_ml?ml.as():nullptr);
                    ck(g::stream_synchronize(s));
                    check_results(out,ml,ref_out,ref_ml,h,kv,rows,pos,0,0,false,false,check_ml,true);
                }
            }
            g::metal::set_optimize(prev_opt);
        }
        // 2) Long context (reusing CPU ref across direct + recorded): pos=1025 broad, pos=4096 targeted
        for(auto [h,kv]:{std::pair{4,4},{16,4}})
            for(int rows:{1,4,8})
                test_attn128_q8(h,kv,rows,1025,0,0,false,true,true,2048,true);
        for(int rows:{1,4})
            test_attn128_q8(48,8,rows,4096,0,0,false,true,true,8192,true,false);
        test_attn128_q8(48,8,8,1025,0,0,false,true,true,2048,true);
        test_attn128_q8(32,4,4,4096,0,0,false,true,true,8192,true,false);
        // 3) Single captured GraphExec replayed across empty-split / causal-boundary / multi-split *at positions
        for(auto [h,kv]:{std::pair{16,4},{48,8},{32,4}})
            for(int rows:{1,4,7,8}){
                constexpr int dim=128;
                const int max_pos=512,cache_rows=max_pos+rows,n=kv*dim;
                auto ksrc=values(size_t(cache_rows)*n),vsrc=values(size_t(cache_rows)*n,.63f),
                     query=values(size_t(rows)*h*dim,.42f);
                Buffer dk(ksrc),dv(vsrc),dq(query),
                       kcache(size_t(cache_rows)*n),vcache(size_t(cache_rows)*n),
                       kscale(size_t(cache_rows)*(n/32)*2),vscale(size_t(cache_rows)*(n/32)*2),
                       out(size_t(rows)*h*dim*4),ml(size_t(rows)*h*8),at(8);
                p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,cache_rows,s);
                p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,cache_rows,s);
                ck(g::stream_synchronize(s));
                auto decode=[&](Buffer& c,Buffer& sc){
                    auto cd=c.read<int8_t>(size_t(cache_rows)*n);
                    auto sl=sc.read<_Float16>(size_t(cache_rows)*(n/32));
                    std::vector<float> r(size_t(cache_rows)*n);
                    for(size_t i=0;i<r.size();++i) r[i]=float(cd[i])*float(sl[i/32]);
                    return r;
                };
                auto k=decode(kcache,kscale),v=decode(vcache,vscale);
                p::Kvq8 kq{kcache.as<int8_t>(),kscale.as<uint16_t>()},vq{vcache.as<int8_t>(),vscale.as<uint16_t>()};
                const bool prev_opt=g::metal::optimize();
                g::metal::set_optimize(true);
                long long position=0;at.put(&position,8);
                ck(g::begin_capture(s));
                p::attend(dq.as(),nullptr,nullptr,0,rows,nullptr,2,out.as(),dim,h,kv,.125f,s,
                          0,0,false,at.as<long long>(),4096,0,kq,vq,nullptr,0,ml.as());
                g::Graph graph;ck(g::end_capture(s,&graph));
                g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
                for(int pos:{0,15,31,32,62,63,512}){
                    position=pos;at.put(&position,8);
                    ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
                    std::vector<float> ref_out,ref_ml;
                    compute_ref(query,k,v,h,kv,rows,pos,0,0,false,ref_out,ref_ml);
                    check_results(out,ml,ref_out,ref_ml,h,kv,rows,pos,0,0,false,true,true,true);
                }
                g::graph_exec_destroy(exec);g::graph_destroy(graph);
                g::metal::set_optimize(prev_opt);
            }
        // 4) SWA + ring wrap-around (window=64/ring=96 and window=512/ring=640), causal & whole, direct & recorded
        for(auto [h,kv]:{std::pair{4,4},{16,4},{48,8},{32,4}})
            for(int rows:{1,4,7,8})
                for(bool whole:{false,true}){
                    test_attn128_q8(h,kv,rows,128,64,96,whole,true,false,0,true);
                    test_attn128_q8(h,kv,rows,513,64,96,whole,true,rows==4,1024,true);
                    if(rows==4 || rows==8)
                        test_attn128_q8(h,kv,rows,1025,512,640,whole,true,false,0,rows==4);
                }
        test_attn128_q8(48,8,4,4096,512,640,false,true,true,8192,true);
        // 5) whole=true with negative pos (BasinKV-style full-chunk piece where m < rows)
        for(auto [h,kv]:{std::pair{16,4},{48,8},{32,4}})
            test_attn128_q8(h,kv,8,-4,0,0,true,true,false,0,true);
        // 5b) Empty-key rows (pos < 0, whole = false): all-empty and partial-empty rows across g8/r2g6/r4g4,
        //     both direct (splits=1) and recorded (splits>1), verifying sentinel overwrite to out=0 and ml={-INF,0}.
        for(auto [h,kv]:{std::pair{16,4},{48,8},{32,4}}){
            test_attn128_q8(h,kv,1,-1,0,0,false,true,true,1024,true);
            test_attn128_q8(h,kv,2,-4,0,0,false,true,true,1024,true);
            test_attn128_q8(h,kv,4,-4,0,0,false,true,true,1024,true);
            test_attn128_q8(h,kv,4,-2,0,0,false,true,true,1024,true);
            test_attn128_q8(h,kv,8,-3,0,0,false,true,true,1024,true);
        }
        // 6) Non-divisible tail GQA tiles (gt > 0 && nh_tile < H_MAX) for r2g6 and r4g4
        for(auto [h,kv]:{std::pair{20,4},{28,4},{18,2},{20,2}})
            for(int rows:{2,4,8})
                for(int pos:{15,513})
                    test_attn128_q8(h,kv,rows,pos,0,0,false,true,pos==513 && rows==4,1024,true);
        test_attn128_q8(22,2,5,513,0,0,false,true,true,1024,true);
        // 7) rows > 8 under use_128_q8 (opt=true): rows=9 (split) and rows=32 (non-split groups=1)
        for(auto [h,kv]:{std::pair{48,8},{32,4}})
            for(int rows:{9,32})
                for(int pos:{15,513})
                    test_attn128_q8(h,kv,rows,pos,0,0,false,true,false,0,true);
        // 8) High dynamic range logits (q_scale=32 -> s-max < -126 underflow & large |maximum|) across splits==1 and >1
        for(int pos:{15,63,513}){
            test_attn128_q8(48,8,1,pos,0,0,false,true,false,0,true,true,32.0f);
            test_attn128_q8(48,8,4,pos,0,0,false,true,false,0,true,true,32.0f);
            test_attn128_q8(32,4,4,pos,0,0,false,true,false,0,true,true,32.0f);
        }
        // 9) hw_topo().gpu_cores override (simulating 80-core M5 Ultra target_splits up to 32)
        {
            p::metal_detail::MetalHwTopo sim=p::metal_detail::hw_topo();
            sim.gpu_cores=80;
            p::metal_detail::set_hw_topo_override_for_test(&sim);
            test_attn128_q8(48,8,1,1025,0,0,false,true,false,0,true);
            test_attn128_q8(48,8,4,1025,0,0,false,true,false,0,true);
            test_attn128_q8(32,4,4,1025,0,0,false,true,false,0,true);
            test_attn128_q8(48,8,1,4096,0,0,false,true,false,0,true);
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
        std::printf("attn128_q8 parity matrix done (bad=%d)\n",bad);

        // 11) Opt-in micro-benchmark & direct parity: old poly_attention_128 (opt=false) vs new 128_q8 (opt=true)
        const char* run_bench=std::getenv("STRATA_METAL_ATTN_BENCH");
        if(run_bench && std::strcmp(run_bench,"1")==0){
            auto bench_128_q8=[&](int heads,int kv,int pos,int rows){
                constexpr int dim=128;
                const int total=pos+rows,n=kv*dim;
                auto ksrc=values(size_t(total)*n),vsrc=values(size_t(total)*n,.63f),
                     query=values(size_t(rows)*heads*dim,.42f);
                Buffer dk(ksrc),dv(vsrc),dq(query),
                       kcache(size_t(total)*n),vcache(size_t(total)*n),
                       kscale(size_t(total)*(n/32)*2),vscale(size_t(total)*(n/32)*2),
                       out_old(size_t(rows)*heads*dim*4),out_new(size_t(rows)*heads*dim*4);
                p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,total,s);
                p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,total,s);
                ck(g::stream_synchronize(s));
                p::Kvq8 kq{kcache.as<int8_t>(),kscale.as<uint16_t>()},vq{vcache.as<int8_t>(),vscale.as<uint16_t>()};
                const bool prev_opt=g::metal::optimize();
                auto measure=[&](bool opt,float* dst){
                    g::metal::set_optimize(opt);
                    for(int w=0;w<3;++w)
                        p::attend(dq.as(),nullptr,nullptr,pos,rows,nullptr,2,dst,dim,heads,kv,.125f,s,0,0,false,nullptr,0,0,kq,vq);
                    ck(g::stream_synchronize(s));
                    const int iters=20;
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<iters;++i)
                        p::attend(dq.as(),nullptr,nullptr,pos,rows,nullptr,2,dst,dim,heads,kv,.125f,s,0,0,false,nullptr,0,0,kq,vq);
                    ck(g::stream_synchronize(s));
                    const auto t1=std::chrono::steady_clock::now();
                    return std::chrono::duration<double,std::micro>(t1-t0).count()/double(iters);
                };
                const double us_old=measure(false,out_old.as());
                const double us_new=measure(true,out_new.as());
                g::metal::set_optimize(prev_opt);
                auto vo=out_old.read(size_t(rows)*heads*dim),vn=out_new.read(size_t(rows)*heads*dim);
                float max_diff=0;int mis=0;
                for(size_t i=0;i<vo.size();++i){
                    float d=std::abs(vn[i]-vo[i]);max_diff=std::max(max_diff,d);
                    mis+=!std::isfinite(vn[i])||d>1e-4f*(1+std::abs(vo[i]));
                }
                bad+=mis;
                std::printf("bench attn128_q8 %dQ/%dKV pos=%d rows=%d: old=%.1fus new=%.1fus speedup=%.2fx (vs_old max_diff=%.3g mis=%d)\n",
                            heads,kv,pos,rows,us_old,us_new,us_old/std::max(us_new,1e-6),max_diff,mis);
            };
            bench_128_q8(48,8,4096,1);
            bench_128_q8(48,8,4096,4);
            bench_128_q8(48,8,4096,8);
            bench_128_q8(48,8,12288,1);
            bench_128_q8(48,8,12288,4);
            bench_128_q8(32,4,4096,4);
        }
    }
    // Vectorized dim == 256 decode attention parity (Q8_0 & FP16: g1/g2/g4/g4p & r2g1/r2g2/r2g4),
    // MSL 3.1 compile gate for attention.metal, ring wrapping (exact & slack), ml_out, sinks guard,
    // Metal Graph multi-position replay, high dynamic range logits, and hw_topo().gpu_cores scaling.
    {
        // 0) Explicit MSL 3.1 compile gate for attention.metal and all dim=256 fast + legacy entry points.
        {
            NS::AutoreleasePool* pool=NS::AutoreleasePool::alloc()->init();
            std::string attn_path(STRATA_POLY_FLASH_MMA_SOURCE);
            const auto slash=attn_path.find_last_of('/');
            attn_path=(slash==std::string::npos?std::string():attn_path.substr(0,slash+1))+"attention.metal";
            std::ifstream f(attn_path);
            if(!f){ std::fprintf(stderr,"FAIL cannot read %s\n",attn_path.c_str()); ++bad; }
            else {
                const std::string src{std::istreambuf_iterator<char>(f),{}};
                MTL::Device* dev=g::metal::device();
                MTL::CompileOptions* co=MTL::CompileOptions::alloc()->init();
                co->setLanguageVersion(MTL::LanguageVersion3_1);
                co->setMathMode(MTL::MathModeSafe);
                NS::Error* err=nullptr;
                MTL::Library* lib=dev->newLibrary(NS::String::string(src.c_str(),NS::UTF8StringEncoding),co,&err);
                co->release();
                if(!lib){
                    std::fprintf(stderr,"FAIL attention.metal MSL 3.1 compile: %s\n",
                                 err?err->localizedDescription()->utf8String():"unknown");
                    ++bad;
                } else {
                    for(const char* fn:{
                        "poly_attention_256_q8_g4_legacy",
                        "poly_attention_256_q8_g1","poly_attention_256_q8_g2",
                        "poly_attention_256_q8_g4","poly_attention_256_q8_g4p",
                        "poly_attention_256_q8_g1_ring","poly_attention_256_q8_g2_ring",
                        "poly_attention_256_q8_g4_ring","poly_attention_256_q8_g4p_ring",
                        "poly_attention_256_f16_g1","poly_attention_256_f16_g2",
                        "poly_attention_256_f16_g4","poly_attention_256_f16_g4p",
                        "poly_attention_256_f16_g1_ring","poly_attention_256_f16_g2_ring",
                        "poly_attention_256_f16_g4_ring","poly_attention_256_f16_g4p_ring",
                        "poly_attention_256_q8_r2g1","poly_attention_256_q8_r2g2",
                        "poly_attention_256_q8_r2g4","poly_attention_256_q8_r2g4p",
                        "poly_attention_256_q8_r2g1_ring","poly_attention_256_q8_r2g2_ring",
                        "poly_attention_256_q8_r2g4_ring","poly_attention_256_q8_r2g4p_ring",
                        "poly_attention_256_f16_r2g1","poly_attention_256_f16_r2g2",
                        "poly_attention_256_f16_r2g4","poly_attention_256_f16_r2g4p",
                        "poly_attention_256_f16_r2g1_ring","poly_attention_256_f16_r2g2_ring",
                        "poly_attention_256_f16_r2g4_ring","poly_attention_256_f16_r2g4p_ring"}){
                        MTL::Function* k=lib->newFunction(NS::String::string(fn,NS::UTF8StringEncoding));
                        if(!k){ std::fprintf(stderr,"FAIL attention.metal missing kernel %s\n",fn); ++bad; }
                        else k->release();
                    }
                    std::printf("attention.metal MSL 3.1 compile gate: OK\n");
                    lib->release();
                }
            }
            pool->release();
        }

        int cases_run=0;
        auto compute_ref256=[&](const std::vector<float>& query,const std::vector<float>& k,const std::vector<float>& v,
                                int heads,int kv,int rows,int pos,int window,int ring,bool whole,float scale,
                                std::vector<float>& ref_out,std::vector<float>& ref_ml){
            constexpr int dim=256;
            const int per=heads/kv;
            ref_out.assign(size_t(rows)*heads*dim,0.0f);
            ref_ml.assign(size_t(rows)*heads*2,0.0f);
            for(int t=0;t<rows;++t)for(int h=0;h<heads;++h){
                const int own=pos+t;
                const int lo=window>0?std::max(0,own-window+1):0;
                const int hi=whole?(pos+rows-1):own;
                const int kh=h/per;
                std::vector<double> sc;sc.reserve(size_t(std::max(0,hi-lo+1)));
                double mx=-1e100;
                for(int j=lo;j<=hi;++j){
                    const int slot=ring>0?(j%ring):j;
                    const size_t off=(size_t(slot)*kv+kh)*dim;
                    double dot=0.0;
                    for(int d=0;d<dim;++d) dot+=double(query[(size_t(t)*heads+h)*dim+d])*double(k[off+d]);
                    const double sv=dot*double(scale);
                    sc.push_back(sv);mx=std::max(mx,sv);
                }
                double denom=0.0;
                for(auto& x:sc){x=std::exp(x-mx);denom+=x;}
                ref_ml[2*(size_t(t)*heads+h)]=denom>0.0?float(mx):-INFINITY;
                ref_ml[2*(size_t(t)*heads+h)+1]=float(denom);
                for(int d=0;d<dim;++d){
                    double sum=0.0;
                    for(int j=lo;j<=hi;++j){
                        const int slot=ring>0?(j%ring):j;
                        sum+=sc[size_t(j-lo)]*double(v[(size_t(slot)*kv+kh)*dim+d]);
                    }
                    ref_out[(size_t(t)*heads+h)*dim+d]=denom>0.0?float(sum/denom):0.0f;
                }
            }
        };
        auto check_ref256=[&](const Buffer& out,const Buffer& ml,const std::vector<float>& ref_out,
                              const std::vector<float>& ref_ml,const char* label,bool check_ml){
            auto got=out.read(ref_out.size());
            int mis=0;float most=0.0f;
            for(size_t i=0;i<ref_out.size();++i){
                const float d=std::abs(got[i]-ref_out[i]);most=std::max(most,d);
                mis+=!std::isfinite(got[i])||d>3e-5f*(1.0f+std::abs(ref_out[i]));
            }
            if(mis) std::fprintf(stderr,"FAIL %s: %d mismatches, max error %g\n",label,mis,most);
            bad+=mis;
            if(check_ml){
                auto got_ml=ml.read(ref_ml.size());
                int ml_bad=0;float max_m=0.0f,max_l=0.0f;
                for(size_t i=0;i<ref_ml.size()/2;++i){
                    if(ref_ml[2*i+1]==0.0f){
                        ml_bad+=!(std::isinf(got_ml[2*i]) && got_ml[2*i]<0.0f) || got_ml[2*i+1]!=0.0f;
                    } else {
                        const float dm=std::abs(got_ml[2*i]-ref_ml[2*i])/(1.0f+std::abs(ref_ml[2*i]));
                        const float dl=std::abs(got_ml[2*i+1]-ref_ml[2*i+1])/std::max(1e-6f,std::abs(ref_ml[2*i+1]));
                        max_m=std::max(max_m,dm);max_l=std::max(max_l,dl);
                        ml_bad+=!std::isfinite(got_ml[2*i])||!std::isfinite(got_ml[2*i+1])||dm>5e-5f||dl>5e-5f;
                    }
                }
                if(ml_bad) std::fprintf(stderr,"FAIL %s ml: %d bad (max_m_rel=%g max_l_rel=%g)\n",label,ml_bad,max_m,max_l);
                bad+=ml_bad;
            }
            ++cases_run;
        };
        auto test_attn256=[&](bool quant,int heads,int kv,int rows,int pos,int window,int ring,bool whole,
                              bool check_ml=false,float q_scale=1.0f,bool recorded=false,int room=0){
            constexpr int dim=256;
            const float scale=0.0625f;
            const int total=pos+rows;
            const int cache_rows=ring>0?ring:std::max(total,1);
            const int n=kv*dim;
            auto ksrc=values(size_t(cache_rows)*n),vsrc=values(size_t(cache_rows)*n,.63f),
                 qsrc=values(size_t(rows)*heads*dim,.42f);
            if(q_scale!=1.0f) for(auto& x:qsrc) x*=q_scale;
            Buffer dk(ksrc),dv(vsrc),dq(qsrc),
                   kcache(size_t(cache_rows)*n*(quant?1:2)),vcache(size_t(cache_rows)*n*(quant?1:2)),
                   kscale(size_t(cache_rows)*(n/32)*2),vscale(size_t(cache_rows)*(n/32)*2),
                   out(size_t(rows)*heads*dim*4),ml(size_t(rows)*heads*8),at(8);
            if(quant){
                p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,cache_rows,s);
                p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,cache_rows,s);
            } else {
                p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,cache_rows,s);
                p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,cache_rows,s);
            }
            ck(g::stream_synchronize(s));
            auto decode_cache=[&](Buffer& c,Buffer& sc){
                std::vector<float> r(size_t(cache_rows)*n);
                if(quant){
                    auto cd=c.read<int8_t>(size_t(cache_rows)*n);
                    auto sl=sc.read<_Float16>(size_t(cache_rows)*(n/32));
                    for(size_t i=0;i<r.size();++i) r[i]=float(cd[i])*float(sl[i/32]);
                } else {
                    auto hf=c.read<_Float16>(size_t(cache_rows)*n);
                    for(size_t i=0;i<r.size();++i) r[i]=float(hf[i]);
                }
                return r;
            };
            auto kdec=decode_cache(kcache,kscale),vdec=decode_cache(vcache,vscale);
            std::vector<float> ref_out,ref_ml;
            compute_ref256(qsrc,kdec,vdec,heads,kv,rows,pos,window,ring,whole,scale,ref_out,ref_ml);
            p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,quant?kscale.as<uint16_t>():nullptr};
            p::Kvq8 vq{quant?vcache.as<int8_t>():nullptr,quant?vscale.as<uint16_t>():nullptr};
            const uint16_t* kp=quant?nullptr:kcache.as<uint16_t>();
            const uint16_t* vp=quant?nullptr:vcache.as<uint16_t>();
            const bool prev_opt=g::metal::optimize();
            g::metal::set_optimize(true);
            if(pos<0 && !whole){
                std::vector<float> so(size_t(rows)*heads*dim,123.45f),sm(size_t(rows)*heads*2,123.45f);
                out.put(so.data(),so.size()*4);
                if(check_ml) ml.put(sm.data(),sm.size()*4);
            }
            if(recorded){
                long long p_val=pos;at.put(&p_val,8);
                ck(g::begin_capture(s));
                p::attend(dq.as(),kp,vp,0,rows,nullptr,2,out.as(),dim,heads,kv,scale,s,window,ring,whole,
                          at.as<long long>(),room,0,kq,vq,nullptr,0,check_ml?ml.as():nullptr);
                g::Graph graph;ck(g::end_capture(s,&graph));
                g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
                ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
                g::graph_exec_destroy(exec);g::graph_destroy(graph);
            } else {
                p::attend(dq.as(),kp,vp,pos,rows,nullptr,2,out.as(),dim,heads,kv,scale,s,window,ring,whole,
                          nullptr,0,0,kq,vq,nullptr,0,check_ml?ml.as():nullptr);
                ck(g::stream_synchronize(s));
            }
            g::metal::set_optimize(prev_opt);
            char lbl[160];
            std::snprintf(lbl,sizeof lbl,"attn256_%s %dQ/%dKV r=%d pos=%d w=%d ring=%d%s%s%s",
                          quant?"q8":"f16",heads,kv,rows,pos,window,ring,
                          whole?" whole":"",recorded?" rec":"",check_ml?" ml":"");
            check_ref256(out,ml,ref_out,ref_ml,lbl,check_ml);
        };

        // 1) All GQA ratios per={1,2,3,4,6,8} x rows={1,2,3,4,8} x Q8_0 & FP16 across short/split keys
        for(bool quant:{true,false}){
            for(int per:{1,2,3,4,6,8}){
                for(int rows:{1,2,3,4,8}){
                    const int kv=2,heads=per*kv;
                    test_attn256(quant,heads,kv,rows,17-1,0,0,false,rows<=2);
                    test_attn256(quant,heads,kv,rows,512-rows,0,0,false,rows==1||rows==4);
                }
            }
        }
        // 2) Exact keys edge matrix: keys={1,17,128,512,2048,8192} x rows={1,2,4} x Q8_0 & FP16 (kv=4, heads=16)
        for(bool quant:{true,false}){
            for(int keys:{1,17,128,512,2048}){
                for(int rows:{1,2,4}){
                    if(keys<rows) continue;
                    test_attn256(quant,16,4,rows,keys-rows,0,0,false,true);
                }
            }
            // Long context keys=8192 (rows=1, 2, 4)
            test_attn256(quant,8,2,1,8191,0,0,false,true);
            test_attn256(quant,8,2,2,8190,0,0,false,true);
            test_attn256(quant,8,2,4,8188,0,0,false,false);
        }
        // 3) Window & ring matrix: unwrapped (pos<=ring), wrapped (pos>ring), slack ring (ring>window),
        //    tiny ring (ring < groups / step_mod), and whole={false,true}
        for(bool quant:{true,false}){
            for(int rows:{1,2,3,4}){
                for(bool whole:{false,true}){
                    // ring=512, window=512: unwrapped (pos=200) and wrapped (pos=1200)
                    test_attn256(quant,16,4,rows,200,512,512,whole,true);
                    test_attn256(quant,16,4,rows,1200,512,512,whole,true);
                    // slack ring=1536, window=512: unwrapped (pos=400), wrapped once (pos=2100), wrapped twice (pos=3700)
                    test_attn256(quant,16,4,rows,400,512,1536,whole,false);
                    test_attn256(quant,16,4,rows,2100,512,1536,whole,true);
                    test_attn256(quant,16,4,rows,3700,512,1536,whole,false);
                    // tiny ring=7 (< 16 SGs) with window=5 and window=0
                    test_attn256(quant,8,2,rows,30,5,7,whole,false);
                    test_attn256(quant,8,2,rows,200,0,7,whole,false);
                }
            }
            // Extreme 1-key peel cases where core_lo > core_hi (window=1, rows=2)
            test_attn256(quant,16,4,2,0,1,0,false,true);
            test_attn256(quant,16,4,2,10,1,7,false,true);
            test_attn256(quant,16,4,2,63,0,0,false,true); // split boundary with 1-key last split
        }
        // 4) rows > 8 fallback to r1 (rows=9 split, rows=32 non-split)
        for(bool quant:{true,false}){
            test_attn256(quant,16,4,9,520,0,0,false,false);
            test_attn256(quant,16,4,32,200,0,0,false,false);
        }
        // 5) High dynamic range logits (q_scale=32.0f -> exp2 underflow & large |maximum|)
        for(bool quant:{true,false}){
            for(int rows:{1,2,4}){
                for(int pos:{16,64,513}){
                    test_attn256(quant,16,4,rows,pos,0,0,false,true,32.0f);
                }
            }
        }
        // 6) Metal Graph capture (room=4096) & multi-position replay (*at = 0, 16, 1024) for Q8_0 & FP16
        for(bool quant:{true,false}){
            for(int rows:{1,2,3}){
                for(int ring:{0,512}){
                    const int window=ring?512:0;
                    const int cache_rows=ring?ring:1100;
                    const int heads=16,kv=4,n=kv*256;
                    auto ksrc=values(size_t(cache_rows)*n),vsrc=values(size_t(cache_rows)*n,.63f),
                         qsrc=values(size_t(rows)*heads*256,.42f);
                    Buffer dk(ksrc),dv(vsrc),dq(qsrc),
                           kcache(size_t(cache_rows)*n*(quant?1:2)),vcache(size_t(cache_rows)*n*(quant?1:2)),
                           kscale(size_t(cache_rows)*(n/32)*2),vscale(size_t(cache_rows)*(n/32)*2),
                           out(size_t(rows)*heads*256*4),ml(size_t(rows)*heads*8),at(8);
                    if(quant){
                        p::store_q8(dk.as(),kcache.as<int8_t>(),kscale.as<uint16_t>(),n,0,cache_rows,s);
                        p::store_q8(dv.as(),vcache.as<int8_t>(),vscale.as<uint16_t>(),n,0,cache_rows,s);
                    } else {
                        p::store_f16(dk.as(),kcache.as<uint16_t>(),n,0,cache_rows,s);
                        p::store_f16(dv.as(),vcache.as<uint16_t>(),n,0,cache_rows,s);
                    }
                    ck(g::stream_synchronize(s));
                    std::vector<float> kdec(size_t(cache_rows)*n),vdec(size_t(cache_rows)*n);
                    if(quant){
                        auto ck_v=kcache.read<int8_t>(kdec.size()),cv_v=vcache.read<int8_t>(vdec.size());
                        auto sk_v=kscale.read<_Float16>(kdec.size()/32),sv_v=vscale.read<_Float16>(vdec.size()/32);
                        for(size_t i=0;i<kdec.size();++i){kdec[i]=float(ck_v[i])*float(sk_v[i/32]);vdec[i]=float(cv_v[i])*float(sv_v[i/32]);}
                    } else {
                        auto hk=kcache.read<_Float16>(kdec.size()),hv=vcache.read<_Float16>(vdec.size());
                        for(size_t i=0;i<kdec.size();++i){kdec[i]=float(hk[i]);vdec[i]=float(hv[i]);}
                    }
                    p::Kvq8 kq{quant?kcache.as<int8_t>():nullptr,quant?kscale.as<uint16_t>():nullptr};
                    p::Kvq8 vq{quant?vcache.as<int8_t>():nullptr,quant?vscale.as<uint16_t>():nullptr};
                    const uint16_t* kp=quant?nullptr:kcache.as<uint16_t>();
                    const uint16_t* vp=quant?nullptr:vcache.as<uint16_t>();
                    long long init_pos=0;at.put(&init_pos,8);
                    const bool prev_opt=g::metal::optimize();
                    g::metal::set_optimize(true);
                    ck(g::begin_capture(s));
                    p::attend(dq.as(),kp,vp,0,rows,nullptr,2,out.as(),256,heads,kv,.0625f,s,window,ring,false,
                              at.as<long long>(),4096,0,kq,vq,nullptr,0,ml.as());
                    g::Graph graph;ck(g::end_capture(s,&graph));
                    g::GraphExec exec;ck(g::graph_instantiate(&exec,graph));
                    for(int replay_pos:{0,16,1024}){
                        long long rp=replay_pos;at.put(&rp,8);
                        ck(g::graph_launch(exec,s));ck(g::stream_synchronize(s));
                        std::vector<float> ref_out,ref_ml;
                        compute_ref256(qsrc,kdec,vdec,heads,kv,rows,replay_pos,window,ring,false,.0625f,ref_out,ref_ml);
                        char lbl[128];
                        std::snprintf(lbl,sizeof lbl,"attn256_graph_%s r=%d ring=%d replay_pos=%d",
                                      quant?"q8":"f16",rows,ring,replay_pos);
                        check_ref256(out,ml,ref_out,ref_ml,lbl,true);
                    }
                    g::graph_exec_destroy(exec);g::graph_destroy(graph);
                    g::metal::set_optimize(prev_opt);
                }
            }
        }
        // 7) hw_topo().gpu_cores scaling parity across M1/M4 (10), Max (40), Ultra (80)
        for(int sim_cores:{10,40,80}){
            p::metal_detail::MetalHwTopo sim=p::metal_detail::hw_topo();
            sim.gpu_cores=sim_cores;
            p::metal_detail::set_hw_topo_override_for_test(&sim);
            for(bool quant:{true,false}){
                for(int rows:{1,2,4}){
                    test_attn256(quant,16,4,rows,512-rows,512,1536,false,false);
                    test_attn256(quant,16,4,rows,2048-rows,0,0,false,false);
                }
            }
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
        // 7b) Empty-key rows (pos < 0, whole = false): all-empty and partial-empty rows across Q8_0/FP16,
        //     g1/g2/g4/g4p & r2 variants, linear & ring, direct (splits=1) & recorded (splits>1), with sentinel overwrite.
        for(bool quant:{true,false}){
            for(int per:{1,2,4,6}){
                const int kv=2,heads=per*kv;
                for(int ring:{0,128}){
                    const int win=ring?64:0;
                    test_attn256(quant,heads,kv,1,-1,win,ring,false,true,1.0f,false,0);
                    test_attn256(quant,heads,kv,1,-1,win,ring,false,true,1.0f,true,1024);
                    test_attn256(quant,heads,kv,2,-2,win,ring,false,true,1.0f,false,0);
                    test_attn256(quant,heads,kv,2,-2,win,ring,false,true,1.0f,true,1024);
                    test_attn256(quant,heads,kv,2,-1,win,ring,false,true,1.0f,false,0);
                    test_attn256(quant,heads,kv,2,-1,win,ring,false,true,1.0f,true,1024);
                    test_attn256(quant,heads,kv,4,-2,win,ring,false,true,1.0f,false,0);
                    test_attn256(quant,heads,kv,4,-2,win,ring,false,true,1.0f,true,1024);
                    test_attn256(quant,heads,kv,3,-1,win,ring,false,true,1.0f,false,0);
                }
            }
        }
        // 8) sinks != nullptr guard: must still throw std::invalid_argument under dim=256 fast path
        {
            Buffer dq(16*256*4),kf(16*4*256*2),vf(16*4*256*2),kq_c(16*4*256),kq_s(16*4*8*2),out(16*256*4),sinks(16*4);
            const bool prev_opt=g::metal::optimize();
            g::metal::set_optimize(true);
            for(bool quant:{true,false}){
                p::Kvq8 kq{quant?kq_c.as<int8_t>():nullptr,quant?kq_s.as<uint16_t>():nullptr};
                bool threw=false;
                try {
                    p::attend(dq.as(),quant?nullptr:kf.as<uint16_t>(),quant?nullptr:vf.as<uint16_t>(),
                              8,1,nullptr,2,out.as(),256,16,4,.0625f,s,0,0,false,nullptr,0,0,kq,kq,sinks.as());
                } catch(const std::invalid_argument&) {
                    threw=true;
                }
                if(!threw){ std::fprintf(stderr,"FAIL attn256_%s sinks!=nullptr did not throw\n",quant?"q8":"f16"); ++bad; }
                ++cases_run;
            }
            g::metal::set_optimize(prev_opt);
        }
        const char* fast_env=std::getenv("STRATA_METAL_ATTN256_FAST");
        std::printf("attn256_fast parity matrix done (STRATA_METAL_ATTN256_FAST=%s): %d cases, bad=%d\n",
                    fast_env?fast_env:"unset(default=1)",cases_run,bad);
    }
    ck(g::stream_destroy(s));return bad?1:0;
}
