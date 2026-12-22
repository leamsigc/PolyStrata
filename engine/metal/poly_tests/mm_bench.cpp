// metal/poly_tests/mm_bench.cpp - Mmq::mul's time on the shapes of a prompt batch, for each of mm.metal's tiles and for
// poly_mul.  The dense projection takes poly_dq and poly_gemm whatever the tile.  Not a test: run by hand.
//   poly_mm_bench [reps [tokens, default 1,024 [model lfm|qwen|inkling, default lfm [tiles "TM,TN,TK,SG;..."]]]]
// lfm: LFM2.5-24B-A2B (64 experts of 2,048 x 1,536, 4 a token, UD-Q3_K_XL's types); qwen: Qwen3.6-35B-A3B (256 experts
// of 2,048 x 512, 8 a token, UD-Q2_K_XL's types); inkling: Inkling 2 Mini (128 experts of 2,304 x 1,152, 8 a token).
#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "mmq.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <chrono>
#include <random>
#include <sstream>
#include <string>
#include <vector>
namespace k=strata::kernels;
namespace p=strata::poly;
int main(int argc,char** argv){
    const int reps=argc>1?std::atoi(argv[1]):20;
    const int tokens=argc>2?std::atoi(argv[2]):1024;
    const std::string model=argc>3?argv[3]:"lfm";
    const bool qwen=model=="qwen";
    const bool inkling=model=="inkling";
    std::vector<std::string> tile_names=inkling
        ?std::vector<std::string>{"default","32,64,64,4","64,64,32,4","32,64,32,2","16,64,32,2","16,64,64,2"}
        :std::vector<std::string>{"default","32,64,64,4","64,64,32,4","128,64,64,4"};
    if(argc>4){tile_names={"default"};std::stringstream ss(argv[4]);std::string t;while(std::getline(ss,t,';'))if(!t.empty())tile_names.push_back(t);}
    g::Stream s;ck(g::stream_create(&s));g::metal::set_optimize(true);
    struct Shape{const char* name;int type,ni,no,n,used;};
    std::vector<Shape> shapes=qwen?std::vector<Shape>{Shape{"experts gate|up IQ2_XS 2048->1024",17,2048,1024,256,8},
                                                     Shape{"experts down IQ3_XXS 512->2048",18,512,2048,256,8}}
                             :inkling?std::vector<Shape>{Shape{"dense Q5_K 2304->3072",13,2304,3072,1,1},
                                                         Shape{"dense Q5_K 3072->2304",13,3072,2304,1,1},
                                                         Shape{"experts gate|up IQ2_S 2304->2304",22,2304,2304,128,8},
                                                         Shape{"experts down Q2_0 1152->2304",42,1152,2304,128,8},
                                                         Shape{"experts gate|up NVFP4 2304->2304",40,2304,2304,128,8},
                                                         Shape{"experts down IQ4_NL 1152->2304",20,1152,2304,128,8}}
                                     :std::vector<Shape>{Shape{"dense Q3_K 2048->6144",11,2048,6144,1,1},
                                                         Shape{"experts gate|up IQ3_XXS 2048->3072",18,2048,3072,64,4},
                                                         Shape{"experts down IQ4_XS 1536->2048",23,1536,2048,64,4}};
    for(const Shape& sh:shapes){
        const int rows=tokens*sh.used;
        // the rows of each expert, from random routing, sorted by expert as the engine sorts them
        std::vector<int32_t> bounds(sh.n+1,0);
        if(sh.n>1){std::mt19937 rng(5);std::vector<int> cnt(sh.n,0);for(int i=0;i<rows;++i)cnt[rng()%sh.n]++;for(int e=0;e<sh.n;++e)bounds[e+1]=bounds[e]+cnt[e];}
        const int most=sh.n>1?[&]{int m=0;for(int e=0;e<sh.n;++e)m=std::max(m,bounds[e+1]-bounds[e]);return m;}():rows;
        const size_t per=k::native_mmvq_weight_bytes(sh.type,sh.ni,sh.no);
        std::vector<unsigned char> one(per);
        if(sh.type==40){
            std::mt19937 wrng(1);
            for(size_t i=0;i<per;++i)one[i]=uint8_t(i%36<4?0x30+wrng()%8:wrng());
        } else {
            auto t=ggml_type(sh.type);ggml_quantize_init(t);
            std::vector<float> w(size_t(sh.no)*sh.ni);for(size_t i=0;i<w.size();++i)w[i]=std::sin(i*.37f);
            std::vector<float> imp(sh.ni,1);ggml_quantize_chunk(t,w.data(),one.data(),0,sh.no,sh.ni,imp.data());
        }
        Buffer dw(per*sh.n);for(int e=0;e<sh.n;++e)ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
        std::vector<float> xs(size_t(rows)*sh.ni);for(size_t i=0;i<xs.size();++i)xs[i]=std::cos(i*.11f);
        Buffer dx(values(size_t(rows)*sh.ni)),q(p::Mmq::q8_bytes(rows,sh.ni)),y(size_t(rows)*sh.no*4),db(bounds.size()*4);
        dx.put(xs.data(),xs.size()*4);
        db.put(bounds.data(),bounds.size()*4);
        const double flop=2.0*rows*sh.ni*sh.no;
        // the variants in turn, five rounds, each variant's best round: the Mac may be shared.  Each tile's output is
        // held against the default tile's (the largest difference relative to the largest value).
        std::vector<double> best(tile_names.size()+1,1e30),diff(tile_names.size(),0);
        std::vector<float> ref(size_t(rows)*sh.no),got(ref.size());
        for(int round=0;round<5;++round) for(size_t v=0;v<=tile_names.size();++v) {
            const bool units=v<tile_names.size();
            p::metal_detail::allow_mm_rows(units);
            p::metal_detail::set_mm_tile(units && v>0?tile_names[v].c_str():nullptr);
            p::Mmq mmq;p::Mmq::quantize(dx.as(),nullptr,q.ptr,sh.type,sh.ni,sh.ni,rows,s);
            auto run=[&]{mmq.mul(dw.ptr,sh.type,sh.no,sh.ni,per,sh.n,q.ptr,sh.n>1?db.as<int32_t>():nullptr,nullptr,rows,most,y.as(),sh.no,s);};
            if(round==0 && units) ck(g::memset_async(y.ptr,0,ref.size()*4,s));
            run();ck(g::stream_synchronize(s));
            if(round==0 && units){
                ck(g::memcpy_sync(v==0?ref.data():got.data(),y.ptr,ref.size()*4,g::kDeviceToHost));
                if(v>0){float top=0,d=0;for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));d=std::max(d,std::fabs(ref[i]-got[i]));}diff[v]=top>0?d/top:d;}
            }
            const auto t0=std::chrono::steady_clock::now();
            for(int r=0;r<reps;++r)run();
            ck(g::stream_synchronize(s));
            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps);
        }
        for(size_t v=0;v<=tile_names.size();++v)
            std::printf("%-40s %-14s %9.1f us  %6.2f TFLOP/s  diff %-8.2g  most %d\n",sh.name,v==tile_names.size()?"poly_mul":tile_names[v].c_str(),
                        best[v],flop/best[v]*1e-6,v<tile_names.size()?diff[v]:0.0,most);
    }
    p::metal_detail::allow_mm_rows(true);p::metal_detail::set_mm_tile(nullptr);
    ck(g::stream_destroy(s));ggml_quantize_free();return 0;
}
