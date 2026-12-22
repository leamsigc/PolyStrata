// One token's quantized products (poly_mul, every type) on the shapes of a decode step, against double sums of the
// CPU's weights (ggml's decoders; NVFP4's random blocks through src/quant's) and the rows as the kernels read them:
// a dense matrix, expert ids and slots, and a batch's launches, with output counts that leave a tile part empty.
#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "mmq.hpp"
#include "draft_head_q4.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
namespace k=strata::kernels;
namespace p=strata::poly;
int main(int argc,char** argv){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    std::vector<int> types={2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,40,42};
    if(argc>1)types={std::atoi(argv[1])};
    struct Shape{int ni,no;};
    for(int type:types)for(Shape sh:{Shape{2304,37},Shape{1152,21},Shape{512,70},Shape{4096,9}}){
        const int ni=sh.ni,no=sh.no,rows=4,matrices=2;
        if(ni%int(ggml_blck_size(ggml_type(type))))continue;
        const size_t size=k::native_mmvq_weight_bytes(type,ni,no);
        std::vector<unsigned char> w(size*matrices);std::vector<float> wf(size_t(matrices)*no*ni);
        if(type==40){
            std::mt19937 rng(40);for(size_t i=0;i<w.size();++i)w[i]=uint8_t(i%36<4?0x20+rng()%32:rng());
            for(int r=0;r<matrices*no;++r)strata::quant::dequant_row(strata::quant::Type::NVFP4,w.data()+r*(ni/64)*36,wf.data()+size_t(r)*ni,ni);
        }else{
            auto t=ggml_type(type);ggml_quantize_init(t);auto src=values(wf.size(),.5f);std::vector<float> imp(ni,1);
            ggml_quantize_chunk(t,src.data(),w.data(),0,matrices*no,ni,imp.data());ggml_get_type_traits(t)->to_float(w.data(),wf.data(),wf.size());
        }
        auto x=values(rows*ni,.8f);Buffer dw(w.size()),dx(x),qx(p::Mmq::q8_bytes(rows,ni)),y(rows*no*4);dw.put(w.data(),w.size());
        auto q8_rows=[&]{   // the rows in q8_1 as the kernels read them
            std::vector<float> v(size_t(rows)*ni);auto b=qx.read<unsigned char>(k::native_q8_1_bytes(ni,rows));
            for(size_t i=0;i<v.size();++i){_Float16 d;std::memcpy(&d,b.data()+(i/32)*36,2);v[i]=float(d)*reinterpret_cast<int8_t*>(b.data())[(i/32)*36+4+i%32];}
            return v;
        };
        auto product=[&](const std::vector<float>& in,const std::vector<int>& experts,const std::vector<int>& outputs){
            std::vector<float> ref(rows*no);
            for(int r=0;r<rows;++r)for(int o=0;o<no;++o){double s=0;for(int i=0;i<ni;++i)s+=double(wf[size_t(experts[r]*no+o)*ni+i])*in[r*ni+i];ref[outputs[r]*no+o]=float(s);}
            return ref;
        };
        char label[96];const char* name=ggml_type_name(ggml_type(type));
        p::metal_detail::allow_mm_rows(false);
        for(bool optimized:{false,true}){
            g::metal::set_optimize(optimized);const char* how=optimized?"optimized":"plain";
            k::native_quantize_q8_1(dx.as(),qx.ptr,ni,rows,stream);ck(g::stream_synchronize(stream));auto xq=q8_rows();
            k::native_mmvq(type,dw.ptr,qx.ptr,y.as(),ni,no,rows,stream);ck(g::stream_synchronize(stream));
            std::snprintf(label,sizeof label,"%s %d x %d, %s: one matrix",name,ni,no,how);bad+=compare(y.read(rows*no),product(xq,{0,0,0,0},{0,1,2,3}),label,1e-4f);
            std::vector<const void*> table={dw.ptr,static_cast<unsigned char*>(dw.ptr)+size};std::vector<int32_t> ids={1,0,1,0};
            Buffer tab(table.size()*sizeof(void*)),di(16);tab.put(table.data(),table.size()*sizeof(void*));di.put(ids.data(),16);
            k::MmvqIds selected{tab.as<const void*>(),di.as<int32_t>(),0,qx.ptr,k::native_q8_1_bytes(ni),1,y.as(),size_t(no)};
            k::native_mmvq_ids(type,selected,rows,ni,no,stream);ck(g::stream_synchronize(stream));
            std::snprintf(label,sizeof label,"%s %d x %d, %s: expert ids",name,ni,no,how);bad+=compare(y.read(rows*no),product(xq,{1,0,1,0},{0,1,2,3}),label,1e-4f);
            k::MmvqSlots slots{};
            for(int r=0;r<rows;++r){slots.w[r]=table[ids[r]];slots.x[r]=static_cast<unsigned char*>(qx.ptr)+r*k::native_q8_1_bytes(ni);slots.y[r]=y.as()+r*no;}
            k::native_mmvq_slots(type,slots,rows,ni,no,stream);ck(g::stream_synchronize(stream));
            std::snprintf(label,sizeof label,"%s %d x %d, %s: expert slots",name,ni,no,how);bad+=compare(y.read(rows*no),product(xq,{1,0,1,0},{0,1,2,3}),label,1e-4f);
            for(auto bounds:{std::vector<int32_t>{0,1,4},std::vector<int32_t>{0,2,4}}){   // the compact launch and the one by matrix
                std::vector<int32_t> gather={2,0,3,1},scatter={1,3,0,2};
                Buffer dg(16),db(12),ds(16);dg.put(gather.data(),16);db.put(bounds.data(),12);ds.put(scatter.data(),16);
                p::Mmq::quantize(dx.as(),dg.as<int32_t>(),qx.ptr,type,ni,ni,rows,stream);
                p::Mmq mmq;mmq.mul(dw.ptr,type,no,ni,size,matrices,qx.ptr,db.as<int32_t>(),ds.as<int32_t>(),rows,std::max(bounds[1]-bounds[0],bounds[2]-bounds[1]),y.as(),no,stream);
                ck(g::stream_synchronize(stream));
                std::vector<int> experts(rows);for(int r=0;r<rows;++r)experts[r]=r<bounds[1]?0:1;
                std::snprintf(label,sizeof label,"%s %d x %d, %s: batch, bounds %d,%d,%d",name,ni,no,how,bounds[0],bounds[1],bounds[2]);
                bad+=compare(y.read(rows*no),product(q8_rows(),experts,{1,3,0,2}),label,1e-4f);
            }
        }
    }
    // native_mmvq_many: five matrices of a type (Inkling 2's q, k, v, relative positions' and gate's outputs, a launch
    // of fewer outputs, and an unaligned-tail launch crossing NR=2/NR=4 thresholds), three inputs among them, in one
    // launch, against the five native_mmvq() calls: the same bits on plain poly_mul, and exact parity on optimized
    // fast/k9 kernels.  Q8_0 also at Inkling 2's width.
    for(int type:types)for(int ni:{256,2304})for(int mode:{0,1,2}){
        if(ni%int(ggml_blck_size(ggml_type(type))) || (ni==2304 && type!=8))continue;
        if(mode==2 && ni==2304)continue;
        const int outs[5]={mode==0?3072:(mode==1?96:2052), mode==0?1024:(mode==1?32:516),
                           mode==0?1024:(mode==1?32:13),   mode==0?384:(mode==1?12:7),
                           mode==0?3072:(mode==1?96:1)};
        const int from[5]={0,1,2,0,0};
        const int total_out=outs[0]+outs[1]+outs[2]+outs[3]+outs[4];
        k::NativeMmvqMany m{};std::vector<std::unique_ptr<Buffer>> keep;
        auto xs=values(3*ni,.8f);Buffer dx(xs),qx(3*k::native_q8_1_bytes(ni));
        k::native_quantize_q8_1(dx.as(),qx.ptr,ni,3,stream);
        std::vector<std::unique_ptr<Buffer>> ys,refs;
        g::metal::set_optimize(false);
        for(int j=0;j<5;++j){
            const size_t size=k::native_mmvq_weight_bytes(type,ni,outs[j]);std::vector<unsigned char> w(size);
            if(type==40){std::mt19937 rng(j);for(size_t i=0;i<size;++i)w[i]=uint8_t(i%36<4?0x20+rng()%32:rng());}
            else{auto t=ggml_type(type);ggml_quantize_init(t);auto src=values(size_t(outs[j])*ni,.5f+.1f*j);std::vector<float> imp(ni,1);
                 ggml_quantize_chunk(t,src.data(),w.data(),0,outs[j],ni,imp.data());}
            keep.push_back(std::make_unique<Buffer>(size));keep.back()->put(w.data(),size);
            ys.push_back(std::make_unique<Buffer>(outs[j]*4));refs.push_back(std::make_unique<Buffer>(outs[j]*4));
            m.w[j]=keep.back()->ptr;m.x_q8_1[j]=static_cast<unsigned char*>(qx.ptr)+from[j]*k::native_q8_1_bytes(ni);m.y[j]=ys.back()->as();m.n_out[j]=outs[j];
            k::native_mmvq(type,m.w[j],m.x_q8_1[j],refs.back()->as(),ni,outs[j],1,stream);
        }
        m.count=5;
        if(!k::native_mmvq_many_fits(type,m,ni)){std::printf("%s: native_mmvq_many_fits false\n",ggml_type_name(ggml_type(type)));++bad;continue;}
        k::native_mmvq_many(type,m,ni,stream);ck(g::stream_synchronize(stream));
        int differ=0;size_t n=0;
        for(int j=0;j<5;++j){auto got=ys[j]->read(outs[j]),want=refs[j]->read(outs[j]);n+=got.size();
                             for(int i=0;i<outs[j];++i)differ+=std::memcmp(&got[i],&want[i],4)!=0;}
        std::printf("%s many (plain), %d wide, %d outputs: %d of %zu outputs differ in their bits from native_mmvq's\n",
                    ggml_type_name(ggml_type(type)),ni,total_out,differ,n);
        bad+=differ;
        g::metal::set_optimize(true);
        k::native_mmvq_many(type,m,ni,stream);ck(g::stream_synchronize(stream));
        for(int j=0;j<5;++j){
            char label[96];std::snprintf(label,sizeof label,"%s many (opt) ni=%d j=%d no=%d",ggml_type_name(ggml_type(type)),ni,j,outs[j]);
            bad+=compare(ys[j]->read(outs[j]),refs[j]->read(outs[j]),label,1e-5f);
        }
    }
    // Dedicated poly_mul_k0 & poly_mul_k9 parity across ni = 2304, 4096, 1152 and odd/aligned output counts vs reference poly_mul.
    {
        auto make_weights=[](int type,int ni,int no,uint32_t seed){
            const size_t row_b=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,64);
            std::vector<unsigned char> pat(size_t(sample)*row_b);
            if(type==40){
                std::mt19937 rng(seed);
                for(size_t i=0;i<pat.size();++i) pat[i]=uint8_t(i%36<4?0x20+rng()%32:rng());
            } else {
                auto t=ggml_type(type);ggml_quantize_init(t);
                auto src=values(size_t(sample)*ni,.45f+.03f*float(seed%7));
                std::vector<float> imp(ni,1.f);
                ggml_quantize_chunk(t,src.data(),pat.data(),0,sample,ni,imp.data());
            }
            std::vector<unsigned char> full(size_t(no)*row_b);
            for(int r=0;r<no;++r) std::memcpy(full.data()+size_t(r)*row_b,pat.data()+size_t(r%sample)*row_b,row_b);
            return full;
        };
        const std::vector<int> k09_types=(argc>1)?types:std::vector<int>{8,12,13,14,20,21,22,23,40,42};
        for(int type:k09_types){
            const int blck=int(ggml_blck_size(ggml_type(type)));
            for(int ni:{2304,4096,1152}){
                if(ni%blck) continue;
                auto x=values(ni,.75f);
                Buffer dx(x),qx(k::native_q8_1_bytes(ni,1));
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,1,stream);
                for(int no:{1024,2304,3072,2051}){
                    auto w=make_weights(type,ni,no,uint32_t(type*31+ni+no));
                    Buffer dw(w.size()),y_ref(size_t(no)*4),y_opt(size_t(no)*4);
                    dw.put(w.data(),w.size());
                    g::metal::set_optimize(false);
                    k::native_mmvq(type,dw.ptr,qx.ptr,y_ref.as(),ni,no,1,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq(type,dw.ptr,qx.ptr,y_opt.as(),ni,no,1,stream);
                    ck(g::stream_synchronize(stream));
                    auto got=y_opt.read(no),ref=y_ref.read(no);
                    char label[96];std::snprintf(label,sizeof label,"k0 %s ni=%d no=%d",ggml_type_name(ggml_type(type)),ni,no);
                    bad+=compare(got,ref,label,1e-5f);
                    const bool used_fast=(type==8 || type==12 || type==13 || type==14);
                    const bool used_k4=(type==8 && ni>=2048 && (ni%2048)==0 && no<=1024);
                    if(ni%512==0 && !used_k4 && !used_fast){
                        int bdiff=0;for(int i=0;i<no;++i) bdiff+=std::memcmp(&got[i],&ref[i],4)!=0;
                        if(bdiff){std::printf("%s: expected 0 bit diffs at ni%%512==0, got %d\n",label,bdiff);bad+=bdiff;}
                    }
                }
            }
        }
        // Large odd lm_head shape: ni=2304, no=200058 (tests partial tail sub-groups in poly_mul_k0_*_4_l8)
        for(int type:{12,13}){
            if(argc>1 && std::find(types.begin(),types.end(),type)==types.end()) continue;
            const int ni=2304,no=200058;
            auto x=values(ni,.7f);
            Buffer dx(x),qx(k::native_q8_1_bytes(ni,1));
            k::native_quantize_q8_1(dx.as(),qx.ptr,ni,1,stream);
            auto w=make_weights(type,ni,no,uint32_t(type*97+13));
            Buffer dw(w.size()),y_ref(size_t(no)*4),y_opt(size_t(no)*4);
            dw.put(w.data(),w.size());
            g::metal::set_optimize(false);
            k::native_mmvq(type,dw.ptr,qx.ptr,y_ref.as(),ni,no,1,stream);
            g::metal::set_optimize(true);
            k::native_mmvq(type,dw.ptr,qx.ptr,y_opt.as(),ni,no,1,stream);
            ck(g::stream_synchronize(stream));
            char label[96];std::snprintf(label,sizeof label,"k0 lm_head %s ni=%d no=%d",ggml_type_name(ggml_type(type)),ni,no);
            bad+=compare(y_opt.read(no),y_ref.read(no),label,1e-5f);
        }
        // Multi-matrix poly_mul_k9 with aligned and odd output counts across ni = 2304, 4096, 1152
        for(int type:k09_types){
            const int blck=int(ggml_blck_size(ggml_type(type)));
            for(int ni:{2304,4096,1152}){
                if(ni%blck) continue;
                auto xs=values(3*ni,.8f);
                Buffer dx(xs),qx(3*k::native_q8_1_bytes(ni));
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,3,stream);
                const int cases[2][5]={{3072,1024,1024,384,3072},{2051,1023,387,17,3077}};
                const int from[5]={0,1,2,0,0};
                for(int ci=0;ci<2;++ci){
                    k::NativeMmvqMany m{};m.count=5;
                    std::vector<std::unique_ptr<Buffer>> keep,y_ref,y_opt;
                    for(int j=0;j<5;++j){
                        const int noj=cases[ci][j];
                        auto w=make_weights(type,ni,noj,uint32_t(type*17+ci*7+j));
                        keep.push_back(std::make_unique<Buffer>(w.size()));keep.back()->put(w.data(),w.size());
                        y_ref.push_back(std::make_unique<Buffer>(size_t(noj)*4));
                        y_opt.push_back(std::make_unique<Buffer>(size_t(noj)*4));
                        m.w[j]=keep.back()->ptr;
                        m.x_q8_1[j]=static_cast<unsigned char*>(qx.ptr)+from[j]*k::native_q8_1_bytes(ni);
                        m.n_out[j]=noj;
                    }
                    g::metal::set_optimize(false);
                    for(int j=0;j<5;++j) m.y[j]=y_ref[j]->as();
                    k::native_mmvq_many(type,m,ni,stream);
                    g::metal::set_optimize(true);
                    for(int j=0;j<5;++j) m.y[j]=y_opt[j]->as();
                    k::native_mmvq_many(type,m,ni,stream);
                    ck(g::stream_synchronize(stream));
                    for(int j=0;j<5;++j){
                        const int noj=cases[ci][j];
                        auto got=y_opt[j]->read(noj),ref=y_ref[j]->read(noj);
                        char label[96];std::snprintf(label,sizeof label,"k9 %s ni=%d c%d j=%d no=%d",ggml_type_name(ggml_type(type)),ni,ci,j,noj);
                        bad+=compare(got,ref,label,1e-5f);
                        const bool used_fast=(type==8 || type==12 || type==13 || type==14);
                        if(ni%512==0 && !used_fast){
                            int bdiff=0;for(int i=0;i<noj;++i) bdiff+=std::memcmp(&got[i],&ref[i],4)!=0;
                            if(bdiff){std::printf("%s: expected 0 bit diffs at ni%%512==0, got %d\n",label,bdiff);bad+=bdiff;}
                        }
                    }
                }
            }
        }
    }
    // 9 to 16 rows in one native_mmvq() call (Apple10's mulr16 kernels where native_mmvq_max_rows() says 16; else one
    // launch a row) against lin_raw's old chunks of 8: the same sums to float rounding, and where the r16 kernel and
    // both 8-row chunks take the same kernel family (mma256 / k4), the same bits.  The rows-9 remainder (1 row) takes
    // the one-row kernels, so it is compared to rounding only.  mulr16 disabled: max 8 everywhere (the
    // default path as before).  STRATA_METAL_MULR16=1 (poly_mv_parity_mulr16_on) takes only the large Q8_0 / Q6_K
    // matrices, none of these shapes (max 8) but the LM-head size asked below; =all (poly_mv_parity_mulr16_all) runs
    // the kernels on these shapes, and its Apple10 run must find max 16 on every one but the K-quants' 2048 x 512.
    {
        g::metal::set_optimize(true);
        g::DeviceProp prop{};const bool a10=g::get_device_properties(&prop,0)==g::kSuccess && std::string(prop.gcnArchName)=="apple10";
        const char* env=std::getenv("STRATA_METAL_MULR16");
        const char* m5_env=std::getenv("STRATA_METAL_M5_DECODE");
        const bool auto_on=p::metal_detail::metal_autotune_enabled();
        const bool on=(env && *env)?(std::string(env)=="1"):auto_on;
        const bool all=env && (std::string(env)=="all" || std::string(env)=="2");
        const bool m5_on=(m5_env && *m5_env)?(std::string(m5_env)=="1"):a10;
        for(int type:{8,14}){   // the shape gate alone (no launch): a 2048 x 248320 LM head
            const int got=k::native_mmvq_max_rows(type,2048,248320),expect=((on || all) && a10)?16:8;
            if(got!=expect){std::printf("%s 2048 x 248320: native_mmvq_max_rows %d, expected %d\n",ggml_type_name(ggml_type(type)),got,expect);++bad;}
        }
        struct Shape{int ni,no;};
        for(int type:{8,12,13,14}){
            if(argc>1 && type!=std::atoi(argv[1]))continue;
            const char* name=ggml_type_name(ggml_type(type));
            for(Shape sh:{Shape{2048,12288},Shape{2048,8192},Shape{4096,2048},Shape{2048,2048},Shape{256,8192},Shape{2048,512}}){
                const int ni=sh.ni,no=sh.no,maxr=16;
                const int max_rows=k::native_mmvq_max_rows(type,ni,no);
                const int expect=(all && a10 && !(type!=8 && no<2048))?16:8;
                if(max_rows!=expect){std::printf("%s %d x %d: native_mmvq_max_rows %d, expected %d\n",name,ni,no,max_rows,expect);++bad;}
                const size_t size=k::native_mmvq_weight_bytes(type,ni,no);std::vector<unsigned char> w(size);
                {auto t=ggml_type(type);ggml_quantize_init(t);auto src=values(size_t(no)*ni,.5f);std::vector<float> imp(ni,1);
                 ggml_quantize_chunk(t,src.data(),w.data(),0,no,ni,imp.data());}
                Buffer dw(size);dw.put(w.data(),size);
                auto x=values(size_t(maxr)*ni,.8f);Buffer dx(x),qx(k::native_q8_1_bytes(ni,maxr)),y(size_t(maxr)*no*4),ref(size_t(maxr)*no*4);
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                const size_t token=k::native_q8_1_bytes(ni);
                for(int rows:{9,12,15,16}){
                    k::native_mmvq(type,dw.ptr,qx.ptr,y.as(),ni,no,rows,stream);
                    k::native_mmvq(type,dw.ptr,qx.ptr,ref.as(),ni,no,8,stream);
                    k::native_mmvq(type,dw.ptr,static_cast<unsigned char*>(qx.ptr)+8*token,ref.as()+size_t(8)*no,ni,no,rows-8,stream);
                    ck(g::stream_synchronize(stream));
                    auto got=y.read(size_t(rows)*no),want=ref.read(size_t(rows)*no);
                    char label[128];
                    std::snprintf(label,sizeof label,"%s %d x %d, %d rows (max %d): one call vs chunks of 8",name,ni,no,rows,max_rows);
                    int b=compare(got,want,label,1e-4f);
                    // Bitwise equality only holds when both mulr16 and the 8-row/4-row chunks dispatch the same kernel family:
                    // - no >= 8192: all 4 types use _mma256 / _mma256_r16 regardless of STRATA_METAL_M5_DECODE
                    // - Q8_0 no <= 1024 && ni % 2048 == 0: k4r16 vs k4r8/k4r4
                    // - STRATA_METAL_M5_DECODE=1 && K-quants no >= 2048: _mma256_32_r16 vs _mma256_32
                    // Other shapes (e.g. K-quants no==2048 with M5_DECODE=0 -> fast_r8, or Q8_0 no==2048 -> fast_r8/mma256_16)
                    // use a different reduction order and are verified by the 1e-4f float comparison above.
                    const bool same_family=(no>=8192) || (type==8 && no<=1024 && (ni%2048)==0) ||
                                           (m5_on && type!=8 && no>=2048);
                    if(max_rows==16 && rows-8>=4 && same_family){
                        int differ=0;for(size_t i=0;i<got.size();++i)differ+=std::memcmp(&got[i],&want[i],4)!=0;
                        std::printf("%s: %d of %zu outputs differ in their bits\n",label,differ,got.size());
                        b+=differ;
                    }
                    bad+=b;
                }
            }
        }
    }
    // IQ3_XXS (18) & IQ3_S (21) Apple10 lossless MMA + constant-LUT parity:
    //   1) Dense mma256 / mma256_32 / mulr16 across rows = 2, 3, 4, 5, 8, 9, 12, 16 (including ragged no = 517)
    //   2) Grouped MoE k1g_mma (down) and k1c / k1g_gu_swiglu_q8_mma (gate+up+swiglu->q8) across m = 1,2,3,5,8,12 + eid=-1
    {
        const char* iq3_env=std::getenv("STRATA_METAL_IQ3_MMA");
        const char* r16_env=std::getenv("STRATA_METAL_MULR16");
        const bool auto_on=p::metal_detail::metal_autotune_enabled();
        const bool iq3_on=(iq3_env && *iq3_env)?(std::string(iq3_env)=="1"):auto_on;
        const bool r16_all=r16_env && (std::string(r16_env)=="all" || std::string(r16_env)=="2");
        g::DeviceProp prop{};const bool a10=g::get_device_properties(&prop,0)==g::kSuccess && std::string(prop.gcnArchName)=="apple10";
        auto make_iq3=[](int type,int ni,int no,uint32_t seed){
            const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,64);
            std::vector<unsigned char> pat(size_t(sample)*rb);
            auto t=ggml_type(type);ggml_quantize_init(t);
            auto src=values(size_t(sample)*ni,0.45f+0.04f*float(seed%7));
            for(size_t i=0;i<src.size();++i) src[i]=src[i]*std::cos(float(i+seed)*0.11f);
            std::vector<float> imp(ni,1.f);
            ggml_quantize_chunk(t,src.data(),pat.data(),0,sample,ni,imp.data());
            std::vector<unsigned char> full(size_t(no)*rb);
            for(int r=0;r<no;++r) std::memcpy(full.data()+size_t(r)*rb,pat.data()+size_t(r%sample)*rb,rb);
            return full;
        };
        struct Shape{int ni,no;};
        for(int type:{18,21}){
            if(argc>1 && type!=std::atoi(argv[1])) continue;
            const char* name=ggml_type_name(ggml_type(type));
            // 1) Dense multi-row parity
            for(Shape sh:{Shape{512,512},Shape{512,517},Shape{2048,2048},Shape{2048,4096},Shape{512,8192}}){
                const int ni=sh.ni,no=sh.no,maxr=16;
                g::metal::set_optimize(true);
                const int max_rows=k::native_mmvq_max_rows(type,ni,no);
                const int expect=(iq3_on && r16_all && a10 && no>=512)?16:8;
                if(max_rows!=expect){std::printf("iq3 %s %dx%d: max_rows=%d expected %d\n",name,ni,no,max_rows,expect);++bad;}
                auto w=make_iq3(type,ni,no,uint32_t(type*53+ni+no));
                Buffer dw(w.size());dw.put(w.data(),w.size());
                auto x=values(size_t(maxr)*ni,0.8f);
                Buffer dx(x),qx(k::native_q8_1_bytes(ni,maxr)),y_opt(size_t(maxr)*no*4),y_ref(size_t(maxr)*no*4);
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                const size_t token=k::native_q8_1_bytes(ni);
                for(int rows:{2,3,4,5,8,9,12,16}){
                    g::metal::set_optimize(false);
                    k::native_mmvq(type,dw.ptr,qx.ptr,y_ref.as(),ni,no,rows,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq(type,dw.ptr,qx.ptr,y_opt.as(),ni,no,rows,stream);
                    ck(g::stream_synchronize(stream));
                    auto got=y_opt.read(size_t(rows)*no),want=y_ref.read(size_t(rows)*no);
                    char label[128];
                    std::snprintf(label,sizeof label,"iq3_mma %s %dx%d r=%d",name,ni,no,rows);
                    bad+=compare(got,want,label,1e-4f);
                    if(max_rows==16 && rows>=12){
                        Buffer y_c8(size_t(rows)*no*4);
                        k::native_mmvq(type,dw.ptr,qx.ptr,y_c8.as(),ni,no,8,stream);
                        k::native_mmvq(type,dw.ptr,static_cast<unsigned char*>(qx.ptr)+8*token,y_c8.as()+size_t(8)*no,ni,no,rows-8,stream);
                        ck(g::stream_synchronize(stream));
                        auto c8=y_c8.read(size_t(rows)*no);
                        int differ=0;for(size_t i=0;i<got.size();++i)differ+=std::memcmp(&got[i],&c8[i],4)!=0;
                        std::printf("%s (r16 vs chunk8): %d of %zu bit diffs\n",label,differ,got.size());
                        bad+=differ;
                    }
                }
            }
            // 2) Grouped MoE k1g_mma (down) and k1c / k1g_gu_swiglu_q8_mma across m = {1, 2, 3, 5, 8, 12} + eid = -1
            // Interleaved 32-slot routing: e0 x1, e1 x2, e2 x3, e3 x5, e4 x8, e5 x12, masked(-1) x1
            const std::vector<int32_t> ids_all={
                5,4,3,5,2,5,4,1,
                5,3,4,5,2,5,4,0,
                5,3,4,5,1,5,4,3,
                5,4,2,5,3,4,5,-1
            };
            const int count_dn=31; // valid experts only for native_mmvq_ids down
            const int count_gu=32; // includes -1 masked slot for gu_swiglu_q8
            constexpr int n_exp=6;
            Buffer dgrp(k::kMmvqIdsGroupBytes);
            for(int ni:{512,2048}){
                // 2a) native_mmvq_ids grouped down (no = 512, 517 ragged, 2048)
                for(int no:{512,517,2048}){
                    const size_t per=k::native_mmvq_weight_bytes(type,ni,no);
                    Buffer dw(per*n_exp);
                    std::vector<const void*> tab_h(n_exp);
                    for(int e=0;e<n_exp;++e){
                        auto we=make_iq3(type,ni,no,uint32_t(type*71+ni+no+e*13));
                        ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+size_t(e)*per,we.data(),per,g::kHostToDevice));
                        tab_h[e]=static_cast<unsigned char*>(dw.ptr)+size_t(e)*per;
                    }
                    Buffer tab(n_exp*sizeof(void*)),di(size_t(count_dn)*4);
                    tab.put(tab_h.data(),n_exp*sizeof(void*));
                    di.put(ids_all.data(),size_t(count_dn)*4);
                    Buffer dx(values(size_t(count_dn)*ni,0.75f)),qx(k::native_q8_1_bytes(ni,count_dn)),
                           y_ref(size_t(count_dn)*no*4),y_grp(size_t(count_dn)*no*4);
                    k::native_quantize_q8_1(dx.as(),qx.ptr,ni,count_dn,stream);
                    g::metal::set_optimize(false);
                    k::MmvqIds a_ref{tab.as<const void*>(),di.as<int32_t>(),0,qx.ptr,k::native_q8_1_bytes(ni),1,y_ref.as(),size_t(no)};
                    k::native_mmvq_ids(type,a_ref,count_dn,ni,no,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq_ids_group(di.as<int32_t>(),count_dn,dgrp.ptr,stream);
                    k::MmvqIds a_grp{tab.as<const void*>(),di.as<int32_t>(),0,qx.ptr,k::native_q8_1_bytes(ni),1,y_grp.as(),size_t(no),false,dgrp.ptr,true};
                    k::native_mmvq_ids(type,a_grp,count_dn,ni,no,stream);
                    ck(g::stream_synchronize(stream));
                    char label[128];
                    std::snprintf(label,sizeof label,"iq3_k1g_mma %s ni=%d no=%d",name,ni,no);
                    bad+=compare(y_grp.read(size_t(count_dn)*no),y_ref.read(size_t(count_dn)*no),label,1e-4f);
                }
                // 2b) native_mmvq_ids_gu_swiglu_q8 (ungrouped k1c & grouped k1g_gu_swiglu_q8_mma)
                if(p::native_mmvq_ids_gu_swiglu_q8_supported(type)){
                    const int n_ff=512, x_every=4, n_tok=count_gu/x_every;
                    const size_t half_b=k::native_mmvq_weight_bytes(type,ni,n_ff);
                    const size_t per=2*half_b;
                    Buffer dw(per*n_exp);
                    std::vector<const void*> tab_h(n_exp);
                    for(int e=0;e<n_exp;++e){
                        auto wg=make_iq3(type,ni,n_ff,uint32_t(type*97+ni+e*19));
                        auto wu=make_iq3(type,ni,n_ff,uint32_t(type*101+ni+e*23+7));
                        unsigned char* dst=static_cast<unsigned char*>(dw.ptr)+size_t(e)*per;
                        ck(g::memcpy_sync(dst,wg.data(),half_b,g::kHostToDevice));
                        ck(g::memcpy_sync(dst+half_b,wu.data(),half_b,g::kHostToDevice));
                        tab_h[e]=dst;
                    }
                    Buffer tab(n_exp*sizeof(void*)),di(size_t(count_gu)*4);
                    tab.put(tab_h.data(),n_exp*sizeof(void*));
                    di.put(ids_all.data(),size_t(count_gu)*4);
                    Buffer dx(values(size_t(n_tok)*ni,0.65f)),qx(k::native_q8_1_bytes(ni,n_tok));
                    k::native_quantize_q8_1(dx.as(),qx.ptr,ni,n_tok,stream);
                    // Reference: unfused opt=0 Gate & Up -> SwiGLU -> Q8_1
                    Buffer yg(size_t(count_gu)*n_ff*4),yu(size_t(count_gu)*n_ff*4);
                    ck(g::memset_async(yg.ptr,0,size_t(count_gu)*n_ff*4,stream));
                    ck(g::memset_async(yu.ptr,0,size_t(count_gu)*n_ff*4,stream));
                    g::metal::set_optimize(false);
                    k::MmvqIds ag{tab.as<const void*>(),di.as<int32_t>(),0,qx.ptr,k::native_q8_1_bytes(ni),x_every,yg.as(),size_t(n_ff)};
                    k::MmvqIds au{tab.as<const void*>(),di.as<int32_t>(),half_b,qx.ptr,k::native_q8_1_bytes(ni),x_every,yu.as(),size_t(n_ff)};
                    k::native_mmvq_ids(type,ag,count_gu,ni,n_ff,stream);
                    k::native_mmvq_ids(type,au,count_gu,ni,n_ff,stream);
                    const size_t qb=k::native_q8_1_bytes(n_ff,count_gu);
                    const size_t qrow_b=k::native_q8_1_bytes(n_ff,1);
                    Buffer q_ref(qb),q_k1c(qb),q_mma(qb);
                    ck(g::memset_async(q_k1c.ptr,0x5A,qb,stream));
                    ck(g::memset_async(q_mma.ptr,0x5A,qb,stream));
                    k::native_swiglu_quantize_q8_1(yg.as(),yu.as(),q_ref.ptr,n_ff,count_gu,stream);
                    // Ungrouped k1c_gu_swiglu_q8 + Grouped k1g_gu_swiglu_q8_mma
                    g::metal::set_optimize(true);
                    p::MmvqIdsGuSwiglu gu0{tab.as<const void*>(),di.as<int32_t>(),0,half_b,qx.ptr,
                                           k::native_q8_1_bytes(ni),x_every,q_k1c.ptr,nullptr,false};
                    if(!p::native_mmvq_ids_gu_swiglu_q8(type,gu0,count_gu,ni,n_ff,stream)){
                        std::printf("iq3 gu_swiglu %s ni=%d ungrouped returned false\n",name,ni);++bad;
                    }
                    k::native_mmvq_ids_group(di.as<int32_t>(),count_gu,dgrp.ptr,stream);
                    p::MmvqIdsGuSwiglu gu1{tab.as<const void*>(),di.as<int32_t>(),0,half_b,qx.ptr,
                                           k::native_q8_1_bytes(ni),x_every,q_mma.ptr,dgrp.ptr,true};
                    if(!p::native_mmvq_ids_gu_swiglu_q8(type,gu1,count_gu,ni,n_ff,stream)){
                        std::printf("iq3 gu_swiglu %s ni=%d grouped returned false\n",name,ni);++bad;
                    }
                    ck(g::stream_synchronize(stream));
                    // Ungrouped zeroes id < 0 rows (0x00); grouped skips id < 0 rows (leaves 0x5A sentinel untouched).
                    auto cmp_q8=[&](const Buffer& gb_buf,uint8_t expect_skip,const char* lbl){
                        auto gv=gb_buf.read<uint8_t>(qb);
                        auto rv=q_ref.read<uint8_t>(qb);
                        int mism=0;
                        const size_t nblk=size_t(n_ff/32);
                        for(int r=0;r<count_gu;++r){
                            const size_t base=size_t(r)*qrow_b;
                            if(ids_all[size_t(r)]<0){
                                for(size_t i=0;i<qrow_b;++i) if(gv[base+i]!=expect_skip) ++mism;
                            }else{
                                for(size_t b=0;b<nblk;++b){
                                    const uint8_t* gb=gv.data()+base+b*36;
                                    const uint8_t* rb=rv.data()+base+b*36;
                                    _Float16 gd,gs,rd,rs;
                                    std::memcpy(&gd,gb,2);std::memcpy(&gs,gb+2,2);
                                    std::memcpy(&rd,rb,2);std::memcpy(&rs,rb+2,2);
                                    if(std::abs(float(gd)-float(rd))>1e-4f+2e-3f*std::abs(float(rd))) ++mism;
                                    if(std::abs(float(gs)-float(rs))>1e-3f+2e-3f*std::abs(float(rs))) ++mism;
                                    for(int j=0;j<32;++j){
                                        const float vg=float(gd)*float(int8_t(gb[4+j]));
                                        const float vr=float(rd)*float(int8_t(rb[4+j]));
                                        if(std::abs(vg-vr)>std::max(2e-3f,2.0f*std::abs(float(rd)))) ++mism;
                                    }
                                }
                            }
                        }
                        std::printf("%s: %d mismatches\n",lbl,mism);
                        return mism;
                    };
                    char label[128];
                    std::snprintf(label,sizeof label,"iq3_k1c_gu_q8 %s ni=%d",name,ni);
                    bad+=cmp_q8(q_k1c,0x00,label);
                    std::snprintf(label,sizeof label,"iq3_k1g_gu_q8_mma %s ni=%d",name,ni);
                    bad+=cmp_q8(q_mma,0x5A,label);
                }
            }
            // 3) Indexed-row parity (mmvq_rows_indexed with non-contiguous row_ids) for rows = 1, 2, 4, 8
            if(iq3_on){
                struct IdxCase{int n_full,no;};
                const int ni=512, maxr=8;
                auto x=values(size_t(maxr)*ni,0.8f);
                Buffer dx(x),qx(k::native_q8_1_bytes(ni,maxr));
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                for(IdxCase ic:{IdxCase{1009,517},IdxCase{8501,8197}}){
                    auto w=make_iq3(type,ni,ic.n_full,uint32_t(type*131+ic.n_full+ic.no));
                    Buffer dw(w.size());dw.put(w.data(),w.size());
                    std::vector<int32_t> row_ids(size_t(ic.no));
                    for(int o=0;o<ic.no;++o) row_ids[size_t(o)]=(o*13+7)%ic.n_full;
                    Buffer dids(size_t(ic.no)*4);dids.put(row_ids.data(),size_t(ic.no)*4);
                    Buffer y_full(size_t(maxr)*size_t(ic.n_full)*4),y_idx(size_t(maxr)*size_t(ic.no)*4);
                    for(int rows:{1,2,4,8}){
                        g::metal::set_optimize(false);
                        k::native_mmvq(type,dw.ptr,qx.ptr,y_full.as(),ni,ic.n_full,rows,stream);
                        g::metal::set_optimize(true);
                        p::mmvq_rows_indexed(type,dw.ptr,dids.as<int32_t>(),qx.ptr,y_idx.as(),ni,ic.no,rows,stream);
                        ck(g::stream_synchronize(stream));
                        auto full=y_full.read(size_t(rows)*size_t(ic.n_full));
                        std::vector<float> want(size_t(rows)*size_t(ic.no));
                        for(int r=0;r<rows;++r)
                            for(int o=0;o<ic.no;++o)
                                want[size_t(r)*size_t(ic.no)+size_t(o)]=full[size_t(r)*size_t(ic.n_full)+size_t(row_ids[size_t(o)])];
                        char label[128];
                        std::snprintf(label,sizeof label,"iq3_idx %s %dx%d(full=%d) r=%d",name,ni,ic.no,ic.n_full,rows);
                        bad+=compare(y_idx.read(size_t(rows)*size_t(ic.no)),want,label,1e-4f);
                    }
                }
            }
        }
    }
    // Stage C1/C3/C4 parity: Q8_0 ks4 & ks4_r16 (dense, indexed, kind==9 many_rows), k4r16 many_rows (same_x & distinct x),
    // and fixed mma256_r16 many_rows across all 6 types (q8_0, q4_K, q5_K, q6_K, iq3_xxs, iq3_s).
    {
        const char* ks4_env=std::getenv("STRATA_METAL_Q8_KS4");
        const char* r16_env=std::getenv("STRATA_METAL_MULR16");
        const char* iq3_env=std::getenv("STRATA_METAL_IQ3_MMA");
        const bool auto_on=p::metal_detail::metal_autotune_enabled();
        const bool ks4_on=(ks4_env && *ks4_env)?(std::string(ks4_env)=="1"):auto_on;
        const bool r16_all=r16_env && (std::string(r16_env)=="all" || std::string(r16_env)=="2");
        const bool iq3_on=(iq3_env && *iq3_env)?(std::string(iq3_env)=="1"):auto_on;
        g::DeviceProp prop{};const bool a10=g::get_device_properties(&prop,0)==g::kSuccess && std::string(prop.gcnArchName)=="apple10";
        auto make_quant=[](int type,int ni,int no,uint32_t seed){
            const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,64);
            std::vector<unsigned char> pat(size_t(sample)*rb);
            auto t=ggml_type(type);ggml_quantize_init(t);
            auto src=values(size_t(sample)*ni,0.45f+0.03f*float(seed%7));
            for(size_t i=0;i<src.size();++i) src[i]=src[i]*std::cos(float(i+seed)*0.13f);
            std::vector<float> imp(ni,1.f);
            ggml_quantize_chunk(t,src.data(),pat.data(),0,sample,ni,imp.data());
            std::vector<unsigned char> full(size_t(no)*rb);
            for(int r=0;r<no;++r) std::memcpy(full.data()+size_t(r)*rb,pat.data()+size_t(r%sample)*rb,rb);
            return full;
        };
        if(argc<=1 || std::atoi(argv[1])==8){
            // 1) Q8_0 ks4 dense + indexed parity (no == 2048)
            for(int ni:{2048,4096}){
                const int no=2048, maxr=16;
                auto w=make_quant(8,ni,no,uint32_t(ni+17));
                Buffer dw(w.size());dw.put(w.data(),w.size());
                auto x=values(size_t(maxr)*ni,0.8f);
                Buffer dx(x),qx(k::native_q8_1_bytes(ni,maxr)),y_opt(size_t(maxr)*no*4),y_ref(size_t(maxr)*no*4);
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                for(int rows:{4,5,8,9,12,16}){
                    g::metal::set_optimize(false);
                    k::native_mmvq(8,dw.ptr,qx.ptr,y_ref.as(),ni,no,rows,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq(8,dw.ptr,qx.ptr,y_opt.as(),ni,no,rows,stream);
                    ck(g::stream_synchronize(stream));
                    char label[128];
                    std::snprintf(label,sizeof label,"q8_ks4_dense %dx%d r=%d (ks4=%d)",ni,no,rows,int(ks4_on));
                    bad+=compare(y_opt.read(size_t(rows)*no),y_ref.read(size_t(rows)*no),label,1e-4f);
                }
            }
            // 2) Q8_0 ks4 indexed-row parity (no == 2048, non-contiguous row_ids)
            {
                const int ni=2048, n_full=2203, no=2048, maxr=8;
                auto w=make_quant(8,ni,n_full,91u);
                Buffer dw(w.size());dw.put(w.data(),w.size());
                std::vector<int32_t> row_ids(static_cast<size_t>(no));
                for(int o=0;o<no;++o) row_ids[size_t(o)]=(o*17+11)%n_full;
                Buffer dids(size_t(no)*4);dids.put(row_ids.data(),size_t(no)*4);
                Buffer dx(values(size_t(maxr)*ni,0.8f)),qx(k::native_q8_1_bytes(ni,maxr));
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                Buffer y_full(size_t(maxr)*n_full*4),y_idx(size_t(maxr)*no*4);
                for(int rows:{5,8}){
                    g::metal::set_optimize(false);
                    k::native_mmvq(8,dw.ptr,qx.ptr,y_full.as(),ni,n_full,rows,stream);
                    g::metal::set_optimize(true);
                    p::mmvq_rows_indexed(8,dw.ptr,dids.as<int32_t>(),qx.ptr,y_idx.as(),ni,no,rows,stream);
                    ck(g::stream_synchronize(stream));
                    auto full=y_full.read(size_t(rows)*n_full);
                    std::vector<float> want(size_t(rows)*no);
                    for(int r=0;r<rows;++r)
                        for(int o=0;o<no;++o)
                            want[size_t(r)*no+size_t(o)]=full[size_t(r)*n_full+size_t(row_ids[size_t(o)])];
                    char label[128];
                    std::snprintf(label,sizeof label,"q8_ks4_idx %dx%d(full=%d) r=%d",ni,no,n_full,rows);
                    bad+=compare(y_idx.read(size_t(rows)*no),want,label,1e-4f);
                }
            }
            // 3) Q8_0 native_mmvq_many_rows (kind==9): ks4 (total=2048), ragged (total=2048), mma256 (total=8256), k4r16 (total=1024 same_x & diff_x)
            struct ManyCase{const char* tag; int ni; std::vector<int> outs; bool distinct_x;};
            const std::vector<ManyCase> q8_cases={
                {"ks4_5way",2048,{1024,256,256,256,256},false},
                {"ks4_ragged",2048,{1000,700,348},false},
                {"mma_2way",2048,{8192,64},false},
                {"k4_2way_same",2048,{512,512},false},
                {"k4_2way_diff",2048,{512,512},true},
            };
            for(const ManyCase& mc:q8_cases){
                const int cnt=int(mc.outs.size()), maxr=16;
                std::vector<std::unique_ptr<Buffer>> ws, ys, yrefs, qxs;
                for(int j=0;j<cnt;++j){
                    auto w=make_quant(8,mc.ni,mc.outs[size_t(j)],uint32_t(31+j*13+mc.outs[size_t(j)]));
                    ws.push_back(std::make_unique<Buffer>(w.size()));
                    ws.back()->put(w.data(),w.size());
                    ys.push_back(std::make_unique<Buffer>(size_t(maxr)*size_t(mc.outs[size_t(j)])*4));
                    yrefs.push_back(std::make_unique<Buffer>(size_t(maxr)*size_t(mc.outs[size_t(j)])*4));
                    if(j==0 || mc.distinct_x){
                        auto xv=values(size_t(maxr)*size_t(mc.ni),0.75f+0.07f*float(j));
                        Buffer dx(xv);
                        qxs.push_back(std::make_unique<Buffer>(k::native_q8_1_bytes(mc.ni,maxr)));
                        k::native_quantize_q8_1(dx.as(),qxs.back()->ptr,mc.ni,maxr,stream);
                    }
                }
                k::NativeMmvqMany m{};m.count=cnt;
                for(int j=0;j<cnt;++j){
                    m.w[j]=ws[size_t(j)]->ptr;
                    m.x_q8_1[j]=mc.distinct_x ? qxs[size_t(j)]->ptr : qxs[0]->ptr;
                    m.y[j]=ys[size_t(j)]->as();
                    m.n_out[j]=mc.outs[size_t(j)];
                }
                for(int rows:{5,8,9,12,16}){
                    g::metal::set_optimize(true);
                    const bool fits=k::native_mmvq_many_rows_fits(8,m,mc.ni,rows);
                    if(rows>=9 && r16_all && a10 && !fits){
                        std::printf("FAIL: q8 many_rows %s r=%d expected fits=true\n",mc.tag,rows);++bad;
                    }
                    if(!fits) continue;
                    g::metal::set_optimize(false);
                    for(int j=0;j<cnt;++j) k::native_mmvq(8,m.w[j],m.x_q8_1[j],yrefs[size_t(j)]->as(),mc.ni,m.n_out[j],rows,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq_many_rows(8,m,mc.ni,rows,stream);
                    ck(g::stream_synchronize(stream));
                    for(int j=0;j<cnt;++j){
                        char label[128];
                        std::snprintf(label,sizeof label,"q8_many_%s j=%d no=%d r=%d",mc.tag,j,m.n_out[j],rows);
                        bad+=compare(ys[size_t(j)]->read(size_t(rows)*size_t(m.n_out[j])),
                                     yrefs[size_t(j)]->read(size_t(rows)*size_t(m.n_out[j])),label,1e-4f);
                    }
                }
            }
        }
        // 4) K-quants & IQ3 native_mmvq_many_rows r16 parity (q4_K, q5_K, q6_K, iq3_xxs, iq3_s)
        for(int type:{12,13,14,18,21}){
            if(argc>1 && type!=std::atoi(argv[1])) continue;
            if((type==18 || type==21) && !iq3_on) continue;
            const char* name=ggml_type_name(ggml_type(type));
            const int ni=512, maxr=16;
            for(const std::vector<int>& outs:{std::vector<int>{2048,1024,1024},std::vector<int>{8192,64}}){
                const int cnt=int(outs.size());
                std::vector<std::unique_ptr<Buffer>> ws, ys, yrefs;
                for(int j=0;j<cnt;++j){
                    auto w=make_quant(type,ni,outs[size_t(j)],uint32_t(type*41+j*19+outs[size_t(j)]));
                    ws.push_back(std::make_unique<Buffer>(w.size()));
                    ws.back()->put(w.data(),w.size());
                    ys.push_back(std::make_unique<Buffer>(size_t(maxr)*size_t(outs[size_t(j)])*4));
                    yrefs.push_back(std::make_unique<Buffer>(size_t(maxr)*size_t(outs[size_t(j)])*4));
                }
                Buffer dx(values(size_t(maxr)*ni,0.75f)), qx(k::native_q8_1_bytes(ni,maxr));
                k::native_quantize_q8_1(dx.as(),qx.ptr,ni,maxr,stream);
                k::NativeMmvqMany m{};m.count=cnt;
                for(int j=0;j<cnt;++j){ m.w[j]=ws[size_t(j)]->ptr; m.x_q8_1[j]=qx.ptr; m.y[j]=ys[size_t(j)]->as(); m.n_out[j]=outs[size_t(j)]; }
                for(int rows:{9,12,16}){
                    g::metal::set_optimize(true);
                    const bool fits=k::native_mmvq_many_rows_fits(type,m,ni,rows);
                    if(r16_all && a10 && !fits){
                        std::printf("FAIL: %s many_rows cnt=%d r=%d expected fits=true\n",name,cnt,rows);++bad;
                    }
                    if(!fits) continue;
                    g::metal::set_optimize(false);
                    for(int j=0;j<cnt;++j) k::native_mmvq(type,m.w[j],m.x_q8_1[j],yrefs[size_t(j)]->as(),ni,m.n_out[j],rows,stream);
                    g::metal::set_optimize(true);
                    k::native_mmvq_many_rows(type,m,ni,rows,stream);
                    ck(g::stream_synchronize(stream));
                    for(int j=0;j<cnt;++j){
                        char label[128];
                        std::snprintf(label,sizeof label,"many_r16 %s cnt=%d j=%d no=%d r=%d",name,cnt,j,m.n_out[j],rows);
                        bad+=compare(ys[size_t(j)]->read(size_t(rows)*size_t(m.n_out[j])),
                                     yrefs[size_t(j)]->read(size_t(rows)*size_t(m.n_out[j])),label,1e-4f);
                    }
                }
            }
        }
    }
    p::metal_detail::allow_mm_rows(true);
    ck(g::stream_destroy(stream));ggml_quantize_free();return bad?1:0;
}
