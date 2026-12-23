#include "strata/poly/kernels.hpp"
#if defined(__has_include)
#if __has_include("qwen4_kernels.hpp")
#include "qwen4_kernels.hpp"
#endif
#endif
#include "hw_topo.hpp"
#include "launch.hpp"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
namespace strata::poly {
namespace {
const std::string& gdn_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_RECURRENT_SOURCE);
            p.replace_filename("gdn_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}
bool gdn_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = gdn_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_norm_pack", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_conv4_norm_pack", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_conv4_state_update", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_prepare", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_state_scan", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_state_scan_v32", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_out_fused", err) != nullptr;
    }();
    return ok;
}
const std::string& gdn_mpp_bf16_source() {
    static const std::string src = []() -> std::string {
        const std::string& base = gdn_mpp_source();
        if (base.empty()) return {};
        return std::string("#define STRATA_GDN_BF16 1\n") + base;
    }();
    return src;
}
bool gdn_mpp_bf16_ready() {
    static const bool ok = [] {
        if (!gdn_mpp_ready()) return false;
        const std::string& src = gdn_mpp_bf16_source();
        if (src.empty()) return false;
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_gdn_mpp_bf16", src.c_str(), "poly_gdn_wy_state_scan_bf16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gdn_mpp_bf16", src.c_str(), "poly_gdn_wy_state_scan_v32_bf16", err) != nullptr;
    }();
    return ok;
}
const std::string& recurrent_source() {
    static const auto src = metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    return src;
}
const std::string& recurrent_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + recurrent_source();
    return src;
}
bool gdn_mpp_enabled() {
    const char* v = std::getenv("STRATA_METAL_GDN_MPP");
    if (v && *v) return std::string_view(v) != "0";
    return metal_detail::hw_topo().is_apple10;
}
struct GdnMppStore {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::atomic<size_t> alloc_bytes{0};
    std::vector<void*> retired;
    ~GdnMppStore() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
            alloc_bytes.store(bytes, std::memory_order_release);
        }
        return buf;
    }
};
GdnMppStore& gdn_mpp_store() {
    static GdnMppStore s;
    return s;
}
inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }
struct GdnMppArgs {
    const void* p[19];
    int heads, keys, rows, num_chunks;
    float eps;
    int flags, z_stride, ab_stride;
    int x_stride, pad;
};
static_assert(sizeof(GdnMppArgs) == 192);

struct GdnMppWorkspace {
    int num_chunks = 0;
    size_t qk_b = 0, vuw_b = 0, mqk_b = 0, meta_b = 0, schunk_b = 0, total_ws = 0;
    uint8_t* base = nullptr;
    void* qh = nullptr;
    void* kh = nullptr;
    void* vh = nullptr;
    void* wh = nullptr;
    void* uh = nullptr;
    void* m_qk = nullptr;
    void* meta = nullptr;
    void* s_chunks = nullptr;

    bool init(int rows, int heads, int keys) {
        num_chunks = (rows + 63) / 64;
        qk_b = align256(size_t(num_chunks) * size_t(keys) * 8192ULL * 2ULL);
        vuw_b = align256(size_t(num_chunks) * size_t(heads) * 8192ULL * 2ULL);
        mqk_b = align256(size_t(num_chunks) * size_t(heads) * 4096ULL * 2ULL);
        meta_b = align256(size_t(num_chunks) * size_t(heads) * 132ULL * 4ULL);
        schunk_b = align256(size_t(num_chunks) * size_t(heads) * 16384ULL * 2ULL);
        total_ws = 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b + schunk_b;
        base = static_cast<uint8_t*>(gdn_mpp_store().ensure(total_ws));
        if (!base) return false;
        qh = base;
        kh = base + qk_b;
        vh = base + 2ULL * qk_b;
        wh = base + 2ULL * qk_b + vuw_b;
        uh = base + 2ULL * qk_b + 2ULL * vuw_b;
        m_qk = base + 2ULL * qk_b + 3ULL * vuw_b;
        meta = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b;
        s_chunks = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b;
        return true;
    }
};

void gdn_mpp_run_wy_stages(const GdnMppWorkspace& ws, const GdnMppArgs& ma,
                           const float* alpha, const float* beta, const float* dt, const float* a,
                           float* state, const float* z, const float* norm, void* out_dst,
                           size_t gate_b, size_t head_b, size_t state_b, size_t z_b, size_t norm_b,
                           size_t out_b, size_t out_dst_b,
                           int dim, int heads, int rows, void* s, bool prof, bool state_bf16 = false) {
    if (prof) {
        const uint64_t prep_fl = 8ULL * uint64_t(ws.num_chunks) * uint64_t(heads) * 64ULL * 64ULL * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, ws.total_ws - ws.schunk_b, prep_fl});
    }
    {
        const void* rp[5] = {alpha, beta, dt, a, ws.base};
        const gpu::metal::Access mp[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW};
        const size_t sp[5] = {gate_b, gate_b, head_b, head_b, ws.total_ws};
        metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_prepare", ma, s,
                               {uint32_t(ws.num_chunks), uint32_t(heads), 1u}, 256u,
                               {rp, 5, true, nullptr, mp, sp});
    }
    if (prof) {
        const uint64_t fl = 4ULL * uint64_t(rows) * uint64_t(heads) * uint64_t(dim) * uint64_t(dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, ws.total_ws + state_b, fl});
    }
    {
        const bool use_v32 = (metal_detail::hw_topo().gpu_cores <= 40);
        const char* scan_lib = state_bf16 ? "poly_gdn_mpp_bf16" : "poly_gdn_mpp";
        const std::string& scan_src = state_bf16 ? gdn_mpp_bf16_source() : gdn_mpp_source();
        const char* scan_kernel = state_bf16
            ? (use_v32 ? "poly_gdn_wy_state_scan_v32_bf16" : "poly_gdn_wy_state_scan_bf16")
            : (use_v32 ? "poly_gdn_wy_state_scan_v32" : "poly_gdn_wy_state_scan");
        const uint32_t scan_x = use_v32 ? uint32_t(heads * 4) : uint32_t(heads * 2);
        const void* rs[2] = {ws.base, state};
        const gpu::metal::Access ms[2] = {gpu::metal::Access::RW, gpu::metal::Access::RW};
        const size_t ss[2] = {ws.total_ws, state_b};
        metal_detail::dispatch(scan_lib, scan_src, scan_kernel, ma, s,
                               {scan_x, 1u, 1u}, 256u,
                               {rs, 2, true, nullptr, ms, ss});
    }
    if (prof) {
        const uint64_t fl = 3ULL * uint64_t(rows) * uint64_t(heads) * uint64_t(dim) * uint64_t(dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,
                                    ws.qk_b + ws.schunk_b + ws.mqk_b + ws.vuw_b + out_b + out_dst_b, fl});
    }
    {
        const void* ro[4] = {ws.base, z, norm, out_dst};
        const gpu::metal::Access mo[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t so[4] = {ws.total_ws, z_b, norm_b, out_dst_b};
        metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_out_fused", ma, s,
                               {uint32_t(ws.num_chunks * 2), uint32_t(heads), 1u}, 128u,
                               {ro, 4, true, nullptr, mo, so});
    }
}

void gdn_step_impl(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                   const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                   void* snap,size_t stride,unsigned snaps,bool sigmoid_gate,int snap_fmt,uint32_t* snap_ovf,
                   int z_stride = 0,int ab_stride = 0,void* out_h = nullptr,bool state_bf16 = false) {
    if(dim<=0 || dim>256 || dim%32 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(state_bf16 && dim!=128) throw std::invalid_argument("Metal GDN BF16 state requires dim == 128");
    if(rows<=0) return;
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    struct Args {
        const void* p[12];
        uint64_t stride;
        int dim,heads,keys,rows;
        float eps;
        unsigned snaps;
        int snap_fmt, z_stride, ab_stride, pad;
    } args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap,ovf,out_h},
           stride,dim,heads,keys,rows,eps,snaps,snap_fmt,z_stride,ab_stride,0};
    static_assert(sizeof(Args)==144);
    const std::string& source=recurrent_source();
    static const std::string dev_name=[] {
        gpu::DeviceProp prop{};
        if(gpu::get_device_properties(&prop,0)==gpu::kSuccess) return std::string(prop.name);
        return std::string();
    }();
    static const char* scan_128=[] {
        if(const char* e=std::getenv("STRATA_METAL_POLY_GDN_TB")) {
            const int tb=std::atoi(e);
            if(tb==8) return "poly_gdn_scan_128_tb8";
            if(tb==4) return "poly_gdn_scan_128_tb4";
            if(tb==16) return "poly_gdn_scan_128";
        }
        if(dev_name=="Apple M5 Ultra") return "poly_gdn_scan_128_tb8";
        return "poly_gdn_scan_128";
    }();
    static const char* scan_128_bf16=[] {
        if(const char* e=std::getenv("STRATA_METAL_POLY_GDN_TB")) {
            const int tb=std::atoi(e);
            if(tb==8) return "poly_gdn_scan_128_tb8_bf16";
            if(tb==4) return "poly_gdn_scan_128_tb4_bf16";
            if(tb==16) return "poly_gdn_scan_128_bf16";
        }
        if(dev_name=="Apple M5 Ultra") return "poly_gdn_scan_128_tb8_bf16";
        return "poly_gdn_scan_128_bf16";
    }();
    const size_t qkv_b=4ULL*size_t(rows)*size_t(2*keys+heads)*size_t(dim);
    const size_t eff_ab=(ab_stride>0)?size_t(ab_stride):size_t(heads);
    const size_t eff_z=(z_stride>0)?size_t(z_stride):size_t(heads)*size_t(dim);
    const size_t gate_b=(rows>1)?4ULL*(size_t(rows-1)*eff_ab+size_t(heads)):4ULL*size_t(heads);
    const size_t z_b=(rows>1)?4ULL*(size_t(rows-1)*eff_z+size_t(heads)*size_t(dim)):4ULL*size_t(heads)*size_t(dim);
    const size_t head_b=4ULL*size_t(heads);
    const size_t state_b=(state_bf16?2ULL:4ULL)*size_t(heads)*size_t(dim)*size_t(dim);
    const size_t out_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t out_h_b=out_h?(2ULL*size_t(rows)*size_t(heads)*size_t(dim)):0ULL;
    const size_t norm_b=4ULL*size_t(dim);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads,res);
    };
    auto run_bf16=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent_bf16",recurrent_bf16_source(),kernel,args,s,{groups,1,1},threads,res);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    // Chunked WY-representation Metal 4 matmul2d GDN prefill scan (dim==128, chunk=64, no snapshots).
    // Fuses Q/K L2-norm + FP16 pack, direct log-decay/beta gates, 2-matmul sequential state scan,
    // and parallel output + RMSNorm + sigmoid/silu gate (replaces all 4 legacy GDN kernels).
    bool did_mpp = false;
    const bool z_vec4_ok = ((reinterpret_cast<uintptr_t>(qkv) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u) && ((z_stride % 4) == 0) &&
                           ((reinterpret_cast<uintptr_t>(norm) & 15u) == 0u) &&
                           (out_h ? ((reinterpret_cast<uintptr_t>(out_h) & 7u) == 0u)
                                  : ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u));
    if (rows >= 64 && dim == 128 && snaps == 0 && !snap && z_vec4_ok && gpu::metal::optimize() &&
        gdn_mpp_enabled() && gdn_mpp_ready() && (!state_bf16 || gdn_mpp_bf16_ready())) {
        GdnMppWorkspace ws;
        if (ws.init(rows, heads, keys)) {
            void* out_dst = out_h ? out_h : static_cast<void*>(out);
            const int flags = (sigmoid_gate ? 1 : 0) | (out_h ? 2 : 0);
            GdnMppArgs ma{{qkv, alpha, beta, dt, a, state, out_dst, z, norm,
                           ws.qh, ws.kh, ws.vh, ws.wh, ws.uh, ws.m_qk, ws.meta, ws.s_chunks, nullptr, nullptr},
                          heads, keys, rows, ws.num_chunks, eps, flags, z_stride, ab_stride, 0, 0};
            if (prof) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qkv_b + 2ULL * ws.qk_b + ws.vuw_b,
                                            4ULL * uint64_t(rows) * uint64_t(keys) * uint64_t(dim)});
            }
            {
                const void* r0[2] = {qkv, ws.base};
                const gpu::metal::Access m0[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t s0[2] = {qkv_b, ws.total_ws};
                metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_norm_pack", ma, s,
                                       {uint32_t(ws.num_chunks), uint32_t(heads), 1u}, 256u,
                                       {r0, 2, true, nullptr, m0, s0});
            }
            gdn_mpp_run_wy_stages(ws, ma, alpha, beta, dt, a, state, z, norm, out_dst,
                                  gate_b, head_b, state_b, z_b, norm_b, out_b, out_h ? out_h_b : out_b,
                                  dim, heads, rows, s, prof, state_bf16);
            did_mpp = true;
        }
    }
    if (!did_mpp) {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
        {
            const void* r[1]={qkv};
            const gpu::metal::Access m[1]={gpu::metal::Access::RW};
            const size_t sz[1]={qkv_b};
            run("poly_gdn_norm",rows*keys,32,{r,1,true,nullptr,m,sz});
        }
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
        {
            const void* r[4]={alpha,beta,dt,a};
            const gpu::metal::Access m[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
            const size_t sz[4]={gate_b,gate_b,head_b,head_b};
            run("poly_gdn_gates",(rows*heads+31)/32,32,{r,4,true,nullptr,m,sz});
        }
        // a prompt batch: a lane to each state column and SIMD groups to its rows (poly_gdn_scan); a few rows: a SIMD
        // group to each column
        if(prof) {
            const uint64_t b=(state_bf16?2ULL:4ULL)*uint64_t(heads)*dim*dim*2ULL+4ULL*uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim);
            const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
        }
        {
            const void* r[7]={qkv,alpha,beta,state,out,snap,ovf};
            const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                           gpu::metal::Access::RW,gpu::metal::Access::W,gpu::metal::Access::W,
                                           gpu::metal::Access::RW};
            const size_t sz[7]={qkv_b,gate_b,gate_b,state_b,out_b,0,ovf?4ULL:0ULL};
            const gpu::metal::Resources scan_res{r,ovf?7u:(snap?6u:5u),true,nullptr,m,sz};
            if(state_bf16) {
                if(rows>=8) run_bf16(scan_128_bf16,heads*dim/32,128,scan_res);
                else run_bf16("poly_gdn_state_bf16",heads*dim,32,scan_res);
            } else {
                if(rows>=8 && dim==128) run(scan_128,heads*dim/32,128,scan_res);
                else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64,scan_res);
                else run("poly_gdn_state",heads*dim,32,scan_res);
            }
        }
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                             out_b*2ULL+(out_h?out_h_b:out_b),
                                             4ULL*uint64_t(rows)*heads*dim});
        if (out_h) {
            const void* r[4]={z,norm,out,out_h};
            const gpu::metal::Access m[4]={gpu::metal::Access::R,gpu::metal::Access::R,
                                           gpu::metal::Access::R,gpu::metal::Access::W};
            const size_t sz[4]={z_b,norm_b,out_b,out_h_b};
            run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,4,true,nullptr,m,sz});
        } else {
            const void* r[3]={z,norm,out};
            const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
            const size_t sz[3]={z_b,norm_b,out_b};
            run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,3,true,nullptr,m,sz});
        }
    }
}
bool gdn_conv4_step_sigmoid_strided_try_impl(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream,
    bool state_bf16 = false) {
    if (rows < 64 || dim != 128 || keys <= 0 || heads <= 0 || (heads % keys) != 0) return false;
    if (!proj || !conv_state || !conv_w || !alpha || !beta || !dt || !a || !state || !z || !norm || (!out_h && !out))
        return false;
    const int conv_dim = (2 * keys + heads) * dim;
    const int d_inner = heads * dim;
    if (x_stride < 0 || (x_stride != 0 && (x_stride < conv_dim || (x_stride % 4) != 0))) return false;
    if (z_stride < 0 || (z_stride != 0 && (z_stride < d_inner || (z_stride % 4) != 0))) return false;
    if (ab_stride < 0 || (ab_stride != 0 && ab_stride < heads)) return false;
    const bool aligned = ((reinterpret_cast<uintptr_t>(proj) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(conv_w) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(norm) & 15u) == 0u) &&
                         (out_h ? ((reinterpret_cast<uintptr_t>(out_h) & 7u) == 0u)
                                : ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u));
    if (!aligned) return false;
    if (!gpu::metal::optimize() || !gdn_mpp_enabled() || !gdn_mpp_ready()) return false;
    if (state_bf16 && !gdn_mpp_bf16_ready()) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;

    GdnMppWorkspace ws;
    if (!ws.init(rows, heads, keys)) return false;

    const size_t eff_x = (x_stride > 0) ? size_t(x_stride) : size_t(conv_dim);
    const size_t eff_ab = (ab_stride > 0) ? size_t(ab_stride) : size_t(heads);
    const size_t eff_z = (z_stride > 0) ? size_t(z_stride) : size_t(d_inner);
    const size_t proj_b = 4ULL * (size_t(rows - 1) * eff_x + size_t(conv_dim));
    const size_t conv_state_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t conv_w_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t gate_b = 4ULL * (size_t(rows - 1) * eff_ab + size_t(heads));
    const size_t z_b = 4ULL * (size_t(rows - 1) * eff_z + size_t(d_inner));
    const size_t head_b = 4ULL * size_t(heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(heads) * size_t(dim) * size_t(dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t out_dst_b = out_h ? (2ULL * size_t(rows) * size_t(d_inner)) : out_b;
    const size_t norm_b = 4ULL * size_t(dim);

    void* out_dst = out_h ? out_h : static_cast<void*>(out);
    const int flags = 1 | (out_h ? 2 : 0);
    GdnMppArgs ma{{proj, alpha, beta, dt, a, state, out_dst, z, norm,
                   ws.qh, ws.kh, ws.vh, ws.wh, ws.uh, ws.m_qk, ws.meta, ws.s_chunks, conv_state, conv_w},
                  heads, keys, rows, ws.num_chunks, eps, flags, z_stride, ab_stride, x_stride, 0};

    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    if (prof) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    4ULL * uint64_t(rows) * uint64_t(conv_dim) + 2ULL * ws.qk_b + ws.vuw_b,
                                    12ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    {
        const void* r0[4] = {proj, conv_state, conv_w, ws.base};
        const gpu::metal::Access m0[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s0[4] = {proj_b, conv_state_b, conv_w_b, ws.total_ws};
        metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_conv4_norm_pack", ma, stream,
                               {uint32_t(ws.num_chunks), uint32_t(heads + 2 * keys), 1u}, 32u,
                               {r0, 4, true, nullptr, m0, s0});
    }
    if (prof) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::ConvMix, 2ULL * conv_state_b, 0ULL});
    }
    {
        const void* rs[2] = {proj, conv_state};
        const gpu::metal::Access ms[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t ss[2] = {proj_b, conv_state_b};
        metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_conv4_state_update", ma, stream,
                               {uint32_t((conv_dim + 255) / 256), 1u, 1u}, 256u,
                               {rs, 2, true, nullptr, ms, ss});
    }
    gdn_mpp_run_wy_stages(ws, ma, alpha, beta, dt, a, state, z, norm, out_dst,
                          gate_b, head_b, state_b, z_b, norm_b, out_b, out_dst_b,
                          dim, heads, rows, stream, prof, state_bf16);
    return true;
}
}
bool metal_gdn_strided_enabled() noexcept {
    static const int env = []() -> int {
        const char* v = std::getenv("STRATA_METAL_GDN_STRIDED");
        if (!v || !*v) return -1;
        char buf[16];
        size_t len = 0;
        while (v[len] && len < sizeof(buf) - 1) {
            const unsigned char ch = static_cast<unsigned char>(v[len]);
            buf[len] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : static_cast<char>(ch);
            ++len;
        }
        buf[len] = '\0';
        const std::string_view sv(buf, len);
        if (sv == "0" || sv == "off" || sv == "false" || sv == "no") return 0;
        if (sv == "1" || sv == "on" || sv == "true" || sv == "yes" || sv == "auto") return 1;
        return -1;
    }();
    if (env == 0) return false;
    return gpu::metal::optimize();
}
namespace metal_detail {
void prewarm_gdn_mpp() {
    if (gpu::metal::optimize() && gdn_mpp_enabled()) (void) gdn_mpp_ready();
}
}
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,false,snap_fmt,snap_ovf);
}
void gdn_step_strided(float* qkv,float* alpha,float* beta,int ab_stride,const float* dt,const float* a,
                      float* state,const float* z,int z_stride,const float* norm,float* out,void* out_h,
                      int dim,int heads,int keys,int rows,float eps,void* s,
                      void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,
                  snap,stride,snaps,false,snap_fmt,snap_ovf,z_stride,ab_stride,out_h);
}
void gdn_step_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                      const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                      void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,true,snap_fmt,snap_ovf);
}
void gdn_step_sigmoid_strided(float* qkv,float* alpha,float* beta,int ab_stride,const float* dt,const float* a,
                              float* state,const float* z,int z_stride,const float* norm,float* out,void* out_h,
                              int dim,int heads,int keys,int rows,float eps,void* s,
                              void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,
                  snap,stride,snaps,true,snap_fmt,snap_ovf,z_stride,ab_stride,out_h);
}
bool gdn_conv4_step_sigmoid_strided_try(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream) {
    return gdn_conv4_step_sigmoid_strided_try_impl(
        proj, x_stride, conv_state, conv_w, alpha, beta, ab_stride, dt, a,
        state, z, z_stride, norm, out, out_h, dim, heads, keys, rows, eps, stream, false);
}
void metal_gdn_step_sigmoid_bf16(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,
                                 const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                                 float eps,void* s,void* snap,size_t stride,unsigned snaps,int snap_fmt,
                                 uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,
                  snap,stride,snaps,true,snap_fmt,snap_ovf,0,0,nullptr,true);
}
void metal_gdn_step_sigmoid_strided_bf16(float* qkv,float* alpha,float* beta,int ab_stride,const float* dt,
                                         const float* a,float* state,const float* z,int z_stride,const float* norm,
                                         float* out,void* out_h,int dim,int heads,int keys,int rows,float eps,
                                         void* s,void* snap,size_t stride,unsigned snaps,int snap_fmt,
                                         uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,
                  snap,stride,snaps,true,snap_fmt,snap_ovf,z_stride,ab_stride,out_h,true);
}
bool metal_gdn_conv4_step_sigmoid_strided_bf16_try(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream) {
    return gdn_conv4_step_sigmoid_strided_try_impl(
        proj, x_stride, conv_state, conv_w, alpha, beta, ab_stride, dt, a,
        state, z, z_stride, norm, out, out_h, dim, heads, keys, rows, eps, stream, true);
}
void metal_gdn_step_seqs_sigmoid_bf16(float* qkv,float* alpha,float* beta,const float* dt,const float* a,
                                      const SeqStates& seqs,const float* z,const float* norm,float* out,int dim,
                                      int heads,int keys,int rows,float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("metal_gdn_step_seqs_sigmoid_bf16: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),dt,a,seqs.state[k],z+f*inner,norm,
                      out+f*inner,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true,
                      seqs.snap_fmt,seqs.snap_ovf,0,0,nullptr,true);
    }
}
void gdn_step_seqs_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,const SeqStates& seqs,
                           const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                           float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs_sigmoid: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),dt,a,seqs.state[k],z+f*inner,norm,
                      out+f*inner,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true,
                      seqs.snap_fmt,seqs.snap_ovf);
    }
}
namespace metal_detail {
void* gdn_mpp_store_ensure(size_t need) {
    return gdn_mpp_store().ensure(need);
}
size_t gdn_mpp_store_allocated_bytes() noexcept {
    return gdn_mpp_store().alloc_bytes.load(std::memory_order_acquire);
}
}  // namespace metal_detail
}
