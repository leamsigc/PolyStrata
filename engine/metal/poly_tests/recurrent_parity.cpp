#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
namespace p=strata::poly;
namespace {
struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    void set(const char* v) { setenv(name, v, 1); }
    ~ScopedEnv() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
};
float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}
std::vector<float> unpack_f16(const std::vector<uint16_t>& h) {
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = f16_to_f32(h[i]);
    return out;
}
int compare_f32_exact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &ref[i], 4);
        if (a != b) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int compare_u16_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int check_slice_untouched(const std::vector<float>& got, const std::vector<float>& orig,
                          int rows, int stride, int col_begin, int col_end, const char* label) {
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(stride);
        for (int c = col_begin; c < col_end; ++c) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &got[base + size_t(c)], 4);
            std::memcpy(&b, &orig[base + size_t(c)], 4);
            if (a != b) ++bad;
        }
    }
    std::printf("%s: %d modified elements\n", label, bad);
    return bad;
}
void cpu_conv4_gdn_sigmoid_ref(
    const std::vector<float>& proj, int x_stride, std::vector<float>& conv_state, const std::vector<float>& conv_w,
    const std::vector<float>& alpha, const std::vector<float>& beta, int ab_stride,
    const std::vector<float>& dt, const std::vector<float>& decay, std::vector<float>& state,
    const std::vector<float>& z, int z_stride, const std::vector<float>& norm,
    std::vector<float>& out, int dim, int heads, int keys, int rows, float eps) {
    const int conv_dim = (2 * keys + heads) * dim;
    const int d_inner = heads * dim;
    const int eff_x = (x_stride > 0) ? x_stride : conv_dim;
    const int eff_z = (z_stride > 0) ? z_stride : d_inner;
    const int eff_ab = (ab_stride > 0) ? ab_stride : heads;
    out.assign(size_t(rows) * size_t(d_inner), 0.0f);
    std::vector<double> qkv(size_t(conv_dim), 0.0);
    std::vector<double> st(state.begin(), state.end());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < conv_dim; ++c) {
            float* cs = conv_state.data() + size_t(c) * 3;
            const double x = double(proj[size_t(r) * size_t(eff_x) + size_t(c)]);
            const double v = double(cs[0]) * conv_w[size_t(c) * 4 + 0] +
                             double(cs[1]) * conv_w[size_t(c) * 4 + 1] +
                             double(cs[2]) * conv_w[size_t(c) * 4 + 2] +
                             x * conv_w[size_t(c) * 4 + 3];
            qkv[size_t(c)] = v / (1.0 + std::exp(-v));
            cs[0] = cs[1];
            cs[1] = cs[2];
            cs[2] = float(x);
        }
        for (int hk = 0; hk < keys; ++hk) {
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < dim; ++i) {
                const double qv = qkv[size_t(hk * dim + i)];
                const double kv = qkv[size_t((keys + hk) * dim + i)];
                qs += qv * qv;
                ks += kv * kv;
            }
            const double qi = 1.0 / (std::sqrt(qs + double(eps)) * std::sqrt(double(dim)));
            const double ki = 1.0 / std::sqrt(ks + double(eps));
            for (int i = 0; i < dim; ++i) {
                qkv[size_t(hk * dim + i)] *= qi;
                qkv[size_t((keys + hk) * dim + i)] *= ki;
            }
        }
        for (int h = 0; h < heads; ++h) {
            const int hk = h % keys;
            const double g_in = double(alpha[size_t(r) * size_t(eff_ab) + size_t(h)]) + double(dt[size_t(h)]);
            const double sp = (g_in > 20.0) ? g_in : std::log1p(std::exp(g_in));
            const double g_dec = std::exp(sp * double(decay[size_t(h)]));
            const double b_val = 1.0 / (1.0 + std::exp(-double(beta[size_t(r) * size_t(eff_ab) + size_t(h)])));
            double o_row[256];
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) {
                double* col = st.data() + size_t(h * dim + j) * size_t(dim);
                double sk = 0.0;
                for (int i = 0; i < dim; ++i) sk += col[i] * g_dec * qkv[size_t((keys + hk) * dim + i)];
                const double d = (qkv[size_t((2 * keys + h) * dim + j)] - sk) * b_val;
                double o = 0.0;
                for (int i = 0; i < dim; ++i) {
                    col[i] = col[i] * g_dec + qkv[size_t((keys + hk) * dim + i)] * d;
                    o += col[i] * qkv[size_t(hk * dim + i)];
                }
                o_row[j] = o;
                ss += o * o;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(eps));
            for (int j = 0; j < dim; ++j) {
                const double zv = double(z[size_t(r) * size_t(eff_z) + size_t(h * dim + j)]);
                const double sig = 1.0 / (1.0 + std::exp(-zv));
                out[size_t(r) * size_t(d_inner) + size_t(h * dim + j)] = float(o_row[j] * inv * double(norm[size_t(j)]) * sig);
            }
        }
    }
    for (size_t i = 0; i < state.size(); ++i) state[i] = float(st[i]);
}
}
int main(){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    // 5 rows: a SIMD group to each state column; 40: a lane to each (poly_gdn_scan, heads of 64 and 128), q and k
    // staged in blocks the 40 rows cross
    for(int rows:{5,40})for(int dim:{32,64,128,256}){
        const int heads=4,keys=2;const size_t row_n=(2*keys+heads)*dim,state_n=heads*dim*dim,stride=state_n+17;const unsigned snaps=0x15;
        auto qkv=values(rows*row_n,.7f),alpha=values(rows*heads,.4f),beta=values(rows*heads,.2f),dt=values(heads,.1f),decay=values(heads,.1f),state=values(state_n,.03f),z=values(rows*heads*dim,.8f),norm=values(dim,.1f);
        for(auto& v:decay)v=-.4f-std::abs(v);for(auto& v:norm)v+=1;
        Buffer dq(qkv),da(alpha),db(beta),dd(dt),ddec(decay),dstate(state),dz(z),dn(norm),out(rows*heads*dim*4),snap(stride*3*4);
        std::vector<float> ref(rows*heads*dim),snapref(stride*3,0);
        int saved=0;
        for(int r=0;r<rows;++r){
            float* x=qkv.data()+r*row_n;
            for(int h=0;h<keys;++h){double qs=0,ks=0;for(int i=0;i<dim;++i){qs+=double(x[h*dim+i])*x[h*dim+i];ks+=double(x[(keys+h)*dim+i])*x[(keys+h)*dim+i];}
                for(int i=0;i<dim;++i){x[h*dim+i]/=std::sqrt(qs+1e-5)*std::sqrt(double(dim));x[(keys+h)*dim+i]/=std::sqrt(ks+1e-5);}}
            for(int h=0;h<heads;++h){double g=alpha[r*heads+h]+dt[h];alpha[r*heads+h]=std::exp(std::log1p(std::exp(g))*decay[h]);beta[r*heads+h]=1/(1+std::exp(-beta[r*heads+h]));
                for(int j=0;j<dim;++j){float* col=state.data()+(h*dim+j)*dim;double sk=0;for(int i=0;i<dim;++i)sk+=double(col[i])*alpha[r*heads+h]*x[(keys+h%keys)*dim+i];
                    double d=(x[(2*keys+h)*dim+j]-sk)*beta[r*heads+h],o=0;
                    for(int i=0;i<dim;++i){col[i]=col[i]*alpha[r*heads+h]+x[(keys+h%keys)*dim+i]*d;o+=double(col[i])*x[(h%keys)*dim+i];}ref[(r*heads+h)*dim+j]=o;}
                double ss=0;for(int j=0;j<dim;++j){double v=ref[(r*heads+h)*dim+j];ss+=v*v;}
                for(int j=0;j<dim;++j){size_t at=(r*heads+h)*dim+j;ref[at]*=norm[j]/std::sqrt(ss/dim+1e-5)*(z[at]/(1+std::exp(-z[at])));}
            }
            if(r<32 && ((snaps>>r)&1u)){std::copy(state.begin(),state.end(),snapref.begin()+saved*stride);++saved;}
        }
        ck(g::memset_async(snap.ptr,0,stride*3*4,stream));
        p::gdn_step(dq.as(),da.as(),db.as(),dd.as(),ddec.as(),dstate.as(),dz.as(),dn.as(),out.as(),dim,heads,keys,rows,1e-5f,stream,snap.as(),stride,snaps);ck(g::stream_synchronize(stream));
        bad+=compare(out.read(ref.size()),ref,"GDN output",2e-4f);bad+=compare(dstate.read(state.size()),state,"GDN state");bad+=compare(snap.read(snapref.size()),snapref,"GDN snapshots");
        bad+=compare(dq.read(qkv.size()),qkv,"GDN normalized Q/K");bad+=compare(da.read(alpha.size()),alpha,"GDN decay");
    }
    // The fourth convolution tap and sparse snapshots, used by Qwen's GDN.
    int channels=37,rows=7;auto x=values(channels*rows),w=values(channels*4,.3f),state=values(channels*3,.1f);auto ref=values(x.size(),0),snapref=values(channels*3*3,0);
    Buffer dx(x),dw(w),ds(state),out(x.size()*4),snap(snapref.size()*4);unsigned mask=0x49;int saved=0;
    for(int r=0;r<rows;++r){for(int c=0;c<channels;++c){float* st=state.data()+c*3;float v=st[0]*w[c*4]+st[1]*w[c*4+1]+st[2]*w[c*4+2]+x[r*channels+c]*w[c*4+3];ref[r*channels+c]=v/(1+std::exp(-v));st[0]=st[1];st[1]=st[2];st[2]=x[r*channels+c];}if((mask>>r)&1){std::copy(state.begin(),state.end(),snapref.begin()+saved*state.size());++saved;}}
    p::conv4_silu(dx.as(),ds.as(),dw.as(),out.as(),channels,rows,stream,snap.as(),state.size(),mask);ck(g::stream_synchronize(stream));bad+=compare(out.read(ref.size()),ref,"conv4 output");bad+=compare(snap.read(snapref.size()),snapref,"conv4 snapshots");
    bad+=compare(ds.read(state.size()),state,"conv4 state");
    // LFM2's short convolution (B * x in, C * out, two taps of state), over two calls: 7 rows, then 1 (fewer rows
    // than the state holds, so part of the old state stays)
    {
        int ch=29;auto xs=values(ch*3*8,.7f),ws=values(ch*3,.4f),st=values(ch*2,.2f);auto stref=st;std::vector<float> want(ch*8);
        for(int r=0;r<8;++r)for(int c=0;c<ch;++c){const float* x=&xs[r*ch*3];float v=x[c]*x[2*ch+c];float* s=&stref[c*2];
            want[r*ch+c]=(s[0]*ws[c*3]+s[1]*ws[c*3+1]+v*ws[c*3+2])*x[ch+c];s[0]=s[1];s[1]=v;}
        Buffer dxs(xs),dws(ws),dst(st),o(ch*8*4);
        p::shortconv(dxs.as(),dst.as(),dws.as(),o.as(),ch,7,stream,nullptr,0,0);
        p::shortconv(dxs.as()+ch*3*7,dst.as(),dws.as(),o.as()+ch*7,ch,1,stream,nullptr,0,0);ck(g::stream_synchronize(stream));
        bad+=compare(o.read(want.size()),want,"short conv output");bad+=compare(dst.read(stref.size()),stref,"short conv state");
    }
    // Strided conv4_silu on interleaved [qkv | z] matches q4_split_2d + conv4_silu bit-for-bit, leaving z untouched.
    for (int srows : {7, 128}) {
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int x_stride = conv_dim + d_inner;
        const size_t state_n = size_t(conv_dim) * 3;
        const size_t snap_stride = state_n + 13;
        const unsigned smask = (srows == 7) ? 0x49u : 0x105u;
        const int n_snaps = 3;
        auto qg = values(size_t(srows) * size_t(x_stride), 0.7f);
        auto cw = values(size_t(conv_dim) * 4, 0.3f);
        auto st0 = values(state_n, 0.1f);
        Buffer dqg_ref(qg), dqg_str(qg), dcw(cw);
        Buffer dproj(size_t(srows) * size_t(conv_dim) * 4), dz(size_t(srows) * size_t(d_inner) * 4);
        Buffer dst_ref(st0), dst_str(st0);
        Buffer dout_ref(size_t(srows) * size_t(conv_dim) * 4), dout_str(size_t(srows) * size_t(conv_dim) * 4);
        Buffer dsnap_ref(snap_stride * size_t(n_snaps) * 4), dsnap_str(snap_stride * size_t(n_snaps) * 4);
        ck(g::memset_async(dsnap_ref.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        ck(g::memset_async(dsnap_str.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        p::q4_split_2d(dqg_ref.as(), dproj.as(), dz.as(), conv_dim, d_inner, srows, stream);
        p::conv4_silu(dproj.as(), dst_ref.as(), dcw.as(), dout_ref.as(), conv_dim, srows, stream,
                      dsnap_ref.as(), snap_stride, smask);
        p::conv4_silu_strided(dqg_str.as(), x_stride, dst_str.as(), dcw.as(), dout_str.as(), conv_dim, srows, stream,
                              dsnap_str.as(), snap_stride, smask);
        ck(g::stream_synchronize(stream));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d out", srows);
        bad += compare_f32_exact(dout_str.read(size_t(srows) * size_t(conv_dim)),
                                 dout_ref.read(size_t(srows) * size_t(conv_dim)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d state", srows);
        bad += compare_f32_exact(dst_str.read(state_n), dst_ref.read(state_n), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d snaps", srows);
        bad += compare_f32_exact(dsnap_str.read(snap_stride * size_t(n_snaps)),
                                 dsnap_ref.read(snap_stride * size_t(n_snaps)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d z untouched", srows);
        bad += check_slice_untouched(dqg_str.read(qg.size()), qg, srows, x_stride, conv_dim, x_stride, lbl);
    }
    // Strided gdn_step_sigmoid on interleaved [qkv | z] and [beta | alpha], FP32 and direct FP16 output.
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int z_stride = conv_dim + d_inner;
        const int ab_stride = 2 * heads;
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        for (int grows : {5, 40, 128, 256}) {
            const size_t qkv_n = size_t(grows) * size_t(conv_dim);
            const size_t out_n = size_t(grows) * size_t(d_inner);
            auto qkv = values(qkv_n, 0.7f);
            auto qg = values(size_t(grows) * size_t(z_stride), 0.8f);
            auto ba = values(size_t(grows) * size_t(ab_stride), 0.35f);
            auto dt = values(heads, 0.1f);
            auto dec = values(heads, 0.1f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(state_n, 0.03f);
            auto norm = values(dim, 0.1f);
            for (auto& v : norm) v += 1.0f;

            Buffer ddt(dt), ddec(dec), dnorm(norm);
            // Reference: q4_split_2d + packed gdn_step_sigmoid + to_half
            Buffer dqkv_r(qkv), dqg_r(qg), dba_r(ba), dst_r(st0);
            Buffer dproj_r(qkv_n * 4), dz_r(out_n * 4);
            Buffer dbeta_r(size_t(grows) * size_t(heads) * 4), dalpha_r(size_t(grows) * size_t(heads) * 4);
            Buffer dout_r(out_n * 4), douth_r(out_n * 2);
            p::q4_split_2d(dqg_r.as(), dproj_r.as(), dz_r.as(), conv_dim, d_inner, grows, stream);
            p::q4_split_2d(dba_r.as(), dbeta_r.as(), dalpha_r.as(), heads, heads, grows, stream);
            p::gdn_step_sigmoid(dqkv_r.as(), dalpha_r.as(), dbeta_r.as(), ddt.as(), ddec.as(), dst_r.as(),
                                dz_r.as(), dnorm.as(), dout_r.as(), dim, heads, keys, grows, 1e-5f, stream);
            p::to_half(dout_r.as(), douth_r.ptr, d_inner, d_inner, grows, stream);

            // Strided FP32 (out_h = nullptr)
            Buffer dqkv_s1(qkv), dqg_s1(qg), dba_s1(ba), dst_s1(st0), dout_s1(out_n * 4);
            p::gdn_step_sigmoid_strided(dqkv_s1.as(), dba_s1.as() + heads, dba_s1.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s1.as(), dqg_s1.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s1.as(), nullptr, dim, heads, keys, grows, 1e-5f, stream);

            // Strided direct FP16 (out_h != nullptr)
            Buffer dqkv_s2(qkv), dqg_s2(qg), dba_s2(ba), dst_s2(st0), dout_s2(out_n * 4), douth_s2(out_n * 2);
            p::gdn_step_sigmoid_strided(dqkv_s2.as(), dba_s2.as() + heads, dba_s2.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s2.as(), dqg_s2.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s2.as(), douth_s2.ptr, dim, heads, keys, grows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));

            const auto ref_out = dout_r.read(out_n);
            const auto ref_st = dst_r.read(state_n);
            const auto ref_h = douth_r.read<uint16_t>(out_n);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 out", grows);
            bad += compare_f32_exact(dout_s1.read(out_n), ref_out, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 state", grows);
            bad += compare_f32_exact(dst_s1.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s1.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 out", grows);
            bad += compare_u16_exact(douth_s2.read<uint16_t>(out_n), ref_h, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 state", grows);
            bad += compare_f32_exact(dst_s2.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s2.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
        }
        g::metal::set_optimize(prev_opt);
    }
    // Direct FP16 gdn_step_strided (silu gate, contiguous and strided) matches gdn_step + to_half bit-for-bit
    // on both Metal 3 (poly_gdn_out, optimize=false) and Metal 4 (gdn_mpp, optimize=true, rows >= 64).
    {
        const bool prev_opt = g::metal::optimize();
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int z_stride = conv_dim + d_inner;
        const int ab_stride = 2 * heads;
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        for (bool opt_mode : {false, true}) {
            g::metal::set_optimize(opt_mode);
            for (int grows : {1, 16, 32, 64, 128}) {
                const size_t qkv_n = size_t(grows) * size_t(conv_dim);
                const size_t out_n = size_t(grows) * size_t(d_inner);
                auto qkv = values(qkv_n, 0.7f);
                auto qg = values(size_t(grows) * size_t(z_stride), 0.8f);
                auto ba = values(size_t(grows) * size_t(ab_stride), 0.35f);
                auto dt = values(heads, 0.1f);
                auto dec = values(heads, 0.1f);
                for (auto& v : dec) v = -0.4f - std::abs(v);
                auto st0 = values(state_n, 0.03f);
                auto norm = values(dim, 0.1f);
                for (auto& v : norm) v += 1.0f;

                Buffer ddt(dt), ddec(dec), dnorm(norm);
                // Reference: split + packed gdn_step + to_half
                Buffer dqkv_r(qkv), dqg_r(qg), dba_r(ba), dst_r(st0);
                Buffer dproj_r(qkv_n * 4), dz_r(out_n * 4);
                Buffer dbeta_r(size_t(grows) * size_t(heads) * 4), dalpha_r(size_t(grows) * size_t(heads) * 4);
                Buffer dout_r(out_n * 4), douth_r(out_n * 2);
                p::q4_split_2d(dqg_r.as(), dproj_r.as(), dz_r.as(), conv_dim, d_inner, grows, stream);
                p::q4_split_2d(dba_r.as(), dbeta_r.as(), dalpha_r.as(), heads, heads, grows, stream);
                p::gdn_step(dqkv_r.as(), dalpha_r.as(), dbeta_r.as(), ddt.as(), ddec.as(), dst_r.as(),
                            dz_r.as(), dnorm.as(), dout_r.as(), dim, heads, keys, grows, 1e-5f, stream);
                p::to_half(dout_r.as(), douth_r.ptr, d_inner, d_inner, grows, stream);

                // Contiguous (ab_stride=0, z_stride=0) direct FP16 (out_h != nullptr) — Qwen35::gdn() path
                Buffer dqkv_c(qkv), dqg_c(qg), dba_c(ba), dst_c(st0);
                Buffer dproj_c(qkv_n * 4), dz_c(out_n * 4);
                Buffer dbeta_c(size_t(grows) * size_t(heads) * 4), dalpha_c(size_t(grows) * size_t(heads) * 4);
                Buffer dout_c(out_n * 4), douth_c(out_n * 2);
                p::q4_split_2d(dqg_c.as(), dproj_c.as(), dz_c.as(), conv_dim, d_inner, grows, stream);
                p::q4_split_2d(dba_c.as(), dbeta_c.as(), dalpha_c.as(), heads, heads, grows, stream);
                p::gdn_step_strided(dqkv_c.as(), dalpha_c.as(), dbeta_c.as(), 0,
                                    ddt.as(), ddec.as(), dst_c.as(), dz_c.as(), 0,
                                    dnorm.as(), dout_c.as(), douth_c.ptr, dim, heads, keys, grows, 1e-5f, stream);

                // Strided direct FP16 (out_h != nullptr)
                Buffer dqkv_s(qkv), dqg_s(qg), dba_s(ba), dst_s(st0), dout_s(out_n * 4), douth_s(out_n * 2);
                p::gdn_step_strided(dqkv_s.as(), dba_s.as() + heads, dba_s.as(), ab_stride,
                                    ddt.as(), ddec.as(), dst_s.as(), dqg_s.as() + conv_dim, z_stride,
                                    dnorm.as(), dout_s.as(), douth_s.ptr, dim, heads, keys, grows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));

                const auto ref_st = dst_r.read(state_n);
                const auto ref_h = douth_r.read<uint16_t>(out_n);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d contig f16 out", int(opt_mode), grows);
                bad += compare_u16_exact(douth_c.read<uint16_t>(out_n), ref_h, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d contig f16 state", int(opt_mode), grows);
                bad += compare_f32_exact(dst_c.read(state_n), ref_st, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided f16 out", int(opt_mode), grows);
                bad += compare_u16_exact(douth_s.read<uint16_t>(out_n), ref_h, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided f16 state", int(opt_mode), grows);
                bad += compare_f32_exact(dst_s.read(state_n), ref_st, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided qkv untouched", int(opt_mode), grows);
                bad += check_slice_untouched(dqg_s.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
            }
        }
        g::metal::set_optimize(prev_opt);
    }
    // Direct FP16 swiglu_clamp_half matches swiglu_clamp + to_half bit-for-bit (unclamped and clamped).
    {
        const int srows = 64, n_ff = 256;
        const int total = srows * n_ff;
        auto gv = values(size_t(total), 12.0f);
        auto uv = values(size_t(total), 12.0f);
        for (size_t i = 0; i < uv.size(); ++i) uv[i] = 12.0f * std::cos(float(i) * 0.29f - 0.11f);
        Buffer dg(gv), du(uv), df32(size_t(total) * 4), dh_ref(size_t(total) * 2), dh_got(size_t(total) * 2);
        for (float limit : {std::numeric_limits<float>::infinity(), 7.0f}) {
            p::swiglu_clamp(dg.as(), du.as(), df32.as(), total, limit, stream);
            p::to_half(df32.as(), dh_ref.ptr, n_ff, n_ff, srows, stream);
            const bool ok = p::swiglu_clamp_half(dg.as(), du.as(), dh_got.ptr, total, limit, stream);
            ck(g::stream_synchronize(stream));
            if (!ok) {
                std::printf("swiglu_clamp_half(limit=%g) returned false\n", limit);
                ++bad;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "swiglu_clamp_half limit=%g", limit);
            bad += compare_u16_exact(dh_got.read<uint16_t>(size_t(total)), dh_ref.read<uint16_t>(size_t(total)), lbl);
        }
    }
    // Fused Metal 4 MPP conv4 + SiLU + Q/K L2-norm + WY GDN prefill parity, rollback, and Qwen4 microbenchmark.
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const char* orig_env = std::getenv("STRATA_METAL_GDN_MPP");
        const bool user_forced_off = (orig_env && std::string(orig_env) == "0");
        const bool user_forced_on = (orig_env && *orig_env && std::string(orig_env) != "0");

        // 1. Explicit rollback test: STRATA_METAL_GDN_MPP=0 must return false and touch no outputs/states.
        {
            ScopedEnv env("STRATA_METAL_GDN_MPP");
            env.set("0");
            const int dim = 128, heads = 4, keys = 2, rows = 64;
            const int conv_dim = (2 * keys + heads) * dim, d_inner = heads * dim;
            const int stride = conv_dim + d_inner + 2 * heads;
            auto buf = values(size_t(rows) * size_t(stride), 0.7f);
            auto cw = values(size_t(conv_dim) * 4, 0.3f);
            auto cs0 = values(size_t(conv_dim) * 3, 0.25f);
            auto dt = values(size_t(heads), 0.1f);
            auto dec = values(size_t(heads), 0.1f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(size_t(heads) * size_t(dim) * size_t(dim), 0.05f);
            auto norm = values(size_t(dim), 0.1f);
            for (auto& v : norm) v += 1.0f;
            auto out0 = values(size_t(rows) * size_t(d_inner), 0.13f);
            Buffer dbuf(buf), dcw(cw), dcs(cs0), ddt(dt), ddec(dec), dst(st0), dnorm(norm), dout(out0);
            const bool ran = p::gdn_conv4_step_sigmoid_strided_try(
                dbuf.as(), stride, dcs.as(), dcw.as(),
                dbuf.as() + conv_dim + d_inner + heads, dbuf.as() + conv_dim + d_inner, stride,
                ddt.as(), ddec.as(), dst.as(), dbuf.as() + conv_dim, stride, dnorm.as(),
                dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));
            if (ran) {
                std::printf("gdn_conv4_step_sigmoid_strided_try rollback (MPP=0): unexpectedly returned true\n");
                ++bad;
            }
            bad += compare_f32_exact(dcs.read(cs0.size()), cs0, "gdn_conv4 rollback conv_state untouched");
            bad += compare_f32_exact(dst.read(st0.size()), st0, "gdn_conv4 rollback state untouched");
            bad += compare_f32_exact(dout.read(out0.size()), out0, "gdn_conv4 rollback out untouched");
        }

        if (!user_forced_off) {
            ScopedEnv env("STRATA_METAL_GDN_MPP");
            env.set("1");

            // Probe whether Metal 4 GDN MPP pipelines are available on this OS/GPU.
            bool mpp_avail = false;
            {
                const int dim = 128, heads = 4, keys = 2, rows = 64;
                const int conv_dim = (2 * keys + heads) * dim, d_inner = heads * dim;
                Buffer dp(size_t(rows) * size_t(conv_dim) * 4), dcs(size_t(conv_dim) * 3 * 4),
                       dcw(size_t(conv_dim) * 4 * 4), da(size_t(rows) * size_t(heads) * 4),
                       db(size_t(rows) * size_t(heads) * 4), ddt(size_t(heads) * 4), ddec(size_t(heads) * 4),
                       dst(size_t(heads) * size_t(dim) * size_t(dim) * 4), dz(size_t(rows) * size_t(d_inner) * 4),
                       dnorm(size_t(dim) * 4), dout(size_t(rows) * size_t(d_inner) * 4);
                ck(g::memset_async(dp.ptr, 0, size_t(rows) * size_t(conv_dim) * 4, stream));
                ck(g::memset_async(dcs.ptr, 0, size_t(conv_dim) * 3 * 4, stream));
                ck(g::memset_async(dcw.ptr, 0, size_t(conv_dim) * 4 * 4, stream));
                ck(g::memset_async(da.ptr, 0, size_t(rows) * size_t(heads) * 4, stream));
                ck(g::memset_async(db.ptr, 0, size_t(rows) * size_t(heads) * 4, stream));
                ck(g::memset_async(ddt.ptr, 0, size_t(heads) * 4, stream));
                ck(g::memset_async(ddec.ptr, 0, size_t(heads) * 4, stream));
                ck(g::memset_async(dst.ptr, 0, size_t(heads) * size_t(dim) * size_t(dim) * 4, stream));
                ck(g::memset_async(dz.ptr, 0, size_t(rows) * size_t(d_inner) * 4, stream));
                ck(g::memset_async(dnorm.ptr, 0, size_t(dim) * 4, stream));
                mpp_avail = p::gdn_conv4_step_sigmoid_strided_try(
                    dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                    dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
                if (!mpp_avail && user_forced_on) {
                    std::printf("gdn_conv4_step_sigmoid_strided_try probe failed with STRATA_METAL_GDN_MPP=1\n");
                    ++bad;
                }
                // Guard fallback checks: rows<64, dim!=128, unaligned x_stride must return false.
                if (mpp_avail) {
                    const bool r63 = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, 63, 1e-5f, stream);
                    const bool d64 = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, 64, heads, keys, rows, 1e-5f, stream);
                    const bool bad_str = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), conv_dim + 1, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    if (r63 || d64 || bad_str) {
                        std::printf("gdn_conv4 guard fallback failed: r63=%d d64=%d bad_str=%d\n", r63, d64, bad_str);
                        ++bad;
                    }
                }
            }

            if (mpp_avail) {
                // 2. CPU FP64 ground-truth parity across all 16x16/32x32/64x64 chunk-tail boundaries.
                // Tests both grouped (heads=4, keys=2) and ungrouped (heads=4, keys=4) paths, with
                // mixed per-head decay scales (slow long-memory -0.01 to fast -1.5) to stress L inversion.
                for (int keys : {2, 4}) {
                    const int dim = 128, heads = 4;
                    const int conv_dim = (2 * keys + heads) * dim;
                    const int d_inner = heads * dim;
                    const int stride = conv_dim + d_inner + 2 * heads;
                    for (int rows : {64, 65, 81, 97, 113, 130}) {
                        auto packed = values(size_t(rows) * size_t(stride), 0.7f);
                        auto cw = values(size_t(conv_dim) * 4, 0.3f);
                        auto cs0 = values(size_t(conv_dim) * 3, 0.25f);
                        auto dt = values(size_t(heads), 0.1f);
                        std::vector<float> dec = {-0.01f, -0.15f, -0.45f, -1.50f};
                        auto st0 = values(size_t(heads) * size_t(dim) * size_t(dim), 0.04f);
                        auto norm = values(size_t(dim), 0.1f);
                        for (auto& v : norm) v += 1.0f;

                        // Extract views for CPU FP64 reference.
                        std::vector<float> z_ref(size_t(rows) * size_t(d_inner));
                        std::vector<float> a_ref(size_t(rows) * size_t(heads));
                        std::vector<float> b_ref(size_t(rows) * size_t(heads));
                        for (int r = 0; r < rows; ++r) {
                            const float* row = packed.data() + size_t(r) * size_t(stride);
                            std::copy(row + conv_dim, row + conv_dim + d_inner, z_ref.data() + size_t(r) * size_t(d_inner));
                            std::copy(row + conv_dim + d_inner, row + conv_dim + d_inner + heads, b_ref.data() + size_t(r) * size_t(heads));
                            std::copy(row + conv_dim + d_inner + heads, row + conv_dim + d_inner + 2 * heads, a_ref.data() + size_t(r) * size_t(heads));
                        }
                        auto cs_ref = cs0;
                        auto st_ref = st0;
                        std::vector<float> out_ref;
                        cpu_conv4_gdn_sigmoid_ref(packed, stride, cs_ref, cw, a_ref, b_ref, heads,
                                                  dt, dec, st_ref, z_ref, d_inner, norm, out_ref,
                                                  dim, heads, keys, rows, 1e-5f);

                        Buffer dpack(packed), dcw(cw), ddt(dt), ddec(dec), dnorm(norm);
                        Buffer dcs_f32(cs0), dst_f32(st0), dout_f32(size_t(rows) * size_t(d_inner) * 4);
                        Buffer dcs_f16(cs0), dst_f16(st0), dout_f16(size_t(rows) * size_t(d_inner) * 2);
                        const bool ok1 = p::gdn_conv4_step_sigmoid_strided_try(
                            dpack.as(), stride, dcs_f32.as(), dcw.as(),
                            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                            ddt.as(), ddec.as(), dst_f32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                            dout_f32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                        const bool ok2 = p::gdn_conv4_step_sigmoid_strided_try(
                            dpack.as(), stride, dcs_f16.as(), dcw.as(),
                            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                            ddt.as(), ddec.as(), dst_f16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                            nullptr, dout_f16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        if (!ok1 || !ok2) {
                            std::printf("gdn_conv4 FP64 test h=%d k=%d r=%d returned false\n", heads, keys, rows);
                            ++bad;
                        }
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(dcs_f32.read(cs_ref.size()), cs_ref, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(dout_f32.read(out_ref.size()), out_ref, lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(dst_f32.read(st_ref.size()), st_ref, lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                        bad += compare(unpack_f16(dout_f16.read<uint16_t>(out_ref.size())), out_ref, lbl, 5e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                        bad += compare(dst_f16.read(st_ref.size()), st_ref, lbl, 3e-3f);
                    }
                }

                // 3. Full-scale GPU parity: fused gdn_conv4_step_sigmoid_strided_try vs unfused
                //    conv4_silu_strided + gdn_step_sigmoid_strided (both MPP=1 and legacy FP32 MPP=0).
                //    Covers rows = {64, 65, 128, 130, 512, 1024}, (heads=32, keys=16) and (heads=16, keys=16),
                //    strided and unstrided layouts, FP32 and direct FP16 outputs, non-zero initial states.
                struct ShapeCfg { int heads, keys; };
                for (ShapeCfg cfg : {ShapeCfg{32, 16}, ShapeCfg{16, 16}}) {
                    const int dim = 128, heads = cfg.heads, keys = cfg.keys;
                    const int conv_dim = (2 * keys + heads) * dim;
                    const int d_inner = heads * dim;
                    const size_t cs_n = size_t(conv_dim) * 3;
                    const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

                    auto cw = values(size_t(conv_dim) * 4, 0.3f);
                    auto cs0 = values(cs_n, 0.2f);
                    auto dt = values(size_t(heads), 0.1f);
                    auto dec = values(size_t(heads), 0.12f);
                    for (auto& v : dec) v = -0.4f - std::abs(v);
                    auto st0 = values(st_n, 0.03f);
                    auto norm = values(size_t(dim), 0.1f);
                    for (auto& v : norm) v += 1.0f;
                    Buffer dcw(cw), ddt(dt), ddec(dec), dnorm(norm);

                    for (int rows : {64, 65, 128, 130, 512, 1024}) {
                        const bool unstrided = (rows == 130 && heads == 16);
                        const int x_stride = unstrided ? 0 : (conv_dim + d_inner + 2 * heads);
                        const int z_stride = unstrided ? 0 : x_stride;
                        const int ab_stride = unstrided ? 0 : x_stride;
                        const size_t out_n = size_t(rows) * size_t(d_inner);
                        const size_t qkv_n = size_t(rows) * size_t(conv_dim);

                        const size_t pack_n = unstrided ? qkv_n : (size_t(rows) * size_t(x_stride));
                        auto pack = values(pack_n, 0.7f);
                        auto z_sep = unstrided ? values(out_n, 0.8f) : std::vector<float>();
                        auto a_sep = unstrided ? values(size_t(rows) * size_t(heads), 0.35f) : std::vector<float>();
                        auto b_sep = unstrided ? values(size_t(rows) * size_t(heads), 0.25f) : std::vector<float>();

                        Buffer dpack(pack);
                        Buffer dz_sep(unstrided ? z_sep : std::vector<float>(1, 0.0f));
                        Buffer da_sep(unstrided ? a_sep : std::vector<float>(1, 0.0f));
                        Buffer db_sep(unstrided ? b_sep : std::vector<float>(1, 0.0f));

                        const float* proj_p = dpack.as();
                        const float* z_p = unstrided ? dz_sep.as() : (dpack.as() + conv_dim);
                        float* beta_p = unstrided ? db_sep.as() : (dpack.as() + conv_dim + d_inner);
                        float* alpha_p = unstrided ? da_sep.as() : (dpack.as() + conv_dim + d_inner + heads);

                        // (a) Fused MPP=1 (FP32 and direct FP16 outputs).
                        env.set("1");
                        Buffer dcs_f32(cs0), dst_f32(st0), dout_f32(out_n * 4);
                        Buffer dcs_f16(cs0), dst_f16(st0), douth_f16(out_n * 2);
                        const bool ok_f32 = p::gdn_conv4_step_sigmoid_strided_try(
                            proj_p, x_stride, dcs_f32.as(), dcw.as(), alpha_p, beta_p, ab_stride,
                            ddt.as(), ddec.as(), dst_f32.as(), z_p, z_stride, dnorm.as(),
                            dout_f32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                        const bool ok_f16 = p::gdn_conv4_step_sigmoid_strided_try(
                            proj_p, x_stride, dcs_f16.as(), dcw.as(), alpha_p, beta_p, ab_stride,
                            ddt.as(), ddec.as(), dst_f16.as(), z_p, z_stride, dnorm.as(),
                            nullptr, douth_f16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        if (!ok_f32 || !ok_f16) {
                            std::printf("gdn_conv4_step_sigmoid_strided_try h=%d k=%d r=%d returned false\n", heads, keys, rows);
                            ++bad;
                        }
                        const auto got_cs = dcs_f32.read(cs_n);
                        const auto got_cs16 = dcs_f16.read(cs_n);
                        const auto got_out32 = dout_f32.read(out_n);
                        const auto got_st32 = dst_f32.read(st_n);
                        const auto got_out16 = unpack_f16(douth_f16.read<uint16_t>(out_n));
                        const auto got_st16 = dst_f16.read(st_n);

                        // Verify input buffers were never modified by fused MPP path.
                        char lbl[144];
                        if (!unstrided) {
                            std::snprintf(lbl, sizeof(lbl), "gdn_conv4 h=%d k=%d r=%d input untouched", heads, keys, rows);
                            bad += compare_f32_exact(dpack.read(pack_n), pack, lbl);
                        }

                        // (b) Unfused MPP=1 reference: conv4_silu_strided + gdn_step_sigmoid_strided.
                        Buffer dqkv_tmp(qkv_n * 4), dcs_umpp(cs0), dst_umpp(st0), dout_umpp(out_n * 4);
                        Buffer douth_umpp(out_n * 2), dcs_umpp16(cs0), dst_umpp16(st0);
                        p::conv4_silu_strided(proj_p, x_stride, dcs_umpp.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_p, beta_p, ab_stride, ddt.as(), ddec.as(),
                                                    dst_umpp.as(), z_p, z_stride, dnorm.as(), dout_umpp.as(), nullptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        p::conv4_silu_strided(proj_p, x_stride, dcs_umpp16.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_p, beta_p, ab_stride, ddt.as(), ddec.as(),
                                                    dst_umpp16.as(), z_p, z_stride, dnorm.as(), dout_umpp.as(), douth_umpp.ptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));

                        const auto ref_cs_umpp = dcs_umpp.read(cs_n);
                        const auto ref_out32_umpp = dout_umpp.read(out_n);
                        const auto ref_st32_umpp = dst_umpp.read(st_n);
                        const auto ref_out16_umpp = unpack_f16(douth_umpp.read<uint16_t>(out_n));

                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs, ref_cs_umpp, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4(f16) vs unfused(MPP=1) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs16, ref_cs_umpp, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(got_out32, ref_out32_umpp, lbl, 1e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(got_st32, ref_st32_umpp, lbl, 1e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f16 out", heads, keys, rows);
                        bad += compare(got_out16, ref_out16_umpp, lbl, 2e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4(f16) vs unfused(MPP=1) h=%d k=%d r=%d state", heads, keys, rows);
                        bad += compare_f32_exact(got_st16, got_st32, lbl);

                        // (c) Unfused Legacy FP32 reference (STRATA_METAL_GDN_MPP=0): verifies both 4A and 4B!
                        // Note: legacy poly_gdn_gates overwrites alpha/beta in place, so use a fresh copy.
                        env.set("0");
                        Buffer dpack_leg(pack);
                        Buffer dz_leg(unstrided ? z_sep : std::vector<float>(1, 0.0f));
                        Buffer da_leg(unstrided ? a_sep : std::vector<float>(1, 0.0f));
                        Buffer db_leg(unstrided ? b_sep : std::vector<float>(1, 0.0f));
                        Buffer dcs_leg(cs0), dst_leg(st0), dout_leg(out_n * 4);
                        const float* proj_l = dpack_leg.as();
                        const float* z_l = unstrided ? dz_leg.as() : (dpack_leg.as() + conv_dim);
                        float* beta_l = unstrided ? db_leg.as() : (dpack_leg.as() + conv_dim + d_inner);
                        float* alpha_l = unstrided ? da_leg.as() : (dpack_leg.as() + conv_dim + d_inner + heads);
                        p::conv4_silu_strided(proj_l, x_stride, dcs_leg.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_l, beta_l, ab_stride, ddt.as(), ddec.as(),
                                                    dst_leg.as(), z_l, z_stride, dnorm.as(), dout_leg.as(), nullptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        env.set("1");

                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs, dcs_leg.read(cs_n), lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(got_out32, dout_leg.read(out_n), lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(got_st32, dst_leg.read(st_n), lbl, 3e-3f);
                    }
                }

                // 4. Qwen4 shape microbenchmark:
                //    rows=1024, heads=32, keys=16, dim=128, x_stride=12352, z_stride=12352, ab_stride=12352.
                {
                    const int dim = 128, heads = 32, keys = 16, rows = 1024;
                    const int conv_dim = (2 * keys + heads) * dim;  // 8192
                    const int d_inner = heads * dim;                 // 4096
                    const int stride = conv_dim + d_inner + 2 * heads;  // 12352
                    const size_t out_n = size_t(rows) * size_t(d_inner);
                    const size_t qkv_n = size_t(rows) * size_t(conv_dim);
                    const size_t cs_n = size_t(conv_dim) * 3;
                    const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

                    auto pack = values(size_t(rows) * size_t(stride), 0.7f);
                    auto cw = values(size_t(conv_dim) * 4, 0.3f);
                    auto cs0 = values(cs_n, 0.2f);
                    auto dt = values(size_t(heads), 0.1f);
                    auto dec = values(size_t(heads), 0.12f);
                    for (auto& v : dec) v = -0.4f - std::abs(v);
                    auto st0 = values(st_n, 0.03f);
                    auto norm = values(size_t(dim), 0.1f);
                    for (auto& v : norm) v += 1.0f;

                    Buffer dpack(pack), dcw(cw), dcs(cs0), ddt(dt), ddec(dec), dst(st0), dnorm(norm);
                    Buffer dqkv(qkv_n * 4), dout(out_n * 4), douth(out_n * 2);
                    const float* proj_p = dpack.as();
                    const float* z_p = dpack.as() + conv_dim;
                    float* beta_p = dpack.as() + conv_dim + d_inner;
                    float* alpha_p = dpack.as() + conv_dim + d_inner + heads;

                    const int warmup = 5, iters = 20;
                    auto time_fn = [&](auto&& fn) -> double {
                        for (int i = 0; i < warmup; ++i) fn();
                        ck(g::stream_synchronize(stream));
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < iters; ++i) fn();
                        ck(g::stream_synchronize(stream));
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
                    };

                    env.set("1");
                    const double ms_unfused_mpp = time_fn([&] {
                        p::conv4_silu_strided(proj_p, stride, dcs.as(), dcw.as(), dqkv.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv.as(), alpha_p, beta_p, stride, ddt.as(), ddec.as(),
                                                    dst.as(), z_p, stride, dnorm.as(), dout.as(), douth.ptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                    });
                    const double ms_fused_mpp = time_fn([&] {
                        p::gdn_conv4_step_sigmoid_strided_try(proj_p, stride, dcs.as(), dcw.as(),
                                                              alpha_p, beta_p, stride, ddt.as(), ddec.as(),
                                                              dst.as(), z_p, stride, dnorm.as(),
                                                              dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    });

                    // Time unfused legacy (MPP=0) on a separate copy since poly_gdn_gates mutates alpha/beta.
                    env.set("0");
                    Buffer dpack_leg(pack);
                    const double ms_unfused_leg = time_fn([&] {
                        p::conv4_silu_strided(dpack_leg.as(), stride, dcs.as(), dcw.as(), dqkv.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv.as(), dpack_leg.as() + conv_dim + d_inner + heads,
                                                    dpack_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                                                    dst.as(), dpack_leg.as() + conv_dim, stride, dnorm.as(),
                                                    dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    });
                    env.set("1");

                    std::printf("\n--- Qwen4 GDN Prefill Microbench (rows=%d, heads=%d, keys=%d, dim=%d, stride=%d) ---\n",
                                rows, heads, keys, dim, stride);
                    std::printf("  unfused legacy (MPP=0): %.3f ms/call\n", ms_unfused_leg);
                    std::printf("  unfused MPP    (MPP=1): %.3f ms/call (%.2fx vs legacy)\n",
                                ms_unfused_mpp, ms_unfused_leg / ms_unfused_mpp);
                    std::printf("  fused MPP      (MPP=1): %.3f ms/call (%.2fx vs unfused MPP, %.2fx vs legacy)\n",
                                ms_fused_mpp, ms_unfused_mpp / ms_fused_mpp, ms_unfused_leg / ms_fused_mpp);
                }
            } else {
                std::printf("gdn_conv4_step_sigmoid_strided_try: Metal 4 GDN MPP unavailable on this OS/GPU, skipping MPP tests\n");
            }
        }
        g::metal::set_optimize(prev_opt);
    }
    ck(g::stream_destroy(stream));return bad?1:0;
}
