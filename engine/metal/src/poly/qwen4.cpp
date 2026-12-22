// metal/src/poly/qwen4.cpp - Native Metal host launchers for Qwen4 (qwen4_kernels.hpp, qwen4.metal).
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 128;

struct Q4Args {
    const void* p[15]{};
    int64_t pos = 0;
    int64_t turn0 = 0;
    uint64_t stride = 0;
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[12]{};
    uint32_t snaps = 0;
    float f[4]{};
    int pad = 0;
};
static_assert(sizeof(Q4Args) == 232);

struct Q4GdnSeqsArgs {
    const void* p[10]{};
    const void* state[16]{};
    const void* snap[16]{};
    uint64_t stride = 0;
    int first[16]{};
    int rows[16]{};
    int s_dim = 0;
    int v_heads = 0;
    int k_heads = 0;
    int total_rows = 0;
    int n_seqs = 0;
    int conv_dim = 0;
    float eps = 0.0f;
    int snap_fmt = 0;
};
static_assert(sizeof(Q4GdnSeqsArgs) == 504);

inline uint32_t grid_div(size_t n, uint32_t per) {
    return uint32_t((n + size_t(per) - 1) / size_t(per));
}

inline size_t q8_bytes(int cols, int rows) {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

const std::string& qwen4_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_QWEN4_SOURCE);
    return src;
}

const std::string& qsa_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_QWEN4_SOURCE);
            p.replace_filename("qsa_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}

bool qsa_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_32x64", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_16x32", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_32x64_f16", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_16x32_f16", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_k", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_64x64_f16k", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_q", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_q8", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_f16", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_nvfp4", err) != nullptr;
    }();
    return ok;
}

struct QsaMppStore {
    explicit QsaMppStore(size_t max_bytes) : max_bytes_(max_bytes) {}
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    size_t max_bytes_;
    std::vector<void*> retired;
    ~QsaMppStore() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        if (need == 0 || need > max_bytes_) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (buf && bytes >= need) return buf;
        size_t alloc_bytes = size_t(64u) << 10;
        while (alloc_bytes < need && alloc_bytes < max_bytes_) alloc_bytes <<= 1;
        if (alloc_bytes > max_bytes_) alloc_bytes = max_bytes_;
        void* next = nullptr;
        if (gpu::malloc_device_raw(&next, alloc_bytes) != gpu::kSuccess) {
            (void) gpu::get_last_error();
            return nullptr;
        }
        if (buf) retired.push_back(buf);
        buf = next;
        bytes = alloc_bytes;
        return buf;
    }
};
QsaMppStore& qsa_mpp_store() {
    static QsaMppStore s(size_t(32u) << 20);
    return s;
}

QsaMppStore& qsa_mpp_k_store() {
    static QsaMppStore s(size_t(64u) << 20);
    return s;
}

bool qsa_mpp_enabled() {
    const char* v = std::getenv("STRATA_METAL_QSA_MPP");
    if (v && *v) return std::string_view(v) != "0";
    return metal_detail::hw_topo().is_apple10;
}

void prewarm_qsa_mpp_impl() {
    if (gpu::metal::optimize() && qsa_mpp_enabled()) (void) qsa_mpp_ready();
}

template <class Args>
void run_qsa_mpp(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
                 gpu::metal::Resources res) {
    metal_detail::dispatch("poly_qsa_mpp", qsa_mpp_source(), name, a, stream, groups, threads, res);
}

const std::string& gr_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_QWEN4_SOURCE);
            p.replace_filename("gr_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}

bool gr_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = gr_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return gpu::metal::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_pack_lo", err) != nullptr &&
               gpu::metal::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_up_mean_mpp_f16", err) != nullptr &&
               gpu::metal::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_up_mean_mpp_bf16", err) != nullptr;
    }();
    return ok;
}

struct GrMppStore {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~GrMppStore() {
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
        }
        return buf;
    }
};
GrMppStore& gr_mpp_store() {
    static GrMppStore s;
    return s;
}

bool gr_up_mpp_enabled() noexcept {
    const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_FUSED");
    if (env >= 0) return env != 0;
    return q4_metal_gr_fused_enabled();
}

void prewarm_gr_mpp_impl() {
    if (gpu::metal::optimize() && gr_up_mpp_enabled() && metal_detail::hw_topo().is_apple10) (void) gr_mpp_ready();
}

template <class Args>
void run_gr_mpp(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
                gpu::metal::Resources res) {
    metal_detail::dispatch("poly_gr_mpp", gr_mpp_source(), name, a, stream, groups, threads, res);
}

template <class Args>
void run(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
         gpu::metal::Resources res, size_t tg_bytes = 0) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qwen4", qwen4_source(), name, a, stream, groups, threads, res, tg_bytes);
}

std::atomic<bool> g_qsa_nvfp4_tc{true};

void q4_kv_store_nvfp4_impl(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                            int n_kv, int head_dim, int64_t pos, const long long* at, int rows, int ring,
                            void* stream) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !k || !k_nvfp4)
        throw std::invalid_argument("q4_kv_store_nvfp4: invalid geometry or null K buffers");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = size_t(row_off) * size_t(n_kv) * size_t(head_dim);
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const uint32_t planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const uint32_t bdim = uint32_t((head_dim + 31) & ~31);

    Q4Args a;
    a.p[0] = k;
    a.p[1] = (planes == 2u) ? v : nullptr;
    a.p[2] = k_nvfp4;
    a.p[3] = (planes == 2u) ? v_nvfp4 : nullptr;
    a.p[4] = at;
    a.pos = pos;
    a.n[0] = n_kv;
    a.n[1] = head_dim;
    a.n[2] = row_off;
    a.n[3] = ring;

    const size_t in_plane_b = 4ULL * size_t(rows) * size_t(n_kv) * size_t(head_dim);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t out_b = uint64_t(planes) * uint64_t(rows) * uint64_t(kv_nvfp4_bytes_per_row(n_kv, head_dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, uint64_t(planes) * uint64_t(in_plane_b) + out_b, 0ULL});
    }

    const void* refs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nr = 0;
    refs[nr] = k;       modes[nr] = gpu::metal::Access::R; sizes[nr++] = in_plane_b;
    refs[nr] = k_nvfp4; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
    if (planes == 2u) {
        refs[nr] = v;       modes[nr] = gpu::metal::Access::R; sizes[nr++] = in_plane_b;
        refs[nr] = v_nvfp4; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
    }
    if (at != nullptr) {
        refs[nr] = at;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = 8ULL;
    }
    run("q4_kv_store_nvfp4_kernel", a, stream, {uint32_t(rows), uint32_t(n_kv), planes}, bdim,
        {refs, nr, true, nullptr, modes, sizes});
}

}  // namespace

// ---- 1. Fused Gated Residual Kernels ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const void* refs[4] = {r, w_norm, xn, xq};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[4] = {4ULL * hc_rows * size_t(n_embd), 4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd), xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 8ULL * hc_rows * uint64_t(n_embd) + 4ULL * uint64_t(hc) * uint64_t(n_embd) +
                           (xq ? uint64_t(sizes[3]) : 0ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 4ULL * hc_rows * uint64_t(n_embd)});
    }
    const bool aligned16 = ((uintptr_t(r) | uintptr_t(w_norm) | uintptr_t(xn)) & 15u) == 0u;
    const bool aligned_q = !xq || ((uintptr_t(xq) & 3u) == 0u);
    if (n_embd > 0 && (n_embd & 3) == 0 && aligned16 && aligned_q) {
        run(xq ? "q4_gr_norm_vec4_0_1" : "q4_gr_norm_vec4_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
            {refs, xq ? 4u : 3u, true, nullptr, modes, sizes});
        return;
    }
    run(xq ? "q4_gr_norm_0_1" : "q4_gr_norm_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {refs, xq ? 4u : 3u, true, nullptr, modes, sizes});
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = inject;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[3] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[3] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc)};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    8ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) + sizes[1],
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd)});
    }
    run("q4_gr_write_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = prev_inject;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[6] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[6] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * hc_rows,
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd),
                             xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    12ULL * hc_rows * uint64_t(n_embd) + sizes[1] + sizes[3] + sizes[5],
                                    6ULL * hc_rows * uint64_t(n_embd)});
    }
    const bool aligned16 = ((uintptr_t(r) | uintptr_t(block_out) | uintptr_t(w_norm) | uintptr_t(xn)) & 15u) == 0u;
    const bool aligned_q = !xq || ((uintptr_t(xq) & 3u) == 0u);
    if (n_embd > 0 && (n_embd & 3) == 0 && aligned16 && aligned_q) {
        run(xq ? "q4_gr_norm_vec4_1_1" : "q4_gr_norm_vec4_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
            {a.p, xq ? 6u : 5u, true, nullptr, modes, sizes});
        return;
    }
    run(xq ? "q4_gr_norm_1_1" : "q4_gr_norm_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {a.p, xq ? 6u : 5u, true, nullptr, modes, sizes});
}

size_t mmq_halves_at(int64_t, int64_t) { return 0; }

void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0) return;
    const bool no_xn = (inv != nullptr);
    Q4Args a;
    a.p[0] = r;
    a.p[3] = w_norm;
    a.p[4] = no_xn ? nullptr : xn;
    a.p[5] = mq;
    a.p[6] = inv;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const size_t hc_rows = size_t(rows) * size_t(hc);
    const void* refs[5] = {r, w_norm, no_xn ? nullptr : xn, mq, inv};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(hc) * size_t(n_embd),
                             no_xn ? 0ULL : 4ULL * hc_rows * size_t(n_embd),
                             2ULL * hc_rows * size_t(n_embd),
                             no_xn ? 4ULL * hc_rows : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4],
                                    5ULL * hc_rows * uint64_t(n_embd)});
    }
    run(no_xn ? "q4_gr_norm_half_vec4_0_1" : "q4_gr_norm_half_vec4_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {refs, 5u, true, nullptr, modes, sizes});
}

void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0) return;
    const bool no_xn = (inv != nullptr);
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = prev_inject;
    a.p[3] = w_norm;
    a.p[4] = no_xn ? nullptr : xn;
    a.p[5] = mq;
    a.p[6] = inv;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const size_t hc_rows = size_t(rows) * size_t(hc);
    const gpu::metal::Access modes[7] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
    const size_t sizes[7] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * hc_rows,
                             4ULL * size_t(hc) * size_t(n_embd),
                             no_xn ? 0ULL : 4ULL * hc_rows * size_t(n_embd),
                             2ULL * hc_rows * size_t(n_embd),
                             no_xn ? 4ULL * hc_rows : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    8ULL * hc_rows * uint64_t(n_embd) + sizes[1] + sizes[3] + sizes[4] + sizes[5] + sizes[6],
                                    6ULL * hc_rows * uint64_t(n_embd)});
    }
    run(no_xn ? "q4_gr_norm_half_vec4_1_1" : "q4_gr_norm_half_vec4_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {a.p, 7u, true, nullptr, modes, sizes});
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[0] = lo_inj;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.p[3] = inject;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc_lr + hc),
                             4ULL * size_t(rows) * size_t(hc_lr),
                             lo_xq ? q8_bytes(hc_lr, rows) : 0ULL,
                             inject ? 4ULL * size_t(rows) * size_t(hc) : 0ULL};
    run(lo_xq ? "q4_gr_silu_1_1" : "q4_gr_silu_1_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {a.p, 4, true, nullptr, modes, sizes});
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const void* refs[2] = {lo, lo_xq};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sizes[2] = {4ULL * size_t(rows) * size_t(hc_lr), lo_xq ? q8_bytes(hc_lr, rows) : 0ULL};
    run(lo_xq ? "q4_gr_silu_0_1" : "q4_gr_silu_0_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {refs, lo_xq ? 2u : 1u, true, nullptr, modes, sizes});
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = xn;
    a.p[1] = gate;
    a.p[2] = mixed;
    a.p[3] = mixed_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             mixed_xq ? q8_bytes(n_embd, rows) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + sizes[1] + sizes[2] + sizes[3];
        const uint64_t fl = (3ULL * uint64_t(hc) + 1ULL) * uint64_t(rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, fl});
    }
    const bool aligned16 = ((uintptr_t(xn) | uintptr_t(gate) | uintptr_t(mixed)) & 15u) == 0u;
    const bool aligned_q = !mixed_xq || ((uintptr_t(mixed_xq) & 3u) == 0u);
    if ((n_embd & 3) == 0 && aligned16 && aligned_q) {
        const uint32_t n_embd4 = uint32_t(n_embd >> 2);
        const uint32_t threads = (n_embd4 <= 64u) ? 64u : ((n_embd4 <= 128u) ? 128u : 256u);
        const char* name = mixed_xq ? (hc == 4 ? "q4_gr_gate_mean_vec4_1_4" : "q4_gr_gate_mean_vec4_1_0")
                                    : (hc == 4 ? "q4_gr_gate_mean_vec4_0_4" : "q4_gr_gate_mean_vec4_0_0");
        run(name, a, stream, {grid_div(size_t(n_embd4), threads), uint32_t(rows), 1}, threads,
            {a.p, mixed_xq ? 4u : 3u, true, nullptr, modes, sizes});
        return;
    }
    const char* name = mixed_xq ? (hc == 4 ? "q4_gr_gate_mean_1_4" : "q4_gr_gate_mean_1_0")
                                : (hc == 4 ? "q4_gr_gate_mean_0_4" : "q4_gr_gate_mean_0_0");
    run(name, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, mixed_xq ? 4u : 3u, true, nullptr, modes, sizes});
}

void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (hc != 4 || (n_embd & 3) != 0)
        throw std::invalid_argument("q4_gr_gate_mean_r: requires hc == 4 and n_embd % 4 == 0");
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_r: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[1] = inv;
    a.p[2] = w_norm;
    a.p[3] = gate;
    a.p[4] = mixed;
    a.p[5] = mixed_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[6] = {4ULL * size_t(rows) * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * 4ULL,
                             4ULL * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             mixed_xq ? q8_bytes(n_embd, rows) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4] + sizes[5];
        const uint64_t fl = (5ULL * 4ULL + 1ULL) * uint64_t(rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, fl});
    }
    const uint32_t n_embd4 = uint32_t(n_embd >> 2);
    const uint32_t threads = (n_embd4 <= 64u) ? 64u : ((n_embd4 <= 128u) ? 128u : 256u);
    run(mixed_xq ? "q4_gr_gate_mean_r_vec4_1" : "q4_gr_gate_mean_r_vec4_0", a, stream,
        {grid_div(size_t(n_embd4), threads), uint32_t(rows), 1}, threads,
        {a.p, mixed_xq ? 6u : 5u, true, nullptr, modes, sizes});
}

bool q4_gr_up_mean_mpp_try(int w_type, const void* w_up, const float* gr_lo,
                           const float* r, const float* gr_inv, const float* w_norm,
                           float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (!gpu::metal::optimize() || !gr_up_mpp_enabled() || !metal_detail::hw_topo().is_apple10 || !gr_mpp_ready())
        return false;
    if (hc != 4 || hc_lr != 256 || rows < 32 || n_embd <= 0 || (n_embd % 64) != 0)
        return false;
    if (!w_up || !gr_lo || !r || !gr_inv || !w_norm || !out_mixed)
        return false;
    if (out_mixed == r || out_mixed == gr_lo || out_mixed == gr_inv || out_mixed == w_norm)
        return false;
    if (((uintptr_t(gr_lo)) & 15u) != 0u)
        return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream)))
        return false;

    const bool is_bf16 = (w_type == 30);
    const void* w_dev = is_bf16
                            ? w_up
                            : metal_detail::dq_to_half_cached(w_up, w_type,
                                                              int64_t(hc) * int64_t(n_embd),
                                                              int64_t(hc_lr), stream);
    if (!w_dev) return false;

    const int rows_pad64 = (rows + 63) & ~63;
    const size_t lo_f_b = 4ULL * size_t(rows) * 256ULL;
    const size_t lo_h_b = 2ULL * size_t(rows_pad64) * 256ULL;
    void* gr_lo_h = gr_mpp_store().ensure(lo_h_b);
    if (!gr_lo_h) return false;

    {
        Q4Args ap;
        ap.p[0] = gr_lo;
        ap.p[1] = gr_lo_h;
        ap.n[1] = rows;
        ap.n[2] = rows_pad64;
        const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_p[2] = {lo_f_b, lo_h_b};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(lo_f_b + lo_h_b), 0ULL});
        }
        run_gr_mpp("q4_gr_pack_lo", ap, stream, {grid_div(size_t(rows_pad64), 4u), 1u, 1u}, 256u,
                   {ap.p, 2u, true, nullptr, modes_p, sizes_p});
    }

    {
        Q4Args a;
        a.p[0] = gr_lo_h;
        a.p[1] = w_dev;
        a.p[2] = r;
        a.p[3] = gr_inv;
        a.p[4] = w_norm;
        a.p[5] = out_mixed;
        a.n[0] = n_embd;
        a.n[1] = rows;
        a.n[2] = rows_pad64;

        const size_t w_b = 2ULL * 4ULL * size_t(n_embd) * 256ULL;
        const size_t r_b = 4ULL * size_t(rows) * 4ULL * size_t(n_embd);
        const size_t inv_b = 4ULL * size_t(rows) * 4ULL;
        const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const gpu::metal::Access modes[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[6] = {lo_h_b, w_b, r_b, inv_b, wn_b, out_b};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(r_b + w_b + lo_h_b + inv_b + wn_b + out_b);
            const uint64_t flops = 2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd) * 256ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
        }
        run_gr_mpp(is_bf16 ? "q4_gr_up_mean_mpp_bf16" : "q4_gr_up_mean_mpp_f16", a, stream,
                   {uint32_t(n_embd / 64), uint32_t((rows + 63) / 64), 1u}, 256u,
                   {a.p, 6u, true, nullptr, modes, sizes});
    }
    return true;
}

// ---- 2. PLE N-gram Engram (blk.1) ----

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = ple_k;
    a.p[1] = ple_v;
    a.p[2] = hidden;
    a.p[3] = w_norm_key;
    a.p[4] = w_norm_query;
    a.p[5] = w_norm_conv;
    a.p[6] = gated;
    a.p[7] = conv_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t full = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t w_sz = 4ULL * size_t(hc) * size_t(n_embd);
    const size_t sizes[8] = {full, 4ULL * size_t(rows) * size_t(n_embd), full, w_sz, w_sz, w_sz, full, full};
    run("q4_ple_gate_norm_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 8, true, nullptr, modes, sizes});
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    Q4Args a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = hist;
    a.p[4] = hidden;
    a.p[5] = snap;
    a.p[14] = ovf;
    a.stride = stride;
    a.n[0] = channels;
    a.n[1] = conv_k;
    a.n[2] = dil;
    a.n[3] = rows;
    a.n[5] = snap_fmt;
    a.snaps = snaps;

    const size_t ch_rows = 4ULL * size_t(rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    const size_t w_b = 4ULL * size_t(channels) * size_t(conv_k);
    if (rows >= 32 && (!snap || !snaps)) {
        const gpu::metal::Access m1[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s1[5] = {ch_rows, ch_rows, w_b, hist_b, ch_rows};
        run("q4_ple_conv_res_batch_kernel", a, stream, {grid_div(size_t(channels), 256), uint32_t(rows), 1}, 256,
            {a.p, 5, true, nullptr, m1, s1});
        Q4Args ah = a;
        ah.n[1] = hlen;
        const void* r2[2] = {conv_in, hist};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {ch_rows, hist_b};
        run("q4_ple_hist_update_kernel", ah, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {r2, 2, true, nullptr, m2, s2});
    } else {
        const void* r[7] = {conv_in, gated, w_conv, hist, hidden, snap, ovf};
        const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::RW, gpu::metal::Access::W,
                                         gpu::metal::Access::RW};
        const size_t sz[7] = {ch_rows, ch_rows, w_b, hist_b, ch_rows, 0ULL, ovf ? 4ULL : 0ULL};
        run("q4_ple_conv_res_kernel", a, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {r, ovf ? 7u : (snap ? 6u : 5u), true, nullptr, m, sz});
    }
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = size_t(seqs.first[k]) * size_t(channels);
        q4_ple_conv_res(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                        channels, conv_k, dil, seqs.rows[k], stream, seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u,
                        seqs.snap_fmt, seqs.snap_ovf);
    }
}

// ---- 3. QSA Indexer & Sparse GQA Attention ----

namespace {

void q4_idx_store_pool_impl(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
                            bool pool_f16, int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                            int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                            const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    Q4Args a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = idx_raw_ring;
    a.p[3] = idx_pool;
    a.p[4] = at;
    a.p[5] = block_axes;
    a.pos = pos;
    a.turn0 = turn0;
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = sections;
    a.n[4] = rows;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t norm_b = 4ULL * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    const size_t at_b = at ? 16ULL : 0ULL;
    const size_t ax_b = block_axes ? 12ULL * size_t(rows) : 0ULL;

    if (rows <= kIdxRawRing - idx_block) {
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW,
                                             gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[6] = {kraw_b, norm_b, ring_b, 0ULL, at_b, ax_b};
        run(pool_f16 ? "q4_idx_store_pool_small_f16_kernel" : "q4_idx_store_pool_small_kernel", a, stream,
            {uint32_t(rows), 1, 1}, uint32_t(idx_dim), {a.p, 6, true, nullptr, modes, sizes});
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        const gpu::metal::Access m1[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t s1[6] = {kraw_b, norm_b, ring_b, 0ULL, 0ULL, ax_b};
        run(pool_f16 ? "q4_idx_pool_only_f16_kernel" : "q4_idx_pool_only_kernel", a, stream,
            {uint32_t(rows), 1, 1}, uint32_t(idx_dim), {a.p, 6, true, nullptr, m1, s1});
        const void* r2[2] = {idx_kraw, idx_raw_ring};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {kraw_b, ring_b};
        run("q4_idx_save_tail_kernel", a, stream, {1, 1, 1}, uint32_t(idx_dim), {r2, 2, true, nullptr, m2, s2});
    }
}

struct Q4IdxSeqsArgs {
    const void* p[4]{};
    void* raw_ring[32]{};
    void* pool[32]{};
    uint8_t seq_first[32]{};
    int idx_dim = 0, idx_block = 0, n_rot = 0, sections = 0, rows = 0, pad0 = 0;
    float theta_scale = 0.0f, eps = 0.0f;
};
static_assert(sizeof(Q4IdxSeqsArgs) == 608);

struct Q4QsaScoreSeqsArgs {
    const void* p[4]{};
    const void* pool[32]{};
    int score_stride = 0, max_blocks = 0, idx_heads = 0, idx_dim = 0, idx_block = 0, rows = 0, bpw = 1, pad = 0;
};
static_assert(sizeof(Q4QsaScoreSeqsArgs) == 320);

void q4_idx_store_pool_seqs_impl(const float* idx_kraw, const float* w_k_norm, float* const* raw_rings,
                                 void* const* pools, bool pool_f16, const long long* at, int idx_dim, int idx_block,
                                 int n_rot, float theta_scale, int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    if (!at) throw std::invalid_argument("q4_idx_store_pool_seqs: requires device `at`");

    Q4IdxSeqsArgs a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = at;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.n_rot = n_rot;
    a.sections = sections;
    a.rows = rows;
    a.theta_scale = theta_scale;
    a.eps = eps;

    const void* refs[70]{};
    gpu::metal::Access modes[70]{};
    size_t sizes[70]{};
    size_t nr = 0;
    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    refs[nr] = idx_kraw; modes[nr] = gpu::metal::Access::R; sizes[nr++] = kraw_b;
    refs[nr] = w_k_norm; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 4ULL * size_t(idx_dim);
    refs[nr] = at;       modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows);

    uint8_t cur_first = 0;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && raw_rings[r] != raw_rings[r - 1]) cur_first = uint8_t(r);
        a.raw_ring[r] = raw_rings[r];
        a.pool[r] = pools[r];
        a.seq_first[r] = cur_first;
        if (r == int(cur_first)) {
            refs[nr] = raw_rings[r]; modes[nr] = gpu::metal::Access::RW; sizes[nr++] = ring_b;
            refs[nr] = pools[r];     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = 0ULL;
        }
    }
    run(pool_f16 ? "q4_idx_store_pool_seqs_f16_kernel" : "q4_idx_store_pool_seqs_kernel", a, stream,
        {uint32_t(rows), 1u, 1u}, uint32_t(idx_dim), {refs, nr, true, nullptr, modes, sizes});
}

void q4_qsa_score_seqs_metal_impl(const float* idx_q, const void* const* pools, bool pool_f16, float* score,
                                  int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                  const long long* at, int rows, void* stream) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (rows > Q4MetalKvSeqs::kMax) throw std::invalid_argument("q4_qsa_score_seqs_metal: rows > 32");
    if (!idx_q || !pools || !score || !at) throw std::invalid_argument("q4_qsa_score_seqs_metal: null arg");

    const int bpw = (rows <= 8 && max_blocks >= 512) ? 4 : 1;
    Q4QsaScoreSeqsArgs a;
    a.p[0] = idx_q;
    a.p[1] = score;
    a.p[2] = at;
    a.score_stride = score_stride;
    a.max_blocks = max_blocks;
    a.idx_heads = idx_heads;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.rows = rows;
    a.bpw = bpw;

    const void* refs[36]{};
    gpu::metal::Access modes[36]{};
    size_t sizes[36]{};
    size_t nr = 0;
    const size_t iq_b = 4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim);
    const size_t sc_b = 4ULL * size_t(rows) * size_t(score_stride);
    refs[nr] = idx_q; modes[nr] = gpu::metal::Access::R; sizes[nr++] = iq_b;
    refs[nr] = score; modes[nr] = gpu::metal::Access::W; sizes[nr++] = sc_b;
    refs[nr] = at;    modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows);
    for (int r = 0; r < rows; ++r) {
        a.pool[r] = pools[r];
        if (r == 0 || pools[r] != pools[r - 1]) {
            refs[nr] = pools[r]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t pool_b = (pool_f16 ? 2ULL : 4ULL) * uint64_t(max_blocks) * uint64_t(idx_dim) * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, iq_b + pool_b + sc_b,
                                    2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim)});
    }
    run(pool_f16 ? "q4_qsa_score_seqs_f16_kernel" : "q4_qsa_score_seqs_kernel", a, stream,
        {grid_div(size_t(max_blocks), uint32_t(8 * bpw)), uint32_t(rows), 1u}, 256u,
        {refs, nr, true, nullptr, modes, sizes});
}

void q4_qsa_score_impl(const float* idx_q, const void* idx_pool, bool pool_f16, float* score, int score_stride,
                       int max_blocks, int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    Q4Args a;
    a.p[0] = idx_q;
    a.p[1] = idx_pool;
    a.p[2] = score;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = rows;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim),
                             0ULL,
                             4ULL * size_t(rows) * size_t(score_stride),
                             at ? 8ULL : 0ULL};
    const uint64_t score_fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim);
    auto push_score_hint = [&](uint64_t k_bytes) {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + k_bytes + sizes[2], score_fl});
        }
    };
    const uint64_t k_elem_b = pool_f16 ? 2ULL : 4ULL;
    const bool aligned16 = ((uintptr_t(idx_q) | uintptr_t(idx_pool)) & 15u) == 0u;
    if (gpu::metal::optimize() && rows >= 2 && (rows >= 4 || max_blocks >= 512) && idx_dim == 128 &&
        idx_heads >= 1 && idx_heads <= 16 && idx_block > 0 && aligned16) {
        if (qsa_mpp_enabled() && qsa_mpp_ready()) {
            if (rows >= 32 && max_blocks >= 64) {
                if (pool_f16) {
                    a.p[4] = idx_pool;
                    push_score_hint(2ULL * uint64_t(max_blocks) * 128ULL);
                    const void* rsc[4] = {idx_q, idx_pool, score, at};
                    const gpu::metal::Access msc[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                       gpu::metal::Access::W, gpu::metal::Access::R};
                    const size_t ssc[4] = {sizes[0], 0ULL, sizes[2], at ? 8ULL : 0ULL};
                    run_qsa_mpp("q4_qsa_score_mpp_64x64_f16k", a, stream,
                                {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 64), 1}, 256,
                                {rsc, at ? 4u : 3u, true, nullptr, msc, ssc});
                    return;
                }
                const int blocks_pad64 = (max_blocks + 63) & ~63;
                const size_t kh_b = size_t(blocks_pad64) * 128ULL * 2ULL;
                if (void* kh = qsa_mpp_k_store().ensure(kh_b)) {
                    a.p[4] = kh;
                    a.n[6] = blocks_pad64;

                    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                        const uint64_t pk_b = 4ULL * uint64_t(max_blocks) * 128ULL + uint64_t(kh_b);
                        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, pk_b, 0ULL});
                    }
                    const void* rpk[3] = {idx_pool, kh, at};
                    const gpu::metal::Access mpk[3] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                                       gpu::metal::Access::R};
                    const size_t spk[3] = {0ULL, kh_b, at ? 8ULL : 0ULL};
                    run_qsa_mpp("q4_qsa_pack_k", a, stream, {grid_div(size_t(blocks_pad64), 64), 1, 1}, 256,
                                {rpk, at ? 3u : 2u, true, nullptr, mpk, spk});

                    push_score_hint(uint64_t(kh_b));
                    const void* rsc[5] = {idx_q, idx_pool, score, kh, at};
                    const gpu::metal::Access msc[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                       gpu::metal::Access::W, gpu::metal::Access::R,
                                                       gpu::metal::Access::R};
                    const size_t ssc[5] = {sizes[0], 0ULL, sizes[2], kh_b, at ? 8ULL : 0ULL};
                    run_qsa_mpp("q4_qsa_score_mpp_64x64_f16k", a, stream,
                                {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 64), 1}, 256,
                                {rsc, at ? 5u : 4u, true, nullptr, msc, ssc});
                    return;
                }
            }
            push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
            if (rows > 16) {
                run_qsa_mpp(pool_f16 ? "q4_qsa_score_mpp_32x64_f16" : "q4_qsa_score_mpp_32x64", a, stream,
                            {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 32), 1}, 128,
                            {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
            } else {
                run_qsa_mpp(pool_f16 ? "q4_qsa_score_mpp_16x32_f16" : "q4_qsa_score_mpp_16x32", a, stream,
                            {grid_div(size_t(max_blocks), 32), grid_div(size_t(rows), 16), 1}, 64,
                            {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
            }
            return;
        }
        push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
        run(pool_f16 ? "q4_qsa_score_batch_mma_f16" : "q4_qsa_score_batch_mma", a, stream,
            {grid_div(size_t(max_blocks), 32), grid_div(size_t(rows), 16), 1}, 128,
            {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
        return;
    }
    push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
    const int bpw = (max_blocks >= 512) ? 4 : 1;
    a.n[6] = bpw;
    run(pool_f16 ? "q4_qsa_score_f16_kernel" : "q4_qsa_score_kernel", a, stream,
        {grid_div(size_t(max_blocks), size_t(8 * bpw)), uint32_t(rows), 1}, 256,
        {a.p, 4, true, nullptr, modes, sizes});
}

}  // namespace

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    q4_idx_store_pool_impl(idx_kraw, w_k_norm, idx_raw_ring, idx_pool, false, idx_dim, idx_block, n_rot,
                           theta_scale, sections, pos, turn0, rows, eps, stream, at, block_axes);
}

void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at, const int32_t* block_axes) {
    q4_idx_store_pool_impl(idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, true, idx_dim, idx_block, n_rot,
                           theta_scale, sections, pos, turn0, rows, eps, stream, at, block_axes);
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    void* pools[Q4IdxSeqs::kMax]{};
    const int n = std::min(rows, Q4IdxSeqs::kMax);
    for (int r = 0; r < n; ++r) pools[r] = seqs.pool[r];
    q4_idx_store_pool_seqs_impl(idx_kraw, w_k_norm, seqs.raw_ring, pools, false, at, idx_dim, idx_block, n_rot,
                                theta_scale, sections, rows, eps, stream);
}

void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream) {
    void* pools[Q4IdxSeqsF16::kMax]{};
    const int n = std::min(rows, Q4IdxSeqsF16::kMax);
    for (int r = 0; r < n; ++r) pools[r] = seqs.pool[r];
    q4_idx_store_pool_seqs_impl(idx_kraw, w_k_norm, seqs.raw_ring, pools, true, at, idx_dim, idx_block, n_rot,
                                theta_scale, sections, rows, eps, stream);
}

void q4_qsa_score_seqs_metal(const float* idx_q, const float* const* pools, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                             int rows, void* stream) {
    const void* vpools[Q4MetalKvSeqs::kMax]{};
    if (pools && rows > 0) {
        const int n = std::min(rows, Q4MetalKvSeqs::kMax);
        for (int r = 0; r < n; ++r) vpools[r] = pools[r];
    }
    q4_qsa_score_seqs_metal_impl(idx_q, pools ? vpools : nullptr, false, score, score_stride, max_blocks,
                                 idx_heads, idx_dim, idx_block, at, rows, stream);
}

void q4_qsa_score_seqs_metal_f16(const float* idx_q, const uint16_t* const* pools, float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                                 int rows, void* stream) {
    const void* vpools[Q4MetalKvSeqs::kMax]{};
    if (pools && rows > 0) {
        const int n = std::min(rows, Q4MetalKvSeqs::kMax);
        for (int r = 0; r < n; ++r) vpools[r] = pools[r];
    }
    q4_qsa_score_seqs_metal_impl(idx_q, pools ? vpools : nullptr, true, score, score_stride, max_blocks,
                                 idx_heads, idx_dim, idx_block, at, rows, stream);
}

void q4_qsa_topk_seqs_metal(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                            int top_blocks, int idx_block, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (!score || !sel_ids || !sel_count || !at) throw std::invalid_argument("q4_qsa_topk_seqs_metal: null arg");
    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = 0;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[4] = 1;  // per_row_at: read at[2 * qi]
    a.n[5] = ((uintptr_t(score) & 15u) == 0u) ? 1 : 0;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                             4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows),
                             16ULL * size_t(rows)};
    const char* kname = "q4_qsa_topk_kernel";
    if (gpu::metal::optimize()) {
        if (score_stride <= 4096) {
            kname = (score_stride <= 1024) ? "q4_qsa_topk_small_4" : "q4_qsa_topk_small_16";
        } else if (top_blocks > 0 && top_blocks <= 512 && idx_block > 0) {
            kname = "q4_qsa_topk_large_2pass";
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1] + sizes[2], 0ULL});
    }
    run(kname, a, stream, {uint32_t(rows), 1u, 1u}, 256u, {a.p, 4u, true, nullptr, modes, sizes});
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl(idx_q, idx_pool, false, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                      pos, rows, stream, at);
}

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at) {
    q4_qsa_score_impl(idx_q, idx_pool_f16, true, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                      pos, rows, stream, at);
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (q4_metal_qsa_topk_small_enabled() && gpu::metal::optimize() &&
        score_stride > 0 && score_stride <= 4096 && top_blocks > 0 && idx_block > 0) {
        Q4Args a;
        a.p[0] = score;
        a.p[1] = sel_ids;
        a.p[2] = sel_count;
        a.p[3] = at;
        a.pos = pos;
        a.n[0] = score_stride;
        a.n[1] = sel_cap;
        a.n[2] = top_blocks;
        a.n[3] = idx_block;

        const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                                 4ULL * size_t(rows) * size_t(sel_cap),
                                 4ULL * size_t(rows),
                                 at ? 8ULL : 0ULL};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1], 0ULL});
        }
        const char* kname = (score_stride <= 1024) ? "q4_qsa_topk_small_4" : "q4_qsa_topk_small_16";
        run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 4, true, nullptr, modes, sizes});
        return;
    }
    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[5] = ((uintptr_t(score) & 15u) == 0u) ? 1 : 0;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                             4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows),
                             at ? 8ULL : 0ULL};
    const char* kname = (gpu::metal::optimize() && score_stride > 4096 && top_blocks > 0 &&
                         top_blocks <= 512 && idx_block > 0)
        ? "q4_qsa_topk_large_2pass"
        : "q4_qsa_topk_kernel";
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1], 0ULL});
    }
    run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 4, true, nullptr, modes, sizes});
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2 * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                    : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        if (rows >= 4 && dim == 256 && G <= 8 && gpu::metal::optimize() && qsa_mpp_enabled() && qsa_mpp_ready()) {
            const size_t rows_pad = size_t((rows + 7) & ~7);
            const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
            if (void* qh = qsa_mpp_store().ensure(qh_b)) {
                const int n_splits = std::min(8, std::max(1, n_chunks));
                const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
                const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
                float* part_acc = part_buf;
                float* part_m = part_buf + acc_s;
                float* part_l = part_m + ml_s;
                a.n[1] = n_splits;
                a.p[9] = part_acc;
                a.p[10] = part_m;
                a.p[11] = part_l;
                a.p[12] = out;
                a.p[13] = qh;

                const void* rp[2] = {q, qh};
                const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sp[2] = {q_b, qh_b};
                run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                            {rp, 2, true, nullptr, mp, sp});

                const gpu::metal::Access m1[14] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::R
                };
                const size_t s1[14] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                                       4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, 0ULL, qh_b};
                const char* kunion = is_q8 ? "q4_qsa_attend_union_split_mpp_q8" : "q4_qsa_attend_union_split_mpp_f16";
                run_qsa_mpp(kunion, a, stream,
                            {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                            {a.p, 14, true, nullptr, m1, s1});

                const void* r2[4] = {part_acc, part_m, part_l, out};
                const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                  gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t s2[4] = {4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, q_b};
                run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                    {r2, 4, true, nullptr, m2, s2});
                return;
            }
        }
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        a.p[9] = part_acc;
        a.p[10] = part_m;
        a.p[11] = part_l;
        a.p[12] = out;

        const gpu::metal::Access m1[12] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t s1[12] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                               4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
        const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                                   : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
        run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
            {a.p, 12, true, nullptr, m1, s1});

        const void* r2[4] = {part_acc, part_m, part_l, out};
        const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s2[4] = {4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats, q_b};
        run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
            {r2, 4, true, nullptr, m2, s2});
    } else {
        a.p[9] = out;
        const gpu::metal::Access m[10] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
        };
        const size_t s[10] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b, q_b};
        const bool use_mma = (dim == 256 && G <= 8 && gpu::metal::optimize());
        const char* kbatch = use_mma
            ? (is_q8 ? "q4_qsa_attend_batch_mma_q8_8" : "q4_qsa_attend_batch_mma_f16_8")
            : (is_q8 ? (G <= 8 ? "q4_qsa_attend_batch_q8_8" : "q4_qsa_attend_batch_q8_16")
                     : (G <= 8 ? "q4_qsa_attend_batch_f16_8" : "q4_qsa_attend_batch_f16_16"));
        run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256, {a.p, 10, true, nullptr, m, s});
    }
}

bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!q4_metal_qsa_merge_gate_q8_enabled() || !gpu::metal::optimize()) return false;
    if (rows < 1 || rows > 16 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16) return false;
    if (!q || !sel_ids || !sel_count || !qg || !q8 || !part_buf) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (is_q8 && (!kq8.scales || !vq8.scales)) return false;
    if (!is_q8 && (!keys || !vals)) return false;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t qg_b = 2ULL * q_b;
    const size_t q8_b = q8_bytes(n_head * dim, rows);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    auto launch_merge = [&](int chunks, float* part_acc, float* part_m, float* part_l,
                            size_t acc_f, size_t ml_f) {
        Q4Args am;
        am.p[9] = part_acc;
        am.p[10] = part_m;
        am.p[11] = part_l;
        am.p[12] = out;
        am.p[13] = qg;
        am.p[14] = q8;
        am.n[1] = chunks;
        am.n[2] = dim;
        am.n[3] = n_head;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        4ULL * (acc_f + 2ULL * ml_f) + qg_b + q8_b + (out ? q_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(dim)});
        }
        if (out != nullptr) {
            const void* r2[6] = {part_acc, part_m, part_l, out, qg, q8};
            const gpu::metal::Access m2[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[6] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, q_b, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 6u, true, nullptr, m2, s2});
        } else {
            const void* r2[5] = {part_acc, part_m, part_l, qg, q8};
            const gpu::metal::Access m2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[5] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 5u, true, nullptr, m2, s2});
        }
    };

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;
    if (part_floats < need_floats) return false;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    if (rows >= 4 && dim == 256 && G <= 8 && qsa_mpp_enabled() && qsa_mpp_ready()) {
        const size_t rows_pad = size_t((rows + 7) & ~7);
        const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
        if (void* qh = qsa_mpp_store().ensure(qh_b)) {
            const int n_splits = std::min(8, std::max(1, n_chunks));
            const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
            const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_s;
            float* part_l = part_m + ml_s;
            a.n[1] = n_splits;
            a.p[9] = part_acc;
            a.p[10] = part_m;
            a.p[11] = part_l;
            a.p[12] = nullptr;
            a.p[13] = qh;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                            : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                            4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
            }
            const void* rp[2] = {q, qh};
            const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sp[2] = {q_b, qh_b};
            run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                        {rp, 2, true, nullptr, mp, sp});

            const gpu::metal::Access m1[14] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                gpu::metal::Access::W, gpu::metal::Access::R
            };
            const size_t s1[14] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                                   4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, 0ULL, qh_b};
            const char* kunion = is_q8 ? "q4_qsa_attend_union_split_mpp_q8" : "q4_qsa_attend_union_split_mpp_f16";
            run_qsa_mpp(kunion, a, stream,
                        {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                        {a.p, 14, true, nullptr, m1, s1});

            launch_merge(n_splits, part_acc, part_m, part_l, acc_s, ml_s);
            return true;
        }
    }

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                    : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }
    const gpu::metal::Access m1[12] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t s1[12] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                           4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
    const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                               : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
    run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
        {a.p, 12, true, nullptr, m1, s1});

    launch_merge(n_chunks, part_acc, part_m, part_l, acc_floats, ml_floats);
    return true;
}

void q4_qsa_attend_nvfp4_tc(bool on) {
    g_qsa_nvfp4_tc.store(on, std::memory_order_relaxed);
}

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring) {
    q4_kv_store_nvfp4_impl(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr, rows, ring, stream);
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    if (!at) throw std::invalid_argument("q4_kv_store_nvfp4_at: null at");
    q4_kv_store_nvfp4_impl(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at, rows, ring, stream);
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    if (!q || !out || !sel_count || sel_cap < 0 || (sel_cap > 0 && !sel_ids))
        throw std::invalid_argument("q4_qsa_attend_nvfp4: null pointer or negative sel_cap");
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry");
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry or null NVFP4 pools");

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(std::max(sel_cap, 0));
    const size_t cnt_b = 4ULL * size_t(rows);

    auto push_pack_hint = [&](size_t qh_b) {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_b) + uint64_t(qh_b), 0ULL});
        }
    };
    auto push_attn_hint = [&]() {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kv_b = 2ULL * uint64_t(std::max(sel_cap, 0)) * uint64_t(n_kv) *
                                  uint64_t(kv_nvfp4_bytes_per_head(dim));
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                        4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(std::max(sel_cap, 0)) *
                                            uint64_t(dim)});
        }
    };

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr) {
        if (rows >= 2 && dim == 256 && G <= 8 && gpu::metal::optimize() &&
            g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled() && qsa_mpp_ready()) {
            const int n_splits = std::min(8, std::max(1, n_chunks));
            const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
            const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
            if (part_floats >= acc_s + 2ULL * ml_s) {
                const size_t rows_pad = size_t((rows + 7) & ~7);
                const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
                if (void* qh = qsa_mpp_store().ensure(qh_b)) {
                    float* part_acc = part_buf;
                    float* part_m = part_buf + acc_s;
                    float* part_l = part_m + ml_s;
                    a.n[1] = n_splits;
                    a.p[9] = part_acc;
                    a.p[10] = part_m;
                    a.p[11] = part_l;
                    a.p[12] = out;
                    a.p[13] = qh;

                    push_pack_hint(qh_b);
                    const void* rp[2] = {q, qh};
                    const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sp[2] = {q_b, qh_b};
                    run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                                {rp, 2u, true, nullptr, mp, sp});

                    push_attn_hint();
                    const void* r1[9] = {q, k_nvfp4, v_nvfp4, sel_ids, sel_count, part_acc, part_m, part_l, qh};
                    const gpu::metal::Access m1[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                        gpu::metal::Access::R
                    };
                    const size_t s1[9] = {q_b, 0ULL, 0ULL, ids_b, cnt_b,
                                          4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, qh_b};
                    run_qsa_mpp("q4_qsa_attend_union_split_mpp_nvfp4", a, stream,
                                {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                                {r1, 9u, true, nullptr, m1, s1});

                    const void* r2[4] = {part_acc, part_m, part_l, out};
                    const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                      gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t s2[4] = {4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, q_b};
                    run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                        {r2, 4u, true, nullptr, m2, s2});
                    return;
                }
            }
        }
        if (part_floats >= need_floats) {
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_floats;
            float* part_l = part_m + ml_floats;
            a.p[9] = part_acc;
            a.p[10] = part_m;
            a.p[11] = part_l;
            a.p[12] = out;

            push_attn_hint();
            const void* r1[8] = {q, k_nvfp4, v_nvfp4, sel_ids, sel_count, part_acc, part_m, part_l};
            const gpu::metal::Access m1[8] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
            };
            const size_t s1[8] = {q_b, 0ULL, 0ULL, ids_b, cnt_b, 4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
            const char* ksplit = (G <= 8) ? "q4_qsa_attend_split_nvfp4_8" : "q4_qsa_attend_split_nvfp4_16";
            run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
                {r1, 8u, true, nullptr, m1, s1});

            const void* r2[4] = {part_acc, part_m, part_l, out};
            const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[4] = {4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats, q_b};
            run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 4u, true, nullptr, m2, s2});
            return;
        }
    }

    push_attn_hint();
    a.p[9] = out;
    const void* r[6]{};
    gpu::metal::Access m[6]{};
    size_t s[6]{};
    size_t nr = 0;
    r[nr] = q;         m[nr] = gpu::metal::Access::R; s[nr++] = q_b;
    r[nr] = k_nvfp4;   m[nr] = gpu::metal::Access::R; s[nr++] = 0ULL;
    r[nr] = v_nvfp4;   m[nr] = gpu::metal::Access::R; s[nr++] = 0ULL;
    if (sel_ids != nullptr && sel_cap > 0) {
        r[nr] = sel_ids; m[nr] = gpu::metal::Access::R; s[nr++] = ids_b;
    }
    r[nr] = sel_count; m[nr] = gpu::metal::Access::R; s[nr++] = cnt_b;
    r[nr] = out;       m[nr] = gpu::metal::Access::W; s[nr++] = q_b;
    const bool use_mma = (dim == 256 && G <= 8 && gpu::metal::optimize() &&
                          g_qsa_nvfp4_tc.load(std::memory_order_relaxed));
    const char* kbatch = use_mma ? "q4_qsa_attend_batch_mma_nvfp4_8"
                                 : (G <= 8 ? "q4_qsa_attend_batch_nvfp4_8" : "q4_qsa_attend_batch_nvfp4_16");
    run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256,
        {r, nr, true, nullptr, m, s});
}

bool q4_qsa_attend_nvfp4_gated_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!q4_metal_qsa_merge_gate_q8_enabled() || !gpu::metal::optimize()) return false;
    if (rows < 1 || rows > 16 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16) return false;
    if (!q || !k_nvfp4 || !v_nvfp4 || !sel_ids || !sel_count || !qg || !q8 || !part_buf) return false;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t qg_b = 2ULL * q_b;
    const size_t q8_b = q8_bytes(n_head * dim, rows);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    auto launch_merge = [&](int chunks, float* part_acc, float* part_m, float* part_l,
                            size_t acc_f, size_t ml_f) {
        Q4Args am;
        am.p[9] = part_acc;
        am.p[10] = part_m;
        am.p[11] = part_l;
        am.p[12] = out;
        am.p[13] = qg;
        am.p[14] = q8;
        am.n[1] = chunks;
        am.n[2] = dim;
        am.n[3] = n_head;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        4ULL * (acc_f + 2ULL * ml_f) + qg_b + q8_b + (out ? q_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(dim)});
        }
        if (out != nullptr) {
            const void* r2[6] = {part_acc, part_m, part_l, out, qg, q8};
            const gpu::metal::Access m2[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[6] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, q_b, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 6u, true, nullptr, m2, s2});
        } else {
            const void* r2[5] = {part_acc, part_m, part_l, qg, q8};
            const gpu::metal::Access m2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[5] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 5u, true, nullptr, m2, s2});
        }
    };

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    if (rows >= 2 && dim == 256 && G <= 8 &&
        g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled() && qsa_mpp_ready()) {
        const int n_splits = std::min(8, std::max(1, n_chunks));
        const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
        const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
        if (part_floats >= acc_s + 2ULL * ml_s) {
            const size_t rows_pad = size_t((rows + 7) & ~7);
            const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
            if (void* qh = qsa_mpp_store().ensure(qh_b)) {
                float* part_acc = part_buf;
                float* part_m = part_buf + acc_s;
                float* part_l = part_m + ml_s;
                a.n[1] = n_splits;
                a.p[9] = part_acc;
                a.p[10] = part_m;
                a.p[11] = part_l;
                a.p[12] = nullptr;
                a.p[13] = qh;

                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_b) + uint64_t(qh_b), 0ULL});
                }
                const void* rp[2] = {q, qh};
                const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sp[2] = {q_b, qh_b};
                run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                            {rp, 2u, true, nullptr, mp, sp});

                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    const uint64_t kv_b = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) *
                                          uint64_t(kv_nvfp4_bytes_per_head(dim));
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                                4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) *
                                                    uint64_t(dim)});
                }
                const void* r1[9] = {q, k_nvfp4, v_nvfp4, sel_ids, sel_count, part_acc, part_m, part_l, qh};
                const gpu::metal::Access m1[9] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::R
                };
                const size_t s1[9] = {q_b, 0ULL, 0ULL, ids_b, cnt_b,
                                      4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, qh_b};
                run_qsa_mpp("q4_qsa_attend_union_split_mpp_nvfp4", a, stream,
                            {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                            {r1, 9u, true, nullptr, m1, s1});

                launch_merge(n_splits, part_acc, part_m, part_l, acc_s, ml_s);
                return true;
            }
        }
    }

    if (part_floats < need_floats) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(kv_nvfp4_bytes_per_head(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }
    const void* r1[8] = {q, k_nvfp4, v_nvfp4, sel_ids, sel_count, part_acc, part_m, part_l};
    const gpu::metal::Access m1[8] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t s1[8] = {q_b, 0ULL, 0ULL, ids_b, cnt_b, 4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
    const char* ksplit = (G <= 8) ? "q4_qsa_attend_split_nvfp4_8" : "q4_qsa_attend_split_nvfp4_16";
    run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
        {r1, 8u, true, nullptr, m1, s1});

    launch_merge(n_chunks, part_acc, part_m, part_l, acc_floats, ml_floats);
    return true;
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out) {
    if (rows <= 0) return;
    if (!q || !out)
        throw std::invalid_argument("q4_attend_nvfp4: null q or out");
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry");
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry or null NVFP4 pools");
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? int64_t(room) : (pos + int64_t(rows));
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = size_t(rows) * size_t(n_head) * size_t(nc) * size_t(dim + 2);
                if (need <= part_floats) {
                    n_chunks = int(nc);
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ml_out_b = ml_out ? (8ULL * size_t(rows) * size_t(n_head)) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_rows = uint64_t(std::max<int64_t>(max_keys, 0));
        const uint64_t kv_b = 2ULL * kv_rows * uint64_t(n_kv) * uint64_t(kv_nvfp4_bytes_per_head(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * kv_rows * uint64_t(dim)});
    }

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = at;
    a.p[8] = ml_out;
    a.pos = pos;
    a.n[0] = rows;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = whole ? 1 : 0;
    a.n[7] = keys_per_chunk;
    a.f[0] = scale;

    if (use_split) {
        const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
        const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        a.p[9] = part_acc;
        a.p[10] = part_m;
        a.p[11] = part_l;
        a.p[12] = out;

        const void* r1[7]{};
        gpu::metal::Access m1[7]{};
        size_t s1[7]{};
        size_t nr1 = 0;
        r1[nr1] = q;        m1[nr1] = gpu::metal::Access::R; s1[nr1++] = q_b;
        r1[nr1] = k_nvfp4;  m1[nr1] = gpu::metal::Access::R; s1[nr1++] = 0ULL;
        r1[nr1] = v_nvfp4;  m1[nr1] = gpu::metal::Access::R; s1[nr1++] = 0ULL;
        if (at != nullptr) {
            r1[nr1] = at;   m1[nr1] = gpu::metal::Access::R; s1[nr1++] = 8ULL;
        }
        r1[nr1] = part_acc; m1[nr1] = gpu::metal::Access::W; s1[nr1++] = 4ULL * acc_floats;
        r1[nr1] = part_m;   m1[nr1] = gpu::metal::Access::W; s1[nr1++] = 4ULL * ml_floats;
        r1[nr1] = part_l;   m1[nr1] = gpu::metal::Access::W; s1[nr1++] = 4ULL * ml_floats;

        const char* ksplit = (G <= 8) ? "q4_attend_nvfp4_split_8" : "q4_attend_nvfp4_split_16";
        run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
            {r1, nr1, true, nullptr, m1, s1});

        const void* r2[5]{};
        gpu::metal::Access m2[5]{};
        size_t s2[5]{};
        size_t nr2 = 0;
        r2[nr2] = part_acc; m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * acc_floats;
        r2[nr2] = part_m;   m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * ml_floats;
        r2[nr2] = part_l;   m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * ml_floats;
        r2[nr2] = out;      m2[nr2] = gpu::metal::Access::W; s2[nr2++] = q_b;
        if (ml_out != nullptr) {
            r2[nr2] = ml_out; m2[nr2] = gpu::metal::Access::W; s2[nr2++] = ml_out_b;
        }
        run("q4_attend_nvfp4_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
            {r2, nr2, true, nullptr, m2, s2});
        return;
    }

    a.p[9] = out;
    const void* r[6]{};
    gpu::metal::Access m[6]{};
    size_t s[6]{};
    size_t nr = 0;
    r[nr] = q;       m[nr] = gpu::metal::Access::R; s[nr++] = q_b;
    r[nr] = k_nvfp4; m[nr] = gpu::metal::Access::R; s[nr++] = 0ULL;
    r[nr] = v_nvfp4; m[nr] = gpu::metal::Access::R; s[nr++] = 0ULL;
    r[nr] = out;     m[nr] = gpu::metal::Access::W; s[nr++] = q_b;
    if (at != nullptr) {
        r[nr] = at;  m[nr] = gpu::metal::Access::R; s[nr++] = 8ULL;
    }
    if (ml_out != nullptr) {
        r[nr] = ml_out; m[nr] = gpu::metal::Access::W; s[nr++] = ml_out_b;
    }
    const bool use_mma = (dim == 256 && G <= 8 && !at && !ml_out && gpu::metal::optimize() &&
                          g_qsa_nvfp4_tc.load(std::memory_order_relaxed));
    const char* kbatch = use_mma ? "q4_attend_nvfp4_batch_mma_8"
                                 : (G <= 8 ? "q4_attend_nvfp4_batch_8" : "q4_attend_nvfp4_batch_16");
    run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256,
        {r, nr, true, nullptr, m, s});
}

// ---- 4. MTP (blk.40) Input Fusion & Split ----

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = e;
    a.p[1] = h;
    a.p[2] = w_enorm;
    a.p[3] = w_hnorm;
    a.p[4] = eh_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[5] = {4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(n_embd),
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(2 * n_embd)};
    run("q4_mtp_eh_concat_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 5, true, nullptr, modes, sizes});
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0 || na + nb <= 0) return;
    Q4Args a;
    a.p[0] = in;
    a.p[1] = out_a;
    a.p[2] = out_b;
    a.n[0] = na;
    a.n[1] = nb;
    a.n[2] = rows;

    const size_t width = size_t(na) + size_t(nb);
    const size_t total = size_t(rows) * width;
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {4ULL * total, 4ULL * size_t(rows) * size_t(na), 4ULL * size_t(rows) * size_t(nb)};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, 8ULL * uint64_t(total), 0ULL});
    }
    const bool aligned16 = ((uintptr_t(in) | uintptr_t(out_a) | uintptr_t(out_b)) & 15u) == 0u;
    if (na >= 0 && nb >= 0 && (na & 3) == 0 && (nb & 3) == 0 && aligned16) {
        const size_t width4 = width >> 2;
        const uint32_t threads = width4 < 256 ? uint32_t(((width4 + 31) / 32) * 32) : 256u;
        run("q4_split_2d_vec4_kernel", a, stream, {grid_div(width4, threads), uint32_t(rows), 1}, threads,
            {a.p, 3, true, nullptr, modes, sizes});
        return;
    }
    run("q4_split_2d_kernel", a, stream, {grid_div(width, 256), uint32_t(rows), 1}, 256,
        {a.p, 3, true, nullptr, modes, sizes});
}

// ---- 5. Fused GDN Decode ----

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a_vec, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past, void* snap_state,
                         size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;
    void* ovf1 = (snap_past && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    void* ovf2 = (snap_state && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = qkv_tmp;
    a.p[5] = alpha_tmp;
    a.p[6] = beta_tmp;
    a.p[7] = dt;
    a.p[8] = a_vec;
    a.p[9] = state;
    a.p[10] = o_norm;
    a.p[11] = out;
    a.p[12] = out_xq;
    a.p[13] = snap_past;
    a.p[14] = ovf1;
    a.stride = stride;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.n[5] = snap_fmt;
    a.snaps = snap_past ? snaps : 0u;
    a.f[0] = eps;

    // 1) Conv4+SiLU + Q/K L2 norm + alpha/beta gates
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qg_b + qkv_b + past_b * 2ULL,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    {
        const void* r1[11] = {qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a_vec, snap_past,
                              ovf1};
        const gpu::metal::Access m1[11] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                           gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W,
                                           gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
                                           gpu::metal::Access::W, gpu::metal::Access::RW};
        const size_t s1[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, gate_b, gate_b, head_b, head_b, 0ULL,
                               ovf1 ? 4ULL : 0ULL};
        run("q4_gdn_conv_l2_gates_kernel", a, stream, {uint32_t(conv_heads + 1), 1, 1}, uint32_t(s_dim),
            {r1, ovf1 ? 11u : (snap_past ? 10u : 9u), true, nullptr, m1, s1});
    }

    // 2) Register-resident state update (4 columns = 128 threads per TG)
    a.p[13] = snap_state;
    a.p[14] = ovf2;
    a.snaps = snap_state ? snaps : 0u;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, state_b * 2ULL + qkv_b + out_b,
                                    6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[7] = {qkv_tmp, alpha_tmp, beta_tmp, state, out, snap_state, ovf2};
        const gpu::metal::Access m2[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W,
                                          gpu::metal::Access::RW};
        const size_t s2[7] = {qkv_b, gate_b, gate_b, state_b, out_b, 0ULL, ovf2 ? 4ULL : 0ULL};
        run("q4_gdn_state_reg_128_kernel", a, stream, {uint32_t(v_heads * (s_dim / 4)), 1, 1}, 128,
            {r2, ovf2 ? 7u : (snap_state ? 6u : 5u), true, nullptr, m2, s2});
    }

    // 3) Per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, out_b * 2ULL + qg_b + xq_b,
                                    6ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    {
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1, 1}, uint32_t(s_dim),
            {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a_vec, const SeqStates& delta, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream, size_t stride) {
    if (total_rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires s_dim == 128");
    const int n_seqs = conv.n;
    if (n_seqs < 1 || n_seqs > 16 || delta.n != n_seqs)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires 1..16 sequences with matching conv/delta counts");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: quantized path requires v_heads * s_dim % 32 == 0");

    for (int si = 0; si < n_seqs; ++si) {
        if (conv.first[si] != delta.first[si] || conv.rows[si] != delta.rows[si] ||
            conv.first[si] < 0 || conv.rows[si] < 1 || conv.first[si] + conv.rows[si] > total_rows ||
            !conv.state[si] || !delta.state[si]) {
            throw std::invalid_argument("q4_gdn_decode_fused_seqs: invalid sequence span or state pointer");
        }
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;

    Q4GdnSeqsArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = qkv_tmp;
    a.p[4] = alpha_tmp;
    a.p[5] = beta_tmp;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    bool conv_has_snap = false;
    for (int si = 0; si < n_seqs; ++si) conv_has_snap = conv_has_snap || (conv.snap[si] != nullptr);
    void* conv_ovf = (conv_has_snap && conv.snap_fmt == 1) ? static_cast<void*>(conv.snap_ovf) : nullptr;
    a.p[9] = conv_ovf;
    a.stride = stride;
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = n_seqs;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.snap_fmt = conv.snap_fmt;

    // 1) Conv4+SiLU + Q/K L2 norm per sequence + alpha/beta gates
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = conv.state[si];
        a.snap[si] = conv.snap[si];
        a.first[si] = conv.first[si];
        a.rows[si] = conv.rows[si];
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + qkv_b + past_b * 2ULL * uint64_t(n_seqs),
                                    10ULL * uint64_t(total_rows) * uint64_t(conv_dim)});
    }
    {
        const void* r1[42]{};
        gpu::metal::Access m1[42]{};
        size_t s1[42]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r1[cnt] = ptr;
            m1[cnt] = acc;
            s1[cnt] = sz;
            ++cnt;
        };
        add(qkv_gate, gpu::metal::Access::R, qg_b);
        add(beta_alpha, gpu::metal::Access::R, ba_b);
        add(conv_w, gpu::metal::Access::R, cw_b);
        add(qkv_tmp, gpu::metal::Access::W, qkv_b);
        add(alpha_tmp, gpu::metal::Access::W, gate_b);
        add(beta_tmp, gpu::metal::Access::W, gate_b);
        add(dt, gpu::metal::Access::R, head_b);
        add(a_vec, gpu::metal::Access::R, head_b);
        for (int si = 0; si < n_seqs; ++si) add(conv.state[si], gpu::metal::Access::RW, past_b);
        const size_t snap_past_b = (conv.snap_fmt == 0 ? 4ULL : 2ULL) * size_t(conv_dim) * 3ULL;
        for (int si = 0; si < n_seqs; ++si)
            if (conv.snap[si]) add(conv.snap[si], gpu::metal::Access::W, snap_past_b);
        if (conv_ovf) add(conv_ovf, gpu::metal::Access::RW, 4ULL);
        run("q4_gdn_conv_l2_gates_seqs_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(n_seqs), 1}, uint32_t(s_dim),
            {r1, cnt, true, nullptr, m1, s1});
    }

    // 2) Register-resident state update per sequence (4 columns = 128 threads per TG)
    bool delta_has_snap = false;
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = delta.state[si];
        a.snap[si] = delta.snap[si];
        delta_has_snap = delta_has_snap || (delta.snap[si] != nullptr);
    }
    void* delta_ovf = (delta_has_snap && delta.snap_fmt == 1) ? static_cast<void*>(delta.snap_ovf) : nullptr;
    a.p[9] = delta_ovf;
    a.snap_fmt = delta.snap_fmt;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,
                                    state_b * 2ULL * uint64_t(n_seqs) + qkv_b + out_b,
                                    6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[38]{};
        gpu::metal::Access m2[38]{};
        size_t s2[38]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r2[cnt] = ptr;
            m2[cnt] = acc;
            s2[cnt] = sz;
            ++cnt;
        };
        add(qkv_tmp, gpu::metal::Access::R, qkv_b);
        add(alpha_tmp, gpu::metal::Access::R, gate_b);
        add(beta_tmp, gpu::metal::Access::R, gate_b);
        add(out, gpu::metal::Access::W, out_b);
        for (int si = 0; si < n_seqs; ++si) add(delta.state[si], gpu::metal::Access::RW, state_b);
        const size_t snap_state_b = (delta.snap_fmt == 0 ? 4ULL : 2ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
        for (int si = 0; si < n_seqs; ++si)
            if (delta.snap[si]) add(delta.snap[si], gpu::metal::Access::W, snap_state_b);
        if (delta_ovf) add(delta_ovf, gpu::metal::Access::RW, 4ULL);
        run("q4_gdn_state_reg_128_seqs_kernel", a, stream,
            {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1}, 128,
            {r2, cnt, true, nullptr, m2, s2});
    }

    // 3) Reuse existing per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, out_b * 2ULL + qg_b + xq_b,
                                    6ULL * uint64_t(total_rows) * uint64_t(d_inner)});
    }
    {
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
            {uint32_t(total_rows * v_heads), 1, 1}, uint32_t(s_dim),
            {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Q4Args a;
    a.p[0] = w_gate;
    a.p[1] = xn;
    a.p[2] = fo;
    a.n[0] = n_embd;
    const size_t w_b = 4ULL * size_t(n_embd);
    const size_t row_b = 4ULL * size_t(rows) * size_t(n_embd);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, w_b + row_b * 3ULL,
                                    3ULL * uint64_t(rows) * uint64_t(n_embd)});
    }
    static const int m5_decode_env = [] {
        const char* v = std::getenv("STRATA_METAL_M5_DECODE");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    const bool m5_decode = m5_decode_env >= 0 ? (m5_decode_env != 0) : metal_detail::hw_topo().is_apple10;
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[3] = {w_b, row_b, row_b};
    const char* kname = (m5_decode && gpu::metal::optimize() && (n_embd & 3) == 0)
                            ? "q4_shexp_gate_mul_v4_kernel"
                            : "q4_shexp_gate_mul_kernel";
    run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* gr_xn, float* out, void* out_xq, unsigned* /*q8_cnt*/,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    metal_planar_q8_guard("q4_gr_up_gate_mean_quant", w_type, w_up);
    if (rows <= 0 || rows > 8 || hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0) return false;
    if (!w_up || (!lo_f32 && !lo_xq) || !gr_xn || !out) return false;
    const bool use_f32 = (lo_f32 != nullptr);

    const char* wname = nullptr;
    size_t row_bytes = 0;
    if (w_type == 14) {
        wname = "q6_K";
        row_bytes = 210ULL;
    } else if (w_type == 8) {
        wname = "q8_0";
        row_bytes = 8ULL * 34ULL;
    } else if (w_type == 12) {
        wname = "q4_K";
        row_bytes = 144ULL;
    } else {
        return false;
    }

    const char* rsuf = (rows == 1) ? "_r1_" : ((rows == 2) ? "_r2_" : ((rows <= 4) ? "_r4_" : "_r8_"));
    const std::string kname = std::string("q4_gr_up_") + wname + rsuf + (out_xq ? "1" : "0");

    Q4Args a;
    a.p[0] = w_up;
    a.p[1] = use_f32 ? static_cast<const void*>(lo_f32) : lo_xq;
    a.p[2] = gr_xn;
    a.p[3] = out;
    a.p[4] = out_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.n[2] = hc_lr;
    a.n[3] = rows;
    a.n[4] = use_f32 ? 1 : 0;

    const size_t w_b = row_bytes * size_t(hc) * size_t(n_embd);
    const size_t lo_b = use_f32 ? (4ULL * size_t(rows) * size_t(hc_lr)) : q8_bytes(hc_lr, rows);
    const size_t xn_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t xq_b = out_xq ? q8_bytes(n_embd, rows) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + lo_b + xn_b + out_b + xq_b,
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr)});
    }
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {w_b, lo_b, xn_b, out_b, xq_b};
    run(kname.c_str(), a, stream, {uint32_t(n_embd / 32), 1, 1}, 256,
        {a.p, out_xq ? 5u : 4u, true, nullptr, modes, sizes});
    return true;
}

bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    return q4_gr_up_gate_mean_quant(w_type, w_up, lo_q8, nullptr, gr_xn, out, out_xq, nullptr,
                                    n_embd, hc, hc_lr, rows, stream);
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* /*xn_f32*/,
                           float* lo, void* lo_xq, float* inject, unsigned* /*q8_cnt*/,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    metal_planar_q8_guard("q4_gr_down_silu_quant", w_type, w);
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0 || hc_dim <= 0)
        return false;
    if (!w || !xn_xq || !lo) return false;
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;

    const char* wname = nullptr;
    size_t row_bytes = 0;
    if (w_type == 8) {
        if ((hc_dim % 32) != 0) return false;
        wname = "q8_0";
        row_bytes = size_t(hc_dim >> 5) * 34ULL;
    } else if (w_type == 12) {
        if ((hc_dim % 256) != 0) return false;
        wname = "q4_K";
        row_bytes = size_t(hc_dim >> 8) * 144ULL;
    } else if (w_type == 14) {
        if ((hc_dim % 256) != 0) return false;
        wname = "q6_K";
        row_bytes = size_t(hc_dim >> 8) * 210ULL;
    } else {
        return false;
    }

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const char* rsuf = (rows == 1) ? "_r1" : ((rows == 2) ? "_r2" : ((rows <= 4) ? "_r4" : "_r8"));
    const std::string kname = std::string("q4_gr_down_") + wname + rsuf;

    Q4Args a;
    a.p[0] = w;
    a.p[1] = xn_xq;
    a.p[2] = lo;
    a.p[3] = lo_xq;
    a.p[4] = has_inject ? inject : nullptr;
    a.n[0] = hc_dim;
    a.n[1] = hc_lr;
    a.n[2] = hc;
    a.n[3] = rows;
    a.n[4] = n_out;

    const size_t w_b = row_bytes * size_t(n_out);
    const size_t xn_b = q8_bytes(hc_dim, rows);
    const size_t lo_b = 4ULL * size_t(rows) * size_t(hc_lr);
    const size_t inj_b = (has_inject && inject) ? 4ULL * size_t(rows) * size_t(hc) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + xn_b + lo_b + inj_b,
                                    2ULL * uint64_t(rows) * uint64_t(n_out) * uint64_t(hc_dim)});
    }
    const void* refs[4] = {w, xn_xq, lo, (has_inject && inject) ? inject : nullptr};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {w_b, xn_b, lo_b, inj_b};
    run(kname.c_str(), a, stream, {grid_div(size_t(n_out), 2u), 1, 1}, 128,
        {refs, (has_inject && inject) ? 4u : 3u, true, nullptr, modes, sizes});

    if (lo_xq != nullptr) {
        const size_t lo_xq_b = q8_bytes(hc_lr, rows);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, lo_b + lo_xq_b,
                                        2ULL * uint64_t(rows) * uint64_t(hc_lr)});
        }
        const void* qrefs[2] = {lo, lo_xq};
        const gpu::metal::Access qmodes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t qsizes[2] = {lo_b, lo_xq_b};
        run("q4_gr_lo_q8_kernel", a, stream, {uint32_t(rows), 1, 1}, 256,
            {qrefs, 2u, true, nullptr, qmodes, qsizes});
    }
    return true;
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner <= 0 || (d_inner % 32) != 0)
        throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    Q4Args a;
    a.p[0] = att;
    a.p[1] = qg;
    a.p[2] = q8;
    a.n[0] = head_dim;
    a.n[1] = n_head;

    const size_t att_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t qg_b = 8ULL * size_t(rows) * size_t(d_inner);
    const size_t q8_b = q8_bytes(d_inner, rows);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, att_b * 2ULL + q8_b,
                                    3ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {att_b, qg_b, q8_b};
    run("q4_mul_sigmoid_q8_1_kernel", a, stream, {grid_div(size_t(d_inner), 256), uint32_t(rows), 1}, 256,
        {a.p, 3u, true, nullptr, modes, sizes});
}

namespace {

bool fused_down_type_info(int w_type, int n_embd, int hc, const char*& name, size_t& row_bytes) noexcept {
    const int hc_dim = hc * n_embd;
    if (w_type == 12) {
        if ((n_embd % 256) != 0) return false;
        name = "q4_K";
        row_bytes = size_t(hc_dim >> 8) * 144ULL;
        return true;
    }
    if (w_type == 8) {
        if ((n_embd % 32) != 0) return false;
        name = "q8_0";
        row_bytes = size_t(hc_dim >> 5) * 34ULL;
        return true;
    }
    if (w_type == 14) {
        if ((n_embd % 256) != 0) return false;
        name = "q6_K";
        row_bytes = size_t(hc_dim >> 8) * 210ULL;
        return true;
    }
    if (w_type == 30) {
        if ((n_embd % 32) != 0) return false;
        name = "bf16";
        row_bytes = size_t(hc_dim) * 2ULL;
        return true;
    }
    if (w_type == 1) {
        if ((n_embd % 32) != 0) return false;
        name = "f16";
        row_bytes = size_t(hc_dim) * 2ULL;
        return true;
    }
    return false;
}

bool fused_up_type_info(int w_type, int hc_lr, const char*& name, size_t& row_bytes) noexcept {
    if (hc_lr != 256) return false;
    if (w_type == 12) {
        name = "q4_K";
        row_bytes = 144ULL;
        return true;
    }
    if (w_type == 8) {
        name = "q8_0";
        row_bytes = 8ULL * 34ULL;
        return true;
    }
    if (w_type == 14) {
        name = "q6_K";
        row_bytes = 210ULL;
        return true;
    }
    if (w_type == 30) {
        name = "bf16";
        row_bytes = 256ULL * 2ULL;
        return true;
    }
    if (w_type == 1) {
        name = "f16";
        row_bytes = 256ULL * 2ULL;
        return true;
    }
    return false;
}

}  // namespace

bool q4_metal_gr_fused_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_GR_FUSED");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

bool q4_metal_parallel_waves_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_PARALLEL_WAVES");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

bool q4_metal_fused_epilogue_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_FUSED_EPILOGUE");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

namespace {
std::atomic<int> g_gr_v2_override{-1};
std::atomic<int> g_qsa_topk_small_override{-1};
std::atomic<int> g_qsa_merge_gate_q8_override{-1};
}  // namespace

void set_gr_v2_for_test(int mode) noexcept { g_gr_v2_override.store(mode, std::memory_order_release); }
void set_qsa_topk_small_for_test(int mode) noexcept {
    g_qsa_topk_small_override.store(mode, std::memory_order_release);
}
void set_qsa_merge_gate_q8_for_test(int mode) noexcept {
    g_qsa_merge_gate_q8_override.store(mode, std::memory_order_release);
}

bool q4_metal_gr_v2_enabled() noexcept {
    const int ov = g_gr_v2_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_V2");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

bool q4_metal_qsa_topk_small_enabled() noexcept {
    const int ov = g_qsa_topk_small_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_SMALL");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

bool q4_metal_qsa_merge_gate_q8_enabled() noexcept {
    const int ov = g_qsa_merge_gate_q8_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_MERGE_GATE_Q8");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows) noexcept {
    Q4GrFusedScratch s{};
    if (n_embd <= 0 || (n_embd % 32) != 0 || hc != 4 || hc_lr != 256 || max_rows < 1 || max_rows > 8)
        return s;
    const size_t chunk = size_t(std::min(max_rows, 4));
    s.part_floats = chunk * size_t(hc_lr + hc) * size_t(hc);
    s.ssg_floats = chunk * size_t(hc);
    return s;
}

bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream,
                      const Q4GrMoeCombine* moe_combine) {
    metal_planar_q8_guard("q4_gr_fused_read(w_down)", w_down_type, w_down);
    if (w_inj) metal_planar_q8_guard("q4_gr_fused_read(w_inj)", w_inj_type, w_inj);
    metal_planar_q8_guard("q4_gr_fused_read(w_up)", w_up_type, w_up);

    if (rows < 1 || rows > 64 || hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0)
        return false;
    if (rows > 8) {
        if (moe_combine != nullptr) return false;
        const size_t xq_row_b = out_xq ? (size_t(n_embd >> 5) * 36ULL) : 0ULL;
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int m = std::min(8, rows - r0);
            if (!q4_gr_fused_read(w_down_type, w_down, w_inj_type, w_inj, has_inject, w_up_type, w_up,
                                  r_io + size_t(r0) * size_t(hc) * size_t(n_embd),
                                  block_out ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr,
                                  prev_inject ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr,
                                  w_norm,
                                  out_mixed + size_t(r0) * size_t(n_embd),
                                  out_xq ? (static_cast<uint8_t*>(out_xq) + size_t(r0) * xq_row_b) : nullptr,
                                  out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr,
                                  part_buf, ssg_buf, n_embd, hc, hc_lr, m, eps, stream, nullptr)) {
                return false;
            }
        }
        return true;
    }
    if (!w_down || !w_up || !r_io || !w_norm || !out_mixed || !part_buf || !ssg_buf)
        return false;
    if ((block_out != nullptr) != (prev_inject != nullptr))
        return false;

    const bool apply = (block_out != nullptr);
    const bool do_combine = (moe_combine != nullptr);
    if (do_combine) {
        if (!apply || rows != 1 || !moe_combine->sh_fo || !moe_combine->sg || !moe_combine->moe_d ||
            !moe_combine->moe_w || moe_combine->n_used <= 0 || moe_combine->sh_fo == block_out)
            return false;
    }
    const bool need_inj = has_inject && (out_inj != nullptr);
    const void* eff_w_inj = need_inj ? w_inj : nullptr;
    float* eff_out_inj = need_inj ? out_inj : nullptr;

    if (apply && need_inj && eff_out_inj == prev_inject) return false;
    if (part_buf == ssg_buf) return false;
    if (out_mixed == r_io || (apply && (out_mixed == block_out || r_io == block_out))) return false;

    const char* down_name = nullptr;
    size_t down_row_bytes = 0;
    if (!fused_down_type_info(w_down_type, n_embd, hc, down_name, down_row_bytes))
        return false;

    const char* inj_name = nullptr;
    size_t inj_row_bytes = 0;
    if (eff_w_inj != nullptr && !fused_down_type_info(w_inj_type, n_embd, hc, inj_name, inj_row_bytes))
        return false;

    const char* up_name = nullptr;
    size_t up_row_bytes = 0;
    if (!fused_up_type_info(w_up_type, hc_lr, up_name, up_row_bytes))
        return false;

    // Dynamic threadgroup memory for Kernel 1: chunk_rows * n_embd * sizeof(half) + 64 B s_part <= 32 KiB.
    // Cap chunk size dynamically so larger n_embd (e.g. 4096 -> max_chunk=3) still succeeds for rows=1..8.
    const size_t row_tg_bytes = size_t(n_embd) * sizeof(uint16_t);
    const int tg_max_rows = int((32768ULL - 64ULL) / row_tg_bytes);
    if (tg_max_rows < 1)
        return false;
    const int max_chunk = std::min({rows, 4, tg_max_rows});

    const int n_out = need_inj ? (hc_lr + hc) : hc_lr;
    const size_t wn_b = 4ULL * size_t(hc) * size_t(n_embd);
    const size_t up_b = up_row_bytes * size_t(hc) * size_t(n_embd);
    const char* asuf = do_combine ? "_a1_mc" : (apply ? "_a1" : "_a0");
    const bool sep_diff_type = (eff_w_inj != nullptr && w_inj_type != w_down_type);

    // Persistent per-stream Metal GR staging scratch keyed by stream pointer so concurrent
    // streams never alias xn_f/xn_h/lo_buf/part/ssg. Never frees grown old pointers so
    // Metal Graph / ICB captured gpuAddress pointers stay valid forever.
    struct GrStageScratch {
        struct Slot {
            void* base = nullptr;
            size_t cap = 0;
        };
        std::mutex mu;
        std::unordered_map<void*, Slot> slots;
        void* ensure(void* st, size_t need) {
            std::lock_guard<std::mutex> lock(mu);
            Slot& sl = slots[st];
            if (sl.base && sl.cap >= need) return sl.base;
            const size_t alloc_b = std::max<size_t>(need, 512ULL * 1024ULL);
            void* p = nullptr;
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) return nullptr;
            // Intentionally keep old pointer if ever grown to avoid invalidating any prior graph.
            sl.base = p;
            sl.cap = alloc_b;
            return sl.base;
        }
    };
    static GrStageScratch g_gr_stage;

    // GR V2 (Q8_0, strictly rows == 1 && !do_combine):
    // - Kernel 2A (q4_gr_norm_stage_f_{a0,a1}): single-pass in-place residual + RMSNorm -> FP32 xn_f.
    // - Kernel 2B (q4_gr_down_q8_0_direct_r1): 260-TG zero-tail 2-block pipelined down(+inject) -> lo_buf + out_inj.
    // - Kernel 2C (q4_gr_up_q8_0_v2_r1_{0,1}): 64-TG x 512-thread 4-stream-parallel 2-block pipelined up -> out_mixed (+Q8_1).
    const bool want_gr_v2 = q4_metal_gr_v2_enabled() && gpu::metal::optimize() &&
                            rows == 1 && !do_combine && hc == 4 && hc_lr == 256 &&
                            (n_embd % 256) == 0 && w_down_type == 8 && w_up_type == 8 &&
                            (!eff_w_inj || w_inj_type == 8);
    if (want_gr_v2) {
        const size_t xn_bytes = size_t(hc) * size_t(n_embd) * sizeof(float);
        const size_t lo_off = (xn_bytes + 255u) & ~size_t(255u);
        const size_t lo_bytes = size_t(hc_lr) * sizeof(float);
        if (void* stage_base = g_gr_stage.ensure(stream, lo_off + lo_bytes + 256u)) {
            float* xn_f = reinterpret_cast<float*>(stage_base);
            float* lo_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + lo_off);

            const size_t r_b = 4ULL * size_t(hc) * size_t(n_embd);
            const size_t bo_b = apply ? (4ULL * size_t(n_embd)) : 0ULL;
            const size_t inj_b = 4ULL * size_t(hc);
            const size_t out_b = 4ULL * size_t(n_embd);
            const size_t xq_b = out_xq ? q8_bytes(n_embd, 1) : 0ULL;

            // Kernel 2A
            Q4Args an;
            an.p[0] = r_io;
            an.p[1] = block_out;
            an.p[2] = apply ? prev_inject : nullptr;
            an.p[3] = w_norm;
            an.p[4] = xn_f;
            an.n[0] = n_embd;
            an.f[0] = eps;
            if (apply) {
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                                2ULL * r_b + bo_b + inj_b + wn_b + xn_bytes,
                                                6ULL * uint64_t(hc) * uint64_t(n_embd)});
                }
                const void* refsn[5] = {r_io, block_out, prev_inject, w_norm, xn_f};
                const gpu::metal::Access modesn[5] = {
                    gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R,  gpu::metal::Access::W};
                const size_t sizesn[5] = {r_b, bo_b, inj_b, wn_b, xn_bytes};
                run("q4_gr_norm_stage_f_a1", an, stream, {1u, 4u, 1u}, 256u,
                    {refsn, 5u, true, nullptr, modesn, sizesn});
            } else {
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                                r_b + wn_b + xn_bytes,
                                                4ULL * uint64_t(hc) * uint64_t(n_embd)});
                }
                const void* refsn[3] = {r_io, w_norm, xn_f};
                const gpu::metal::Access modesn[3] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizesn[3] = {r_b, wn_b, xn_bytes};
                run("q4_gr_norm_stage_f_a0", an, stream, {1u, 4u, 1u}, 256u,
                    {refsn, 3u, true, nullptr, modesn, sizesn});
            }

            // Kernel 2B
            const size_t w0_b = down_row_bytes * size_t(eff_w_inj ? hc_lr : n_out);
            const size_t w1_b = eff_w_inj ? (inj_row_bytes * size_t(hc)) : 0ULL;
            Q4Args ad;
            ad.p[0] = w_down;
            ad.p[1] = eff_w_inj;
            ad.p[2] = xn_f;
            ad.p[3] = lo_buf;
            ad.p[4] = eff_out_inj;
            ad.n[0] = n_embd;
            ad.n[2] = hc_lr;
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                            w0_b + w1_b + xn_bytes + lo_bytes + (need_inj ? inj_b : 0ULL),
                                            2ULL * uint64_t(n_out) * uint64_t(hc) * uint64_t(n_embd)});
            }
            const gpu::metal::Access modesd[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesd[5] = {w0_b, w1_b, xn_bytes, lo_bytes, need_inj ? inj_b : 0ULL};
            run("q4_gr_down_q8_0_direct_r1", ad, stream, {uint32_t(n_out), 1u, 1u}, 128u,
                {ad.p, need_inj ? 5u : 4u, true, nullptr, modesd, sizesd});

            // Kernel 2C
            Q4Args au;
            au.p[0] = w_up;
            au.p[1] = lo_buf;
            au.p[2] = xn_f;
            au.p[3] = out_mixed;
            au.p[4] = out_xq;
            au.n[0] = n_embd;
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                            up_b + lo_bytes + xn_bytes + out_b + xq_b,
                                            2ULL * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr)});
            }
            const gpu::metal::Access modesu[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesu[5] = {up_b, lo_bytes, xn_bytes, out_b, xq_b};
            run(out_xq ? "q4_gr_up_q8_0_v2_r1_1" : "q4_gr_up_q8_0_v2_r1_0", au, stream,
                {uint32_t(n_embd / 32), 1u, 1u}, 512u,
                {au.p, out_xq ? 5u : 4u, true, nullptr, modesu, sizesu});
            return true;
        }
    }

    // Single-pass decoupled norm + coalesced Q8_0 GR down/up fast path on Apple10+:
    if (rows >= 5 && rows <= 8 && !do_combine && (n_embd % 256) == 0 && w_down_type == 8 &&
        (w_up_type == 8 || w_up_type == 12 || w_up_type == 14) && gpu::metal::optimize()) {
        const size_t xn_bytes = size_t(rows) * size_t(hc) * size_t(n_embd) * sizeof(uint16_t);
        const size_t part_b = 4ULL * size_t(rows) * size_t(n_out) * size_t(hc);
        const size_t ssg_b = 4ULL * size_t(rows) * size_t(hc);
        const size_t xn_off = 0;
        const size_t part_off = (xn_bytes + 255u) & ~size_t(255u);
        const size_t ssg_off = (part_off + part_b + 255u) & ~size_t(255u);
        if (void* stage_base = g_gr_stage.ensure(stream, ssg_off + ssg_b + 256u)) {
            void* xn_h = static_cast<uint8_t*>(stage_base) + xn_off;
            float* part_r8 = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + part_off);
            float* ssg_r8 = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + ssg_off);

            const size_t r_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
            const size_t bo_b = apply ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
            const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
            const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
            const size_t xq_b = out_xq ? q8_bytes(n_embd, rows) : 0ULL;

            Q4Args an;
            an.p[0] = r_io;
            an.p[1] = block_out;
            an.p[2] = prev_inject;
            an.p[3] = w_norm;
            an.p[4] = xn_h;
            an.p[5] = ssg_r8;
            an.n[0] = n_embd;
            an.f[0] = eps;
            const void* refsn[6] = {r_io, block_out, prev_inject, w_norm, xn_h, ssg_r8};
            const gpu::metal::Access modesn[6] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesn[6] = {r_b, bo_b, apply ? inj_b : 0ULL, wn_b, xn_bytes, ssg_b};
            run(apply ? "q4_gr_norm_stage_h_a1" : "q4_gr_norm_stage_h_a0", an, stream, {uint32_t(rows), 4u, 1u}, 128u,
                {refsn, 6u, true, nullptr, modesn, sizesn});

            const void* wp1 = sep_diff_type ? nullptr : eff_w_inj;
            const int n_rows_down = sep_diff_type ? hc_lr : n_out;
            const size_t w0_b = down_row_bytes * size_t(wp1 ? hc_lr : n_rows_down);
            const size_t w1_b = wp1 ? (down_row_bytes * size_t(hc)) : 0ULL;

            Q4Args a;
            a.p[0] = w_down;
            a.p[1] = wp1;
            a.p[2] = xn_h;
            a.p[6] = part_r8;
            a.n[0] = n_embd;
            a.n[1] = hc;
            a.n[2] = hc_lr;
            a.n[3] = rows;
            a.n[4] = n_out;
            a.n[5] = 0;
            a.n[6] = n_rows_down;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = w0_b + w1_b + xn_bytes + part_b;
                const uint64_t flops = 2ULL * uint64_t(rows) * uint64_t(n_rows_down) * uint64_t(hc) * uint64_t(n_embd);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs[7] = {w_down, wp1, xn_h, nullptr, nullptr, nullptr, part_r8};
            const gpu::metal::Access modes[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes[7] = {w0_b, w1_b, xn_bytes, 0ULL, 0ULL, 0ULL, part_b};
            if (rows == 1) {
                run("q4_gr_down_q8_0_r1_staged", a, stream, {uint32_t(n_rows_down), 4u, 1u}, 32u,
                    {refs, 7u, true, nullptr, modes, sizes});
            } else {
                run("q4_gr_down_q8_0_r8_staged", a, stream, {uint32_t(n_rows_down), 4u, 1u}, 32u,
                    {refs, 7u, true, nullptr, modes, sizes});
            }

            if (sep_diff_type) {
                const int inj_chunk = std::min({rows, 4, tg_max_rows});
                const gpu::metal::Access modes_i[8] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                for (int r0 = 0; r0 < rows; r0 += inj_chunk) {
                    const int m = std::min(inj_chunk, rows - r0);
                    const char* rsuf = (m == 1) ? "_r1" : ((m == 2) ? "_r2" : "_r4");
                    const std::string ki = std::string("q4_gr_fused_down_") + inj_name + rsuf + asuf;
                    float* r_ch = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
                    const float* bo_ch = apply ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
                    const float* pinj_ch = apply ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr;
                    float* part_ch = part_r8 + size_t(r0) * size_t(n_out) * size_t(hc);
                    Q4Args ai;
                    ai.p[0] = eff_w_inj; ai.p[1] = nullptr; ai.p[2] = r_ch; ai.p[3] = bo_ch;
                    ai.p[4] = pinj_ch; ai.p[5] = w_norm; ai.p[6] = part_ch; ai.p[7] = nullptr;
                    ai.n[0] = n_embd; ai.n[1] = hc; ai.n[2] = hc_lr; ai.n[3] = m;
                    ai.n[4] = n_out; ai.n[5] = hc_lr; ai.n[6] = hc; ai.n[7] = 0;
                    ai.f[0] = eps;
                    const size_t wi_b = inj_row_bytes * size_t(hc);
                    const size_t rc_b = 4ULL * size_t(m) * size_t(hc) * size_t(n_embd);
                    const size_t boc_b = apply ? (4ULL * size_t(m) * size_t(n_embd)) : 0ULL;
                    const size_t injc_b = 4ULL * size_t(m) * size_t(hc);
                    const size_t partc_b = 4ULL * size_t(m) * size_t(n_out) * size_t(hc);
                    const void* rfi[8] = {eff_w_inj, nullptr, r_ch, bo_ch, pinj_ch, w_norm, part_ch, nullptr};
                    const size_t szi[8] = {wi_b, 0ULL, rc_b, boc_b, apply ? injc_b : 0ULL, wn_b, partc_b, 0ULL};
                    run(ki.c_str(), ai, stream, {grid_div(size_t(hc), 8u), 4u, 1u}, 128u,
                        {rfi, 8u, true, nullptr, modes_i, szi}, size_t(m) * size_t(n_embd) * sizeof(uint16_t));
                }
            }

            const std::string kname2 = std::string("q4_gr_fused_up_") + up_name + "_r8_mma" + (out_xq ? "_1" : "_0");
            Q4Args a2;
            a2.p[0] = w_up;
            a2.p[1] = part_r8;
            a2.p[2] = ssg_r8;
            a2.p[3] = r_io;
            a2.p[4] = block_out;
            a2.p[5] = prev_inject;
            a2.p[6] = w_norm;
            a2.p[7] = out_mixed;
            a2.p[8] = out_xq;
            a2.p[9] = eff_out_inj;
            a2.n[0] = n_embd;
            a2.n[1] = hc;
            a2.n[2] = hc_lr;
            a2.n[3] = rows;
            a2.n[4] = n_out;
            a2.f[0] = eps;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = up_b + part_b + ssg_b + (apply ? 2ULL * r_b : r_b) + bo_b + wn_b + out_b + xq_b +
                                       (need_inj ? inj_b : 0ULL);
                const uint64_t flops = 2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs2[10] = {w_up, part_r8, ssg_r8, r_io, block_out, prev_inject, w_norm,
                                     out_mixed, out_xq, eff_out_inj};
            const gpu::metal::Access modes2[10] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                apply ? gpu::metal::Access::RW : gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizes2[10] = {up_b, part_b, ssg_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b,
                                       out_b, xq_b, need_inj ? inj_b : 0ULL};
            run(kname2.c_str(), a2, stream, {uint32_t(n_embd / 32), 1u, 1u}, 256u,
                {refs2, 10u, true, nullptr, modes2, sizes2});
            return true;
        }
    }

    // Process rows in chunks of up to max_chunk (<= 4) so wide n_embd reuses the 4-row TG/scratch layout cleanly.
    for (int r0 = 0; r0 < rows; r0 += max_chunk) {
        const int m = std::min(max_chunk, rows - r0);
        float* r_chunk = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
        const float* bo_chunk = apply ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
        const float* pinj_chunk = apply ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr;
        float* mix_chunk = out_mixed + size_t(r0) * size_t(n_embd);
        void* xq_chunk = out_xq ? (static_cast<uint8_t*>(out_xq) + size_t(r0) * size_t(n_embd >> 5) * 36ULL) : nullptr;
        float* oinj_chunk = eff_out_inj ? (eff_out_inj + size_t(r0) * size_t(hc)) : nullptr;

        const size_t down_tg_bytes = size_t(m) * size_t(n_embd) * sizeof(uint16_t);
        const size_t r_b = 4ULL * size_t(m) * size_t(hc) * size_t(n_embd);
        const size_t bo_b = apply ? (4ULL * size_t(m) * size_t(n_embd)) : 0ULL;
        const size_t inj_b = 4ULL * size_t(m) * size_t(hc);
        const size_t part_b = 4ULL * size_t(m) * size_t(n_out) * size_t(hc);
        const size_t ssg_b = 4ULL * size_t(m) * size_t(hc);
        const size_t out_b = 4ULL * size_t(m) * size_t(n_embd);
        const size_t xq_b = xq_chunk ? q8_bytes(n_embd, m) : 0ULL;
        const char* rsuf = (m == 1) ? "_r1" : ((m == 2) ? "_r2" : "_r4");

        auto launch_down = [&](const char* wname, size_t w_rb, const void* wp0, const void* wp1,
                               size_t wp0_rows, size_t wp1_rows, int row_base, int n_rows_this, bool write_ssg) {
            const std::string kname = std::string("q4_gr_fused_down_") + wname + rsuf + asuf;
            Q4Args a;
            a.p[0] = wp0;
            a.p[1] = wp1;
            a.p[2] = r_chunk;
            a.p[3] = bo_chunk;
            a.p[4] = pinj_chunk;
            a.p[5] = w_norm;
            a.p[6] = part_buf;
            a.p[7] = write_ssg ? ssg_buf : nullptr;
            a.n[0] = n_embd;
            a.n[1] = hc;
            a.n[2] = hc_lr;
            a.n[3] = m;
            a.n[4] = n_out;
            a.n[5] = row_base;
            a.n[6] = n_rows_this;
            a.n[7] = write_ssg ? 1 : 0;
            a.f[0] = eps;

            const size_t w0_b = w_rb * wp0_rows;
            const size_t w1_b = wp1 ? (w_rb * wp1_rows) : 0ULL;
            if (do_combine) {
                a.p[8] = moe_combine->sh_fo;
                a.p[9] = moe_combine->sg;
                a.p[10] = moe_combine->moe_d;
                a.p[11] = moe_combine->moe_w;
                a.n[8] = moe_combine->n_used;
                const size_t d_b = 4ULL * size_t(m) * size_t(moe_combine->n_used) * size_t(n_embd);
                const size_t mw_b = 4ULL * size_t(m) * size_t(moe_combine->n_used);
                const size_t sg_b = 4ULL * size_t(m);
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    const uint64_t bytes = w0_b + w1_b + r_b + bo_b + d_b + mw_b + sg_b + wn_b + part_b +
                                           (write_ssg ? (ssg_b + bo_b) : 0ULL);
                    const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n_rows_this) * uint64_t(hc) * uint64_t(n_embd);
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
                }
                const void* refs[12] = {wp0, wp1, r_chunk, write_ssg ? bo_chunk : nullptr, pinj_chunk, w_norm,
                                        part_buf, write_ssg ? ssg_buf : nullptr,
                                        moe_combine->sh_fo, moe_combine->sg, moe_combine->moe_d, moe_combine->moe_w};
                const gpu::metal::Access modes[12] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    write_ssg ? gpu::metal::Access::W : gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
                const size_t sizes[12] = {w0_b, w1_b, r_b, write_ssg ? bo_b : 0ULL, inj_b, wn_b, part_b,
                                          write_ssg ? ssg_b : 0ULL, bo_b, sg_b, d_b, mw_b};
                run(kname.c_str(), a, stream, {grid_div(size_t(n_rows_this), 8u), 4u, 1u}, 128u,
                    {refs, 12u, true, nullptr, modes, sizes}, down_tg_bytes);
                return;
            }
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = w0_b + w1_b + r_b + bo_b + wn_b + part_b + (write_ssg ? ssg_b : 0ULL);
                const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n_rows_this) * uint64_t(hc) * uint64_t(n_embd);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs[8] = {wp0, wp1, r_chunk, bo_chunk, pinj_chunk, w_norm, part_buf,
                                   write_ssg ? ssg_buf : nullptr};
            const gpu::metal::Access modes[8] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizes[8] = {w0_b, w1_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b, part_b,
                                     write_ssg ? ssg_b : 0ULL};
            run(kname.c_str(), a, stream, {grid_div(size_t(n_rows_this), 8u), 4u, 1u}, 128u,
                {refs, 8u, true, nullptr, modes, sizes}, down_tg_bytes);
        };

        if (!sep_diff_type) {
            const size_t wp0_rows = eff_w_inj ? size_t(hc_lr) : size_t(n_out);
            const size_t wp1_rows = eff_w_inj ? size_t(hc) : 0ULL;
            launch_down(down_name, down_row_bytes, w_down, eff_w_inj, wp0_rows, wp1_rows, 0, n_out, true);
        } else {
            launch_down(down_name, down_row_bytes, w_down, nullptr, size_t(hc_lr), 0ULL, 0, hc_lr, true);
            launch_down(inj_name, inj_row_bytes, eff_w_inj, nullptr, size_t(hc), 0ULL, hc_lr, hc, false);
        }

        // Kernel 2: fused scale/reduce -> TG lo + out_inj + w_up GEMV + optional r_io write + gated mean + optional Q8_1
        // Dispatched with grid.y = m (1 row/TG) for high occupancy (64*m TGs) and 4x lower register pressure.
        const bool use_up_w512 = (w_up_type == 8 && gpu::metal::optimize());
        const std::string kname2 = use_up_w512
            ? (std::string("q4_gr_fused_up_q8_0_r1_w512") + (xq_chunk ? "_1" : "_0"))
            : (std::string("q4_gr_fused_up_") + up_name + "_r1" + (xq_chunk ? "_1" : "_0"));
        Q4Args a2;
        a2.p[0] = w_up;
        a2.p[1] = part_buf;
        a2.p[2] = ssg_buf;
        a2.p[3] = r_chunk;
        a2.p[4] = bo_chunk;
        a2.p[5] = pinj_chunk;
        a2.p[6] = w_norm;
        a2.p[7] = mix_chunk;
        a2.p[8] = xq_chunk;
        a2.p[9] = oinj_chunk;
        a2.n[0] = n_embd;
        a2.n[1] = hc;
        a2.n[2] = hc_lr;
        a2.n[3] = m;
        a2.n[4] = n_out;
        a2.f[0] = eps;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = up_b + part_b + ssg_b + (apply ? 2ULL * r_b : r_b) + bo_b + wn_b + out_b + xq_b +
                                   (need_inj ? inj_b : 0ULL);
            const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
        }
        const void* refs2[10] = {w_up, part_buf, ssg_buf, r_chunk, bo_chunk, pinj_chunk, w_norm,
                                 mix_chunk, xq_chunk, oinj_chunk};
        const gpu::metal::Access modes2[10] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            apply ? gpu::metal::Access::RW : gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes2[10] = {up_b, part_b, ssg_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b,
                                   out_b, xq_b, need_inj ? inj_b : 0ULL};
        run(kname2.c_str(), a2, stream, {uint32_t(n_embd / 32), uint32_t(m), 1u}, use_up_w512 ? 512u : 256u,
            {refs2, 10u, true, nullptr, modes2, sizes2});
    }
    return true;
}

namespace {

struct Q4EpilogueArgs {
    const void* p[10]{};
    int64_t tap_stride = 0;
    int n[6]{};
};
static_assert(sizeof(Q4EpilogueArgs) == 112);

const std::string& epilogue_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_EPILOGUE_SOURCE);
    return src;
}

}  // namespace

void q4_router_plus_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                           const float* xn, float* rl_out, float* sg_out,
                           int n_embd, int n_expert, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_expert <= 0) return;
    if (!w_gate || !w_sh_gate || !xn || !rl_out || !sg_out) {
        throw std::invalid_argument("q4_router_plus_shgate: null pointer");
    }
    Q4EpilogueArgs a;
    a.p[0] = w_gate;
    a.p[1] = w_sh_gate;
    a.p[2] = xn;
    a.p[3] = rl_out;
    a.p[4] = sg_out;
    a.n[0] = n_embd;
    a.n[1] = n_expert;
    a.n[2] = rows;
    a.n[3] = gate_is_bf16 ? 1 : 0;

    const size_t wg_b = (gate_is_bf16 ? 2ULL : 4ULL) * size_t(n_expert) * size_t(n_embd);
    const size_t wsh_b = 4ULL * size_t(n_embd);
    const size_t xn_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t rl_b = 4ULL * size_t(rows) * size_t(n_expert);
    const size_t sg_b = 4ULL * size_t(rows);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(wg_b + wsh_b + xn_b + rl_b + sg_b),
                                    2ULL * uint64_t(rows) * uint64_t(n_expert + 1) * uint64_t(n_embd)});
    }
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {wg_b, wsh_b, xn_b, rl_b, sg_b};
    metal_detail::dispatch("poly_qwen4_epilogue", epilogue_source(), "q4_router_plus_shgate_kernel", a, stream,
                           {uint32_t(n_expert + 1), (rows >= 2 && rows <= 8) ? 1u : uint32_t(rows), 1u}, 128u,
                           {a.p, 5u, true, nullptr, modes, sizes});
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_used <= 0 || hc <= 0) return;
    if (!r || !fo || !sg || !d || !w || !inject) {
        throw std::invalid_argument("q4_moe_combine_gr_write: null pointer");
    }
    Q4EpilogueArgs a;
    a.p[0] = r;
    a.p[1] = fo;
    a.p[2] = sg;
    a.p[3] = d;
    a.p[4] = w;
    a.p[5] = down_scale;
    a.p[6] = ids;
    a.p[7] = inject;
    a.p[8] = tap_out;
    a.tap_stride = tap_stride;
    a.n[0] = n_embd;
    a.n[1] = n_used;
    a.n[2] = hc;
    a.n[3] = rows;

    const size_t r_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t fo_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t sg_b = 4ULL * size_t(rows);
    const size_t d_b = 4ULL * size_t(rows) * size_t(n_used) * size_t(n_embd);
    const size_t w_b = 4ULL * size_t(rows) * size_t(n_used);
    const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
    const size_t tap_b = tap_out ? 4ULL * ((size_t(rows - 1) * size_t(tap_stride)) + size_t(n_embd)) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    uint64_t(2ULL * r_b + fo_b + sg_b + d_b + w_b + inj_b + tap_b),
                                    uint64_t(rows) * uint64_t(n_embd) * uint64_t(2 * n_used + 2 * hc)});
    }
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W};
    const size_t sizes[9] = {r_b, fo_b, sg_b, d_b, w_b, 0ULL, ids ? w_b : 0ULL, inj_b, tap_b};
    const char* kname = tap_out ? "q4_moe_combine_gr_write_1" : "q4_moe_combine_gr_write_0";
    metal_detail::dispatch("poly_qwen4_epilogue", epilogue_source(), kname, a, stream,
                           {grid_div(size_t(n_embd), 32u), uint32_t(rows), 1u}, 32u,
                           {a.p, tap_out ? 9u : 8u, true, nullptr, modes, sizes});
}

namespace {

struct Q4KvSeqsArgs {
    const void* p[8]{};
    void* k_data[32]{};
    void* k_scales[32]{};
    void* v_data[32]{};
    void* v_scales[32]{};
    int n_rows = 0, kv_elems = 0, n_head = 0, n_kv = 0, splits = 1, is_q8 = 0, sel_cap = 0, pad0 = 0;
    float scale = 0.0f, pad1 = 0.0f;
};
static_assert(sizeof(Q4KvSeqsArgs) == 1128);

void* q4_attend_seqs_scratch(size_t& out_floats) {
    static void* scratch = nullptr;
    static bool tried = false;
    constexpr size_t kSplitFloats = size_t(4) << 20;
    if (!tried) {
        tried = true;
        if (gpu::malloc_device_raw(&scratch, kSplitFloats * 4ULL) != gpu::kSuccess) scratch = nullptr;
    }
    out_floats = kSplitFloats;
    return scratch;
}

}  // namespace

void q4_kv_store_seqs_metal(const float* k, const float* v, const Q4MetalKvSeqs& seqs, const long long* at,
                            int kv_elems, void* stream) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || kv_elems <= 0) return;
    if (seqs.is_q8 && (kv_elems % 32) != 0) throw std::invalid_argument("q4_kv_store_seqs_metal: kv_elems % 32");
    Q4KvSeqsArgs a;
    a.p[0] = k;
    a.p[1] = v;
    a.p[2] = at;
    a.n_rows = seqs.n_rows;
    a.kv_elems = kv_elems;
    a.is_q8 = seqs.is_q8;

    const void* refs[136]{};
    gpu::metal::Access modes[136]{};
    size_t sizes[136]{};
    size_t nr = 0;
    const size_t in_b = 4ULL * size_t(seqs.n_rows) * size_t(kv_elems);
    refs[nr] = k; modes[nr] = gpu::metal::Access::R; sizes[nr++] = in_b;
    refs[nr] = v; modes[nr] = gpu::metal::Access::R; sizes[nr++] = in_b;
    refs[nr] = at; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(seqs.n_rows);
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        if (r == 0 || seqs.k_data[r] != seqs.k_data[r - 1]) {
            refs[nr] = seqs.k_data[r]; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
            refs[nr] = seqs.v_data[r]; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
            if (seqs.is_q8) {
                refs[nr] = seqs.k_scales[r]; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
                refs[nr] = seqs.v_scales[r]; modes[nr] = gpu::metal::Access::W; sizes[nr++] = 0ULL;
            }
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t out_b = seqs.is_q8 ? (uint64_t(kv_elems / 32) * 34ULL * uint64_t(seqs.n_rows) * 2ULL)
                                          : (2ULL * uint64_t(kv_elems) * uint64_t(seqs.n_rows) * 2ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, 2ULL * uint64_t(in_b) + out_b, 0ULL});
    }
    run("q4_kv_store_seqs_kernel", a, stream,
        {uint32_t((kv_elems + 31) / 32), uint32_t(seqs.n_rows), 2u}, 32u,
        {refs, nr, true, nullptr, modes, sizes});
}

bool q4_attend_seqs_256_metal(const float* q, const Q4MetalKvSeqs& seqs, const long long* at, int max_room,
                              float* out, const float* qg, void* q8_out, int n_head, int n_kv, float scale,
                              void* stream) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || n_kv <= 0 || (n_head % n_kv) != 0) return false;
    if (!q || !at || (!out && !q8_out)) return false;

    size_t kSplitFloats = 0;
    void* scratch = q4_attend_seqs_scratch(kSplitFloats);
    if (!scratch) return false;

    const int64_t keys = std::max<int64_t>(max_room / 2, 1);
    int splits = 1;
    if (keys >= 64) {
        splits = int(std::min<int64_t>((keys + 127) / 128, 32));
        splits = int(std::min<size_t>(size_t(splits), kSplitFloats / (size_t(seqs.n_rows) * size_t(n_head) * 258ULL)));
        splits = std::max(splits, 1);
    }

    const int per_kv = n_head / n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int nh_tile = std::min(per_kv, 4);
    const int groups = (splits > 1) ? 4 : 2;
    const size_t shared = (size_t(groups) * size_t(nh_tile) * 258ULL * 4ULL + 31ULL) / 16ULL * 16ULL;

    Q4KvSeqsArgs a;
    a.p[0] = q;
    a.p[1] = qg;
    a.p[2] = at;
    a.p[3] = scratch;
    a.p[4] = out;
    a.p[5] = q8_out;
    a.n_rows = seqs.n_rows;
    a.kv_elems = n_kv * 256;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.splits = splits;
    a.is_q8 = seqs.is_q8;
    a.scale = scale;

    const void* refs1[136]{};
    gpu::metal::Access modes1[136]{};
    size_t sizes1[136]{};
    size_t nr1 = 0;
    const size_t q_b = 4ULL * size_t(seqs.n_rows) * size_t(n_head) * 256ULL;
    const size_t at_b = 16ULL * size_t(seqs.n_rows);
    const size_t scr_b = 4ULL * size_t(splits) * size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    refs1[nr1] = q;       modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = q_b;
    refs1[nr1] = at;      modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = at_b;
    refs1[nr1] = scratch; modes1[nr1] = gpu::metal::Access::W; sizes1[nr1++] = scr_b;
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        if (r == 0 || seqs.k_data[r] != seqs.k_data[r - 1]) {
            refs1[nr1] = seqs.k_data[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            refs1[nr1] = seqs.v_data[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            if (seqs.is_q8) {
                refs1[nr1] = seqs.k_scales[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
                refs1[nr1] = seqs.v_scales[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            }
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_bytes = seqs.is_q8 ? (uint64_t(keys) * uint64_t(n_kv) * 272ULL * 2ULL * uint64_t(seqs.n_rows))
                                             : (4ULL * uint64_t(keys) * uint64_t(n_kv) * 256ULL * uint64_t(seqs.n_rows));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_bytes,
                                    4ULL * uint64_t(seqs.n_rows) * uint64_t(n_head) * uint64_t(keys) * 256ULL});
    }
    const char* k1 = seqs.is_q8 ? "q4_attend_seqs_256_q8" : "q4_attend_seqs_256_f16";
    run(k1, a, stream, {uint32_t(n_kv * n_gqa), uint32_t(seqs.n_rows), uint32_t(splits)},
        uint32_t(32 * groups), {refs1, nr1, true, nullptr, modes1, sizes1}, shared);

    const bool do_q8 = (q8_out != nullptr);
    const size_t qg_b = qg ? (2ULL * q_b) : 0ULL;
    const size_t q8_b = do_q8 ? q8_bytes(n_head * 256, seqs.n_rows) : 0ULL;
    const void* refs2[4] = {scratch, qg, do_q8 ? static_cast<const void*>(q8_out) : static_cast<const void*>(out), nullptr};
    const gpu::metal::Access modes2[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes2[4] = {scr_b, qg_b, do_q8 ? q8_b : q_b, 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, scr_b + qg_b + (do_q8 ? q8_b : q_b), 0ULL});
    }
    const char* k2 = do_q8 ? "q4_attend_seqs_join_sig_q8_1" : "q4_attend_seqs_join_sig_q8_0";
    run(k2, a, stream, {uint32_t(n_head), uint32_t(seqs.n_rows), 1u}, 256u,
        {refs2, 3u, true, nullptr, modes2, sizes2});
    return true;
}

bool q4_attend_seqs_256_qsa_metal(const float* q, const Q4MetalKvSeqs& seqs, const int32_t* sel_ids, int sel_cap,
                                  const int32_t* sel_count, int max_sel, float* out, const float* qg, void* q8_out,
                                  int n_head, int n_kv, float scale, void* stream) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || n_kv <= 0 || (n_head % n_kv) != 0) return false;
    if (!q || !sel_ids || !sel_count || sel_cap <= 0 || (!out && !q8_out)) return false;

    size_t kSplitFloats = 0;
    void* scratch = q4_attend_seqs_scratch(kSplitFloats);
    if (!scratch) return false;

    const int64_t keys = std::max<int64_t>(max_sel, 1);
    int splits = 1;
    if (keys >= 64) {
        splits = int(std::min<int64_t>((keys + 127) / 128, 32));
        splits = int(std::min<size_t>(size_t(splits), kSplitFloats / (size_t(seqs.n_rows) * size_t(n_head) * 258ULL)));
        splits = std::max(splits, 1);
    }

    const int per_kv = n_head / n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int nh_tile = std::min(per_kv, 4);
    const int groups = (splits > 1) ? 4 : 2;
    const size_t shared = (size_t(groups) * size_t(nh_tile) * 258ULL * 4ULL + 31ULL) / 16ULL * 16ULL;

    Q4KvSeqsArgs a;
    a.p[0] = q;
    a.p[1] = qg;
    a.p[3] = scratch;
    a.p[4] = out;
    a.p[5] = q8_out;
    a.p[6] = sel_ids;
    a.p[7] = sel_count;
    a.n_rows = seqs.n_rows;
    a.kv_elems = n_kv * 256;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.splits = splits;
    a.is_q8 = seqs.is_q8;
    a.sel_cap = sel_cap;
    a.scale = scale;

    const void* refs1[138]{};
    gpu::metal::Access modes1[138]{};
    size_t sizes1[138]{};
    size_t nr1 = 0;
    const size_t q_b = 4ULL * size_t(seqs.n_rows) * size_t(n_head) * 256ULL;
    const size_t ids_b = 4ULL * size_t(seqs.n_rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(seqs.n_rows);
    const size_t scr_b = 4ULL * size_t(splits) * size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    refs1[nr1] = q;         modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = q_b;
    refs1[nr1] = sel_ids;   modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = ids_b;
    refs1[nr1] = sel_count; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = cnt_b;
    refs1[nr1] = scratch;   modes1[nr1] = gpu::metal::Access::W; sizes1[nr1++] = scr_b;
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        if (r == 0 || seqs.k_data[r] != seqs.k_data[r - 1]) {
            refs1[nr1] = seqs.k_data[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            refs1[nr1] = seqs.v_data[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            if (seqs.is_q8) {
                refs1[nr1] = seqs.k_scales[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
                refs1[nr1] = seqs.v_scales[r]; modes1[nr1] = gpu::metal::Access::R; sizes1[nr1++] = 0ULL;
            }
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_bytes = seqs.is_q8 ? (uint64_t(keys) * uint64_t(n_kv) * 272ULL * 2ULL * uint64_t(seqs.n_rows))
                                             : (4ULL * uint64_t(keys) * uint64_t(n_kv) * 256ULL * uint64_t(seqs.n_rows));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_bytes + ids_b,
                                    4ULL * uint64_t(seqs.n_rows) * uint64_t(n_head) * uint64_t(keys) * 256ULL});
    }
    const char* k1 = seqs.is_q8 ? "q4_attend_seqs_256_qsa_q8" : "q4_attend_seqs_256_qsa_f16";
    run(k1, a, stream, {uint32_t(n_kv * n_gqa), uint32_t(seqs.n_rows), uint32_t(splits)},
        uint32_t(32 * groups), {refs1, nr1, true, nullptr, modes1, sizes1}, shared);

    const bool do_q8 = (q8_out != nullptr);
    const size_t qg_b = qg ? (2ULL * q_b) : 0ULL;
    const size_t q8_b = do_q8 ? q8_bytes(n_head * 256, seqs.n_rows) : 0ULL;
    const void* refs2[4] = {scratch, qg, do_q8 ? static_cast<const void*>(q8_out) : static_cast<const void*>(out), nullptr};
    const gpu::metal::Access modes2[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes2[4] = {scr_b, qg_b, do_q8 ? q8_b : q_b, 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, scr_b + qg_b + (do_q8 ? q8_b : q_b), 0ULL});
    }
    const char* k2 = do_q8 ? "q4_attend_seqs_join_sig_q8_1" : "q4_attend_seqs_join_sig_q8_0";
    run(k2, a, stream, {uint32_t(n_head), uint32_t(seqs.n_rows), 1u}, 256u,
        {refs2, 3u, true, nullptr, modes2, sizes2});
    return true;
}

void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    Q4Args a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = hist;
    a.p[4] = ro_in;
    a.p[5] = hidden;
    a.n[0] = channels;
    a.n[1] = conv_k;
    a.n[2] = dil;
    a.n[3] = rows;
    const size_t row_b = 4ULL * size_t(rows) * size_t(channels);
    const void* refs[6] = {conv_in, gated, w_conv, hist, ro_in, hidden};
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t sizes[6] = {row_b, row_b, 4ULL * size_t(channels) * size_t(conv_k),
                             4ULL * size_t(channels) * size_t(hlen), row_b, row_b};
    run("q4_ple_conv_res_ro_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {refs, 6u, true, nullptr, modes, sizes});
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    uint64_t path_bits = 0;
    if (path) {
        for (int i = 0; i < std::min(n_keep, 8); ++i) {
            path_bits |= (uint64_t(uint8_t(path->idx[i])) << uint(i * 8));
        }
    }
    Q4Args a;
    a.p[0] = ro_in;
    a.p[1] = hist;
    a.pos = static_cast<int64_t>(path_bits);
    a.n[0] = channels;
    a.n[1] = hlen;
    a.n[2] = n_keep;
    a.n[3] = path ? 1 : 0;
    const void* refs[2] = {ro_in, hist};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[2] = {0ULL, 4ULL * size_t(channels) * size_t(hlen)};
    run("q4_ple_hist_commit_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {refs, 2u, true, nullptr, modes, sizes});
}

void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a_vec, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = ro_raw_qkv;
    a.p[5] = ro_qkv;
    a.p[6] = ro_alpha;
    a.p[7] = ro_beta;
    a.p[8] = dt;
    a.p[9] = a_vec;
    a.p[10] = state;
    a.p[11] = out;
    a.p[12] = o_norm;
    a.p[13] = out_xq;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.f[0] = eps;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    const void* refs1[10] = {qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec};
    const gpu::metal::Access modes1[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes1[10] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b, vh_b, vh_b};
    run("q4_gdn_conv_l2_gates_ro_kernel", a, stream, {uint32_t(conv_heads + 1), 1u, 1u}, uint32_t(s_dim),
        {refs1, 10u, true, nullptr, modes1, sizes1});

    const uint32_t blocks = uint32_t(v_heads * (s_dim / 4));
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, st_b + qkv_b + 2ULL * ab_b + out_b,
                                    6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    const void* refs2[5] = {ro_qkv, ro_alpha, ro_beta, state, out};
    const gpu::metal::Access modes2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes2[5] = {qkv_b, ab_b, ab_b, st_b, out_b};
    run("q4_gdn_state_reg_ro_128_kernel", a, stream, {blocks, 1u, 1u}, 128u,
        {refs2, 5u, true, nullptr, modes2, sizes2});

    // Reuse existing q4_gdn_out_sigmoid_quant_kernel (expects o_norm at p[10], out at p[11], out_xq at p[12]).
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qg_b + out_b + on_b + (out_xq ? xq_b : out_b),
                                    4ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    const void* refs3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access modes3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          out_xq ? gpu::metal::Access::R : gpu::metal::Access::RW,
                                          gpu::metal::Access::W};
    const size_t sizes3[4] = {qg_b, on_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {refs3, out_xq ? 4u : 3u, true, nullptr, modes3, sizes3});
}

namespace {

bool same_gdn_ro_layers(const std::vector<Q4GdnRoLayer>& cached,
                        const Q4GdnRoLayer* cur, int n_layers) noexcept {
    if (static_cast<int>(cached.size()) != n_layers) return false;
    for (int i = 0; i < n_layers; ++i) {
        const Q4GdnRoLayer& a = cached[size_t(i)];
        const Q4GdnRoLayer& b = cur[i];
        if (a.past != b.past || a.state != b.state || a.raw_qkv != b.raw_qkv ||
            a.qkv != b.qkv || a.alpha != b.alpha || a.beta != b.beta) {
            return false;
        }
    }
    return true;
}

bool same_kv_compact_layers(const std::vector<Q4KvCompactLayer>& cached,
                            const Q4KvCompactLayer* cur, int n_layers) noexcept {
    if (static_cast<int>(cached.size()) != n_layers) return false;
    for (int i = 0; i < n_layers; ++i) {
        const Q4KvCompactLayer& a = cached[size_t(i)];
        const Q4KvCompactLayer& b = cur[i];
        if (a.k_primary != b.k_primary || a.v_primary != b.v_primary ||
            a.k_aux != b.k_aux || a.v_aux != b.v_aux ||
            a.k_q4 != b.k_q4 || a.v_q4 != b.v_q4) {
            return false;
        }
    }
    return true;
}

template <class Entry>
struct MappedLayerTableCache {
    std::mutex mu;
    const Entry* src = nullptr;
    int n = 0;
    std::vector<Entry> host_copy;
    void* dev_tbl = nullptr;
    size_t cap = 0;
    void* sole_stream = nullptr;
    bool multi_stream = false;
    bool pinned_by_capture = false;
    bool has_host_mapped = false;
    std::vector<void*> retired;
    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;

    ~MappedLayerTableCache() {
        if (dev_tbl || !retired.empty()) {
            (void) gpu::device_synchronize();
            if (dev_tbl) (void) gpu::free_device(dev_tbl);
            for (void* p : retired) (void) gpu::free_device(p);
        }
    }

    void invalidate() noexcept {
        host_copy.clear();
        src = nullptr;
        n = 0;
        has_host_mapped = false;
    }

    Entry* prepare_write(int n_layers, void* stream, bool capturing, const char* fn_name) {
        invalidate();
        const size_t need = size_t(n_layers) * sizeof(Entry);
        const size_t alloc_b = std::max<size_t>(need, 64ULL * sizeof(Entry));
        if (!capturing) {
            if (dev_tbl != nullptr || !retired.empty()) {
                if (multi_stream || (dev_tbl != nullptr && sole_stream != stream)) {
                    (void) gpu::device_synchronize();
                } else {
                    (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
                }
            }
            for (void* p : retired) (void) gpu::free_device(p);
            retired.clear();
            if (dev_tbl && (cap < need || pinned_by_capture)) {
                (void) gpu::free_device(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            if (!dev_tbl) {
                void* p = nullptr;
                if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                    throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
                }
                dev_tbl = p;
                cap = alloc_b;
                pinned_by_capture = false;
            }
        } else {
            if (dev_tbl != nullptr) {
                retired.push_back(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            void* p = nullptr;
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
            }
            dev_tbl = p;
            cap = alloc_b;
        }
        sole_stream = stream;
        multi_stream = false;
        auto* dst = static_cast<Entry*>(gpu::host_view(dev_tbl));
        if (!dst) {
            throw std::runtime_error(std::string(fn_name) + ": Metal table has no host_view");
        }
        return dst;
    }

    void note_use(void* stream, bool capturing) noexcept {
        if (capturing) {
            pinned_by_capture = true;
        }
        if (sole_stream != stream) {
            multi_stream = true;
        }
    }
};

}  // namespace

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream) {
    if (n_layers <= 0 || n_keep <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    const auto* h_layers = static_cast<const Q4GdnRoLayer*>(gpu::host_view(d_layers));
    if (!h_layers) throw std::runtime_error("q4_gdn_commit_all_layers: d_layers has no Metal host_view");

    static MappedLayerTableCache<Q4GdnRoLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == d_layers && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_gdn_ro_layers(cache.host_copy, h_layers, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "q4_gdn_commit_all_layers");
        auto map_f = [&](float* ptr) -> float* {
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return static_cast<float*>(m);
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(1u + size_t(n_layers) * 6u);
        cache.modes.reserve(1u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].past    = map_f(h_layers[i].past);
            dst[i].state   = map_f(h_layers[i].state);
            dst[i].raw_qkv = map_f(h_layers[i].raw_qkv);
            dst[i].qkv     = map_f(h_layers[i].qkv);
            dst[i].alpha   = map_f(h_layers[i].alpha);
            dst[i].beta    = map_f(h_layers[i].beta);
            cache.refs.push_back(h_layers[i].past);    cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].state);   cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].raw_qkv); cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].qkv);     cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].alpha);   cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].beta);    cache.modes.push_back(gpu::metal::Access::R);
        }
        cache.src = d_layers;
        cache.n = n_layers;
        cache.host_copy.assign(h_layers, h_layers + n_layers);
    }
    cache.note_use(stream, capturing);

    uint64_t path_bits = 0;
    if (path) {
        for (int i = 0; i < std::min(n_keep, 8); ++i) {
            path_bits |= (uint64_t(uint8_t(path->idx[i])) << uint(i * 8));
        }
    }
    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4Args a;
    a.p[0] = cache.dev_tbl;
    a.pos = static_cast<int64_t>(path_bits);
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = n_keep;
    a.n[4] = state_blocks;
    a.n[5] = path ? 1 : 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t st_b = 4ULL * uint64_t(n_layers) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(n_layers) * uint64_t(n_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    run("q4_gdn_commit_all_layers_kernel", a, stream,
        {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), 1u}, 128u,
        {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr});
}

void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const SeqStates& conv, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a_vec, const SeqStates& delta,
                                 const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads, int k_heads,
                                 int total_rows, float eps, void* stream) {
    if (total_rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires s_dim == 128");
    const int n_seqs = conv.n;
    if (n_seqs < 1 || n_seqs > 16 || delta.n != n_seqs)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires 1..16 sequences");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: quantized path requires d_inner % 32 == 0");

    for (int si = 0; si < n_seqs; ++si) {
        if (conv.first[si] != delta.first[si] || conv.rows[si] != delta.rows[si] ||
            conv.first[si] < 0 || conv.rows[si] < 1 || conv.first[si] + conv.rows[si] > total_rows ||
            !conv.state[si] || !delta.state[si]) {
            throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: invalid sequence span or state pointer");
        }
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;

    Q4GdnSeqsArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = ro_qkv;
    a.p[4] = ro_alpha;
    a.p[5] = ro_beta;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    a.p[9] = ro_raw_qkv;
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = n_seqs;
    a.conv_dim = conv_dim;
    a.eps = eps;

    // 1) Read-only Conv4+SiLU + Q/K L2 norm + alpha/beta gates + raw/qkv/ab stash
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = conv.state[si];
        a.first[si] = conv.first[si];
        a.rows[si] = conv.rows[si];
    }
    {
        const void* r1[32]{};
        gpu::metal::Access m1[32]{};
        size_t s1[32]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r1[cnt] = ptr; m1[cnt] = acc; s1[cnt] = sz; ++cnt;
        };
        add(qkv_gate, gpu::metal::Access::R, qg_b);
        add(beta_alpha, gpu::metal::Access::R, ba_b);
        add(conv_w, gpu::metal::Access::R, cw_b);
        add(ro_qkv, gpu::metal::Access::W, qkv_b);
        add(ro_raw_qkv, gpu::metal::Access::W, qkv_b);
        add(ro_alpha, gpu::metal::Access::W, gate_b);
        add(ro_beta, gpu::metal::Access::W, gate_b);
        add(dt, gpu::metal::Access::R, head_b);
        add(a_vec, gpu::metal::Access::R, head_b);
        for (int si = 0; si < n_seqs; ++si) add(conv.state[si], gpu::metal::Access::R, past_b);
        run("q4_gdn_conv_l2_gates_ro_seqs_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(n_seqs), 1u}, uint32_t(s_dim),
            {r1, cnt, true, nullptr, m1, s1});
    }

    // 2) Read-only register-resident GDN state recurrence across all sequences
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = delta.state[si];
    }
    {
        const void* r2[24]{};
        gpu::metal::Access m2[24]{};
        size_t s2[24]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r2[cnt] = ptr; m2[cnt] = acc; s2[cnt] = sz; ++cnt;
        };
        add(ro_qkv, gpu::metal::Access::R, qkv_b);
        add(ro_alpha, gpu::metal::Access::R, gate_b);
        add(ro_beta, gpu::metal::Access::R, gate_b);
        add(out, gpu::metal::Access::W, out_b);
        for (int si = 0; si < n_seqs; ++si) add(delta.state[si], gpu::metal::Access::R, state_b);
        run("q4_gdn_state_reg_ro_128_seqs_kernel", a, stream,
            {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1u}, 128u,
            {r2, cnt, true, nullptr, m2, s2});
    }

    // 3) Per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                      out_xq ? gpu::metal::Access::R : gpu::metal::Access::RW,
                                      gpu::metal::Access::W};
    const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(total_rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
}

namespace {

struct Q4GdnCommitSeqsArgs {
    const void* layers = nullptr;
    float* seq_state[16]{};
    int first[16]{};
    int keep[16]{};
    int n_layers = 0, n_seqs = 0, v_heads = 0, k_heads = 0, state_blocks = 0, pad0 = 0;
};
static_assert(sizeof(Q4GdnCommitSeqsArgs) == 288);

}  // namespace

void q4_gdn_commit_seqs_all_layers(const Q4GdnRoSeqLayer* h_layers, int n_layers, float* const* seq_states,
                                   const int* first, const int* keep, int n_seqs,
                                   int s_dim, int v_heads, int k_heads, void* stream) {
    if (n_layers <= 0 || n_seqs <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: requires s_dim == 128");
    if (n_seqs > 16) throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: n_seqs > 16");
    if (!h_layers || !seq_states || !first || !keep)
        throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: null arg");

    struct MappedSeqRoCache {
        int n = 0;
        const float* raw0 = nullptr;
        uint64_t past0_off = ~uint64_t(0);
        void* dev_tbl = nullptr;
        size_t cap = 0;
        std::vector<const void*> base_res;
        std::vector<gpu::metal::Access> base_modes;
    };
    static MappedSeqRoCache cache;
    if (cache.n != n_layers || cache.raw0 != h_layers[0].raw_qkv || cache.past0_off != h_layers[0].past_off ||
        !cache.dev_tbl) {
        const size_t need = size_t(n_layers) * sizeof(Q4GdnRoSeqLayer);
        if (!cache.dev_tbl || cache.cap < need) {
            void* p = nullptr;
            const size_t alloc_b = std::max<size_t>(need, 64ULL * sizeof(Q4GdnRoSeqLayer));
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess)
                throw std::runtime_error("q4_gdn_commit_seqs_all_layers: Metal table alloc failed");
            cache.dev_tbl = p;
            cache.cap = alloc_b;
        }
        auto map_f = [](float* ptr) -> float* {
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            return static_cast<float*>(m);
        };
        auto* dst = static_cast<Q4GdnRoSeqLayer*>(gpu::host_view(cache.dev_tbl));
        cache.base_res.clear();
        cache.base_modes.clear();
        cache.base_res.push_back(cache.dev_tbl);
        cache.base_modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].past_off  = h_layers[i].past_off;
            dst[i].state_off = h_layers[i].state_off;
            dst[i].raw_qkv   = map_f(h_layers[i].raw_qkv);
            dst[i].qkv       = map_f(h_layers[i].qkv);
            dst[i].alpha     = map_f(h_layers[i].alpha);
            dst[i].beta      = map_f(h_layers[i].beta);
            cache.base_res.push_back(h_layers[i].raw_qkv); cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].qkv);     cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].alpha);   cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].beta);    cache.base_modes.push_back(gpu::metal::Access::R);
        }
        cache.n = n_layers;
        cache.raw0 = h_layers[0].raw_qkv;
        cache.past0_off = h_layers[0].past_off;
    }

    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4GdnCommitSeqsArgs a;
    a.layers = cache.dev_tbl;
    a.n_layers = n_layers;
    a.n_seqs = n_seqs;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.state_blocks = state_blocks;

    std::vector<const void*> res = cache.base_res;
    std::vector<gpu::metal::Access> modes = cache.base_modes;
    res.reserve(res.size() + size_t(n_seqs));
    modes.reserve(modes.size() + size_t(n_seqs));
    for (int si = 0; si < n_seqs; ++si) {
        a.seq_state[si] = seq_states[si];
        a.first[si] = first[si];
        a.keep[si] = keep[si];
        res.push_back(seq_states[si]);
        modes.push_back(gpu::metal::Access::RW);
    }
    run("q4_gdn_commit_seqs_all_layers_kernel", a, stream,
        {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), uint32_t(n_seqs)}, 128u,
        {res.data(), res.size(), true, nullptr, modes.data(), nullptr});
}


// ---- Lattice-DDTree (B <= 8) Native Metal Launchers (unified with Track 2) ----

static void pack_commit_path(const Q4CommitPath* path, uint64_t& lo, uint64_t& hi) {
    lo = 0;
    hi = 0;
    if (!path) return;
    for (int i = 0; i < 8; ++i) lo |= uint64_t(uint8_t(path->idx[i])) << (i * 8);
    for (int i = 0; i < 8; ++i) hi |= uint64_t(uint8_t(path->idx[8 + i])) << (i * 8);
}


void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16 || rows > 8) throw std::invalid_argument("q4_ple_conv_res_ro_tree: invalid shape");
    Q4Args a;
    a.p[0] = conv_in; a.p[1] = gated; a.p[2] = w_conv;
    a.p[3] = hist; a.p[4] = ro_in; a.p[5] = hidden; a.p[6] = d_tree;
    a.n[0] = channels; a.n[1] = conv_k; a.n[2] = dil; a.n[3] = rows;
    const size_t rc_b = 4ULL * size_t(rows) * size_t(channels);
    const gpu::metal::Access modes[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[7] = {rc_b, rc_b, 4ULL * size_t(channels) * size_t(conv_k),
                             4ULL * size_t(channels) * size_t(hlen), rc_b, rc_b, sizeof(PolyTreeSpec)};
    run("q4_ple_conv_res_ro_tree_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {a.p, 7u, true, nullptr, modes, sizes});
}


void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || sel_cap <= 0) return;
    Q4Args a;
    a.p[0] = d_tree; a.p[1] = sel_ids; a.p[2] = sel_count; a.p[3] = at;
    a.pos = pos;
    a.n[0] = sel_cap;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {sizeof(PolyTreeSpec), 4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows), at ? 16ULL * size_t(rows) : 0ULL};
    run("q4_tree_build_dense_sel_kernel", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
        {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
}


void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream) {
    if (n_layers <= 0 || n_keep <= 1) return;
    const auto* hl = static_cast<const Q4KvCompactLayer*>(gpu::host_view(d_layers));
    if (!hl) throw std::runtime_error("q4_kv_compact_all_layers: d_layers has no Metal host_view");

    static MappedLayerTableCache<Q4KvCompactLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == d_layers && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_kv_compact_layers(cache.host_copy, hl, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "q4_kv_compact_all_layers");
        auto map_p = [&](void* ptr) -> void* {
            if (!ptr) return nullptr;
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return m;
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(1u + size_t(n_layers) * 6u);
        cache.modes.reserve(1u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].k_primary = map_p(hl[i].k_primary);
            dst[i].v_primary = map_p(hl[i].v_primary);
            dst[i].k_aux     = map_p(hl[i].k_aux);
            dst[i].v_aux     = map_p(hl[i].v_aux);
            dst[i].k_q4      = map_p(hl[i].k_q4);
            dst[i].v_q4      = map_p(hl[i].v_q4);
            for (void* raw : {hl[i].k_primary, hl[i].v_primary, hl[i].k_aux, hl[i].v_aux, hl[i].k_q4, hl[i].v_q4}) {
                if (raw) { cache.refs.push_back(raw); cache.modes.push_back(gpu::metal::Access::RW); }
            }
        }
        cache.src = d_layers;
        cache.n = n_layers;
        cache.host_copy.assign(hl, hl + n_layers);
    }
    cache.note_use(stream, capturing);

    const size_t elems = size_t(n_kv) * size_t(head_dim);
    Q4Args a;
    a.p[0] = cache.dev_tbl;
    a.pos = pos0;
    pack_commit_path(&path, a.stride, a.kv_rs);
    a.v_rs = uint64_t(q8_rs);
    a.n[0] = kv_mode; a.n[1] = n_kv; a.n[2] = head_dim; a.n[3] = n_keep;
    run("q4_kv_compact_all_layers_kernel", a, stream, {grid_div(elems, 256u), uint32_t(n_layers), 1u}, 256u,
        {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr});
}

void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream) {
    if (!buf || row_floats == 0 || n_keep <= 1) return;
    Q4Args a;
    a.p[0] = buf;
    pack_commit_path(&path, a.stride, a.kv_rs);
    a.v_rs = uint64_t(row_floats);
    a.n[0] = n_keep;
    const gpu::metal::Access modes[1] = {gpu::metal::Access::RW};
    const size_t sizes[1] = {0ULL};
    run("q4_compact_rows_f32_kernel", a, stream, {grid_div(row_floats, 256u), 1u, 1u}, 256u,
        {a.p, 1u, true, nullptr, modes, sizes});
}


void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a_vec, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 8) throw std::invalid_argument("q4_gdn_decode_fused_ro_tree: requires s_dim==128 and rows<=8");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    {
        Q4Args a;
        a.p[0] = qkv_gate; a.p[1] = beta_alpha; a.p[2] = conv_w; a.p[3] = past;
        a.p[4] = ro_raw_qkv; a.p[5] = ro_qkv; a.p[6] = ro_alpha; a.p[7] = ro_beta;
        a.p[8] = dt; a.p[9] = a_vec; a.p[10] = d_tree;
        a.n[0] = s_dim; a.n[1] = k_heads; a.n[2] = v_heads; a.n[3] = rows;
        a.f[0] = eps;
        const gpu::metal::Access m1[11] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t s1[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, gate_b, gate_b, head_b, head_b, sizeof(PolyTreeSpec)};
        run("q4_gdn_conv_l2_gates_ro_tree_kernel", a, stream, {uint32_t(conv_heads + 1), 1u, 1u}, 128u,
            {a.p, 11u, true, nullptr, m1, s1});
    }
    {
        Q4Args a;
        a.p[0] = ro_qkv; a.p[1] = ro_alpha; a.p[2] = ro_beta; a.p[3] = state; a.p[4] = out; a.p[5] = d_tree;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[2] = k_heads; a.n[3] = rows;
        const gpu::metal::Access m2[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t s2[6] = {qkv_b, gate_b, gate_b, state_b, out_b, sizeof(PolyTreeSpec)};
        const int blocks = v_heads * (s_dim / 4);
        run("q4_gdn_state_reg_ro_tree_128_kernel", a, stream, {uint32_t(blocks), 1u, 1u}, 128u,
            {a.p, 6u, true, nullptr, m2, s2});
    }
    {
        Q4Args a;
        a.p[0] = qkv_gate; a.p[10] = o_norm; a.p[11] = out; a.p[12] = out_xq;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[4] = conv_dim;
        a.f[0] = eps;
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, 4ULL * size_t(s_dim), out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1u, 1u}, 128u, {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}


namespace metal_detail {
void prewarm_qsa_mpp() {
    prewarm_qsa_mpp_impl();
}
void prewarm_gr_mpp() {
    prewarm_gr_mpp_impl();
}
}  // namespace metal_detail

}  // namespace strata::poly
