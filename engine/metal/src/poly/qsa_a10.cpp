// metal/src/poly/qsa_a10.cpp - Opt-in high-occupancy 0-TGSM 0-barrier Apple10 QSA Attend
// and shared-prefix single-tile QSA score host launchers.
#include "qsa_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_qsa_a10";
constexpr const char* kMppLibName = "poly_qsa_a10_mpp";

constexpr const char* kAllQsaA10Kernels[] = {
    "q4_qsa_a10_attend_split_q8_full4",
    "q4_qsa_a10_attend_split_q8_gen",
    "q4_qsa_a10_attend_split_f16_full4",
    "q4_qsa_a10_attend_split_f16_gen",
    "q4_qsa_a10_attend_seqs_split_q8_full4",
    "q4_qsa_a10_attend_seqs_split_q8_gen",
    "q4_qsa_a10_attend_seqs_split_f16_full4",
    "q4_qsa_a10_attend_seqs_split_f16_gen",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

constexpr const char* kFexpQsaA10Kernels[] = {
    "q4_qsa_a10_attend_split_q8_full4_fexp",
    "q4_qsa_a10_attend_seqs_split_q8_full4_fexp",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

constexpr const char* kNvfp4QsaA10Kernels[] = {
    "q4_qsa_a10_attend_split_nvfp4_full4",
    "q4_qsa_a10_attend_split_nvfp4_gen",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

constexpr const char* kNvfp4FexpQsaA10Kernels[] = {
    "q4_qsa_a10_attend_split_nvfp4_full4_fexp",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

enum class QsaA10KvFmt {
    F16 = 0,
    Q8 = 1,
    Nvfp4 = 2,
};

constexpr const char* kMergeV2Kernels[] = {
    "q4_qsa_a10_merge_f32_w8",
    "q4_qsa_a10_merge_gate_half_w8",
    "q4_qsa_a10_merge_gate_q8_w8",
};

constexpr const char* kCowQsaA10Kernels[] = {
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow",
    "q4_qsa_a10_attend_seqs_split_q8_gen_cow",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

constexpr const char* kCowFexpQsaA10Kernels[] = {
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow_fexp",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

constexpr const char* kSharedPfxKernels[] = {
    "q4_qsa_a10_score_shared_pfx_16x64",
    "q4_qsa_a10_score_shared_pfx_16x64_f16idx",
    "q4_qsa_a10_score_shared_pfx_16x64_f16idx_devk",
    "q4_qsa_a10_score_sfx_seqs_16x64",
    "q4_qsa_a10_score_sfx_seqs_16x64_f16idx",
    "q4_qsa_a10_score_sfx_seqs_16x64_f16idx_devk",
};

std::atomic<int> g_override_qsa_a10_fast{-1};
std::atomic<int> g_override_qsa_a10_fexp{-1};
std::atomic<int> g_override_qsa_a10_merge_v2{-1};
std::atomic<int> g_override_qsa_a10_cow{-1};
std::atomic<int> g_override_qsa_seqs_split_boost{-1};
std::atomic<int> g_override_qsa_decode_shared_pfx{-1};

struct QsaA10SplitArgs {
    const void* q = nullptr;
    const void* k_data = nullptr;
    const void* k_scales = nullptr;
    const void* v_data = nullptr;
    const void* v_scales = nullptr;
    const void* sel_ids = nullptr;
    const void* sel_count = nullptr;
    void* part_acc = nullptr;
    void* part_m = nullptr;
    void* part_l = nullptr;
    uint64_t k_cs = 0;
    uint64_t v_cs = 0;
    int32_t sel_cap = 0;
    int32_t n_splits = 0;
    int32_t n_head = 0;
    int32_t n_kv = 0;
    int32_t rows = 0;
    int32_t ring = 0;
    float scale = 0.0f;
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10SplitArgs) == 128);

struct QsaA10SeqsSplitArgs {
    const void* q = nullptr;
    const void* sel_ids = nullptr;
    const void* sel_count = nullptr;
    void* part_acc = nullptr;
    void* part_m = nullptr;
    void* part_l = nullptr;
    const void* k_data[32]{};
    const void* k_scales[32]{};
    const void* v_data[32]{};
    const void* v_scales[32]{};
    uint64_t k_cs = 0;
    uint64_t v_cs = 0;
    int32_t sel_cap = 0;
    int32_t n_splits = 0;
    int32_t n_head = 0;
    int32_t n_kv = 0;
    int32_t rows = 0;
    float scale = 0.0f;
};
static_assert(sizeof(QsaA10SeqsSplitArgs) == 1112);

struct QsaA10SeqsCowSplitArgs {
    const void* q = nullptr;
    const void* sel_ids = nullptr;
    const void* sel_count = nullptr;
    void*       part_acc = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    const void* k_data[32]{};
    const void* k_scales[32]{};
    const void* v_data[32]{};
    const void* v_scales[32]{};
    const void* pfx_k_data[32]{};
    const void* pfx_k_scales[32]{};
    const void* pfx_v_data[32]{};
    const void* pfx_v_scales[32]{};
    uint64_t    k_cs = 0;
    uint64_t    v_cs = 0;
    int32_t     pfx_len[32]{};
    int32_t     sel_cap = 0;
    int32_t     n_splits = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     rows = 0;
    float       scale = 0.0f;
};
static_assert(sizeof(QsaA10SeqsCowSplitArgs) == 2264);

struct QsaA10MergeArgs {
    const void* part_acc = nullptr;
    const void* part_m = nullptr;
    const void* part_l = nullptr;
    const void* qg = nullptr;
    void* out_xh = nullptr;
    void* out_f32 = nullptr;
    void* q8_out = nullptr;
    int32_t n_splits = 0;
    int32_t n_head = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10MergeArgs) == 72);

struct QsaA10SharedPfxArgs {
    const void* idx_q = nullptr;
    const void* pfx_idx_pool = nullptr;
    void* score = nullptr;
    const void* sfx_idx_pool[16]{};
    const void* seg_at[16]{};
    int64_t seg_pos[16]{};
    int32_t seg_first[16]{};
    int32_t seg_rows[16]{};
    uint8_t row_seg[32]{};
    uint8_t row_off[32]{};
    int32_t score_stride = 0;
    int32_t max_blocks = 0;
    int32_t pfx_blocks = 0;
    int32_t eff_pfx_blocks = 0;
    int32_t idx_heads = 0;
    int32_t idx_block = 0;
    int32_t n_segs = 0;
    int32_t total_rows = 0;
    int32_t uniform_committed = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10SharedPfxArgs) == 640);

inline size_t q8_1_bytes(int cols, int rows) noexcept {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

bool qsa_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = metal_detail::qsa_a10_source();
            std::string err;
            for (const char* k : kAllQsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool check_common_guards(const float* q, const int32_t* sel_ids, const int32_t* sel_count,
                         const float* qg, void* out_xh, float* out_f32, void* q8_out,
                         float* part_buf, int dim, int n_head, int n_kv, int rows, int sel_cap,
                         bool& want_xh, bool& want_q8, bool& want_f32) noexcept {
    if (dim != 256 || rows < 1 || rows > 32 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) {
        return false;
    }
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    if (!q || !sel_ids || !sel_count || !part_buf) return false;
    if ((uintptr_t(q) & 15u) != 0u) return false;
    if ((uintptr_t(sel_ids) & 3u) != 0u) return false;
    if ((uintptr_t(sel_count) & 3u) != 0u) return false;
    if ((uintptr_t(part_buf) & 15u) != 0u) return false;

    want_xh = (out_xh != nullptr);
    want_q8 = (!want_xh && q8_out != nullptr);
    want_f32 = (!want_xh && !want_q8 && out_f32 != nullptr);
    if (!want_xh && !want_q8 && !want_f32) return false;

    if (want_xh) {
        if (!qg || (uintptr_t(qg) & 15u) != 0u) return false;
        if ((uintptr_t(out_xh) & 7u) != 0u) return false;
        if (out_f32 && (uintptr_t(out_f32) & 15u) != 0u) return false;
    } else if (want_q8) {
        if (!qg || (uintptr_t(qg) & 3u) != 0u) return false;
        if ((uintptr_t(q8_out) & 3u) != 0u) return false;
        if (out_f32 && (uintptr_t(out_f32) & 3u) != 0u) return false;
    } else {
        if ((uintptr_t(out_f32) & 15u) != 0u) return false;
    }
    return true;
}

void launch_qsa_a10_merge(const float* part_acc, const float* part_m, const float* part_l,
                          size_t acc_floats, size_t ml_floats,
                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                          bool want_xh, bool want_q8,
                          int n_splits, int n_head, int rows, void* stream,
                          bool use_w8 = false) {
    QsaA10MergeArgs m{};
    m.part_acc = part_acc;
    m.part_m = part_m;
    m.part_l = part_l;
    m.qg = qg;
    m.out_xh = out_xh;
    m.out_f32 = out_f32;
    m.q8_out = q8_out;
    m.n_splits = n_splits;
    m.n_head = n_head;
    m.rows = rows;

    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b = 4ULL * ml_floats;
    const size_t f32_b = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t qg_b = 2ULL * f32_b;
    const size_t q8_b = q8_1_bytes(n_head * 256, rows);

    if (want_xh) {
        const char* kname = use_w8 ? "q4_qsa_a10_merge_gate_half_w8" : "q4_qsa_a10_merge_gate_half";
        const uint32_t threads = use_w8 ? 256u : 32u;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        acc_b + 2ULL * ml_b + qg_b + xh_b + (out_f32 ? f32_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * 256ULL});
        }
        if (out_f32 != nullptr) {
            const void* refs[6] = {part_acc, part_m, part_l, qg, out_xh, out_f32};
            const gpu::metal::Access modes[6] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
            };
            const size_t sizes[6] = {acc_b, ml_b, ml_b, qg_b, xh_b, f32_b};
            metal_detail::dispatch(kLibName, metal_detail::qsa_a10_source(), kname,
                                   m, stream, {uint32_t(n_head), uint32_t(rows), 1u}, threads,
                                   {refs, 6u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
        } else {
            const void* refs[5] = {part_acc, part_m, part_l, qg, out_xh};
            const gpu::metal::Access modes[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W,
            };
            const size_t sizes[5] = {acc_b, ml_b, ml_b, qg_b, xh_b};
            metal_detail::dispatch(kLibName, metal_detail::qsa_a10_source(), kname,
                                   m, stream, {uint32_t(n_head), uint32_t(rows), 1u}, threads,
                                   {refs, 5u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
        }
    } else if (want_q8) {
        const char* kname = use_w8 ? "q4_qsa_a10_merge_gate_q8_w8" : "q4_qsa_a10_merge_gate_q8";
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        acc_b + 2ULL * ml_b + qg_b + q8_b + (out_f32 ? f32_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * 256ULL});
        }
        if (out_f32 != nullptr) {
            const void* refs[6] = {part_acc, part_m, part_l, out_f32, qg, q8_out};
            const gpu::metal::Access modes[6] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W,
            };
            const size_t sizes[6] = {acc_b, ml_b, ml_b, f32_b, qg_b, q8_b};
            metal_detail::dispatch(kLibName, metal_detail::qsa_a10_source(), kname,
                                   m, stream, {uint32_t(n_head), uint32_t(rows), 1u}, 256u,
                                   {refs, 6u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
        } else {
            const void* refs[5] = {part_acc, part_m, part_l, qg, q8_out};
            const gpu::metal::Access modes[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W,
            };
            const size_t sizes[5] = {acc_b, ml_b, ml_b, qg_b, q8_b};
            metal_detail::dispatch(kLibName, metal_detail::qsa_a10_source(), kname,
                                   m, stream, {uint32_t(n_head), uint32_t(rows), 1u}, 256u,
                                   {refs, 5u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
        }
    } else {
        const char* kname = use_w8 ? "q4_qsa_a10_merge_f32_w8" : "q4_qsa_a10_merge_f32";
        const uint32_t threads = use_w8 ? 256u : 32u;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        acc_b + 2ULL * ml_b + f32_b,
                                        uint64_t(rows) * uint64_t(n_head) * 256ULL});
        }
        const void* refs[4] = {part_acc, part_m, part_l, out_f32};
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
        };
        const size_t sizes[4] = {acc_b, ml_b, ml_b, f32_b};
        metal_detail::dispatch(kLibName, metal_detail::qsa_a10_source(), kname,
                               m, stream, {uint32_t(n_head), uint32_t(rows), 1u}, threads,
                               {refs, 4u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }
}

}  // namespace

int qsa_a10_pick_splits(int rows, int n_head, int n_kv, int dim,
                        int sel_cap, size_t part_floats, int gpu_cores) noexcept {
    if (rows <= 0 || n_head <= 0 || n_kv <= 0 || (n_head % n_kv) != 0 || dim != 256 || sel_cap <= 0) return 0;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return 0;
    const int n_gqa = (G + 3) / 4;
    const int target_warps = std::max(64, gpu_cores * 8);
    const int base_warps = std::max(1, rows * n_kv * n_gqa);
    const int splits = (target_warps + base_warps - 1) / base_warps;
    const int max_by_sel = std::max(1, (sel_cap + 31) / 32);
    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return 0;
    return std::clamp(splits, 1, std::min({64, max_by_sel, max_by_buf}));
}

int qsa_a10_pick_splits_seqs(int rows, int n_head, int n_kv, int dim,
                             int sel_cap, size_t part_floats, int gpu_cores,
                             bool merge_v2, int boost) noexcept {
    int n_splits = qsa_a10_pick_splits(rows, n_head, n_kv, dim, sel_cap, part_floats, gpu_cores);
    if (n_splits < 1) return 0;
    if (merge_v2 && boost > 0 && rows >= 2 && rows <= 32 && sel_cap >= 1024 && gpu_cores >= 32) {
        const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
        const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
        const int max_by_sel = std::max(1, (sel_cap + 31) / 32);
        const int hi = (boost == 1) ? 16 : std::min(boost, 64);
        n_splits = std::max(n_splits, std::min({hi, 64, max_by_sel, max_by_buf}));
    }
    return n_splits;
}

namespace metal_detail {

bool qsa_a10_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kFexpQsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_nvfp4_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kNvfp4QsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_nvfp4_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kNvfp4FexpQsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_merge_v2_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kMergeV2Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_cow_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kCowQsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_cow_fexp_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_source();
            std::string err;
            for (const char* k : kCowFexpQsaA10Kernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false) == nullptr) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const std::string& qsa_a10_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_A10_SOURCE);
    return src;
}

const std::string& qsa_a10_mpp_source() {
    static const std::string src =
        std::string("#define POLY_QSA_A10_MPP 1\n"
                    "#include <metal_stdlib>\n"
                    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    "using namespace metal;\n"
                    "using namespace mpp::tensor_ops;\n") +
        qsa_a10_source();
    return src;
}

int parse_qsa_seqs_split_boost_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    auto eq_ci = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(raw[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    if (eq_ci("0") || eq_ci("off") || eq_ci("false") || eq_ci("no")) return 0;
    if (eq_ci("1") || eq_ci("on") || eq_ci("true") || eq_ci("yes")) return 1;
    int val = 0;
    for (size_t i = 0; raw[i] != '\0'; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < '0' || c > '9') return 0;
        val = val * 10 + int(c - '0');
        if (val > 64) return 0;
    }
    return (val >= 2 && val <= 64) ? val : 0;
}

bool qsa_a10_shared_pfx_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_a10_mpp_source();
            std::string err;
            for (const char* k : kSharedPfxKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kMppLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 128u) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_score_shared_pfx_raw(const float* idx_q, const QsaA10SharedPfxScoreDesc& desc,
                                  float* score, int score_stride, int max_blocks,
                                  int idx_heads, int idx_dim, int idx_block,
                                  bool f16_idx, void* stream, bool dev_k) {
    if (!idx_q || !score || !desc.pfx_idx_pool) return false;
    if (idx_dim != 128 || idx_heads < 1 || idx_heads > 16 || idx_block <= 0) return false;
    if (max_blocks <= 0 || score_stride < max_blocks || desc.pfx_blocks <= 0) return false;
    if (desc.n_segs < 2 || desc.n_segs > QsaA10SharedPfxScoreDesc::kMaxSegs) return false;
    if (desc.total_rows < 2 || desc.total_rows > QsaA10SharedPfxScoreDesc::kMaxRows) return false;
    if (((uintptr_t(idx_q) | uintptr_t(desc.pfx_idx_pool)) & 15u) != 0u) return false;
    if ((uintptr_t(score) & 3u) != 0u) return false;

    const bool has_sfx = (max_blocks > desc.pfx_blocks);
    const int eff_pfx_blocks = std::min(desc.pfx_blocks, max_blocks);

    QsaA10SharedPfxArgs a{};
    a.idx_q = idx_q;
    a.pfx_idx_pool = desc.pfx_idx_pool;
    a.score = score;
    a.score_stride = score_stride;
    a.max_blocks = max_blocks;
    a.pfx_blocks = desc.pfx_blocks;
    a.eff_pfx_blocks = eff_pfx_blocks;
    a.idx_heads = idx_heads;
    a.idx_block = idx_block;
    a.n_segs = desc.n_segs;
    a.total_rows = desc.total_rows;
    a.uniform_committed = desc.uniform_committed ? 1 : 0;

    uint8_t seen[QsaA10SharedPfxScoreDesc::kMaxRows]{};
    for (int si = 0; si < desc.n_segs; ++si) {
        const int first = desc.seg_first[si];
        const int s_rows = desc.seg_rows[si];
        if (s_rows < 1 || s_rows > 16) return false;
        if (first < 0 || first > desc.total_rows - s_rows) return false;
        if (has_sfx) {
            if (!desc.sfx_idx_pool[si] || (uintptr_t(desc.sfx_idx_pool[si]) & 15u) != 0u) return false;
        }
        if (desc.seg_at[si] && (uintptr_t(desc.seg_at[si]) & 7u) != 0u) return false;
        a.sfx_idx_pool[si] = desc.sfx_idx_pool[si];
        a.seg_at[si] = desc.seg_at[si];
        a.seg_pos[si] = desc.seg_pos[si];
        a.seg_first[si] = first;
        a.seg_rows[si] = s_rows;
        for (int r = 0; r < s_rows; ++r) {
            const int t = first + r;
            if (seen[t] != 0u) return false;
            seen[t] = 1u;
            a.row_seg[t] = uint8_t(si);
            a.row_off[t] = uint8_t(r);
        }
    }
    for (int t = 0; t < desc.total_rows; ++t) {
        if (seen[t] == 0u) return false;
    }

    if (!qsa_a10_shared_pfx_ready()) return false;

    const size_t q_b = 4ULL * size_t(desc.total_rows) * size_t(idx_heads) * 128ULL;
    const size_t sc_b = 4ULL * size_t(desc.total_rows) * size_t(score_stride);
    const uint64_t k_elem_b = f16_idx ? 2ULL : 4ULL;

    const void* pfx_refs[24]{};
    gpu::metal::Access pfx_modes[24]{};
    size_t pfx_sizes[24]{};
    size_t n_pfx = 0;
    pfx_refs[n_pfx] = idx_q;             pfx_modes[n_pfx] = gpu::metal::Access::R; pfx_sizes[n_pfx++] = q_b;
    pfx_refs[n_pfx] = desc.pfx_idx_pool; pfx_modes[n_pfx] = gpu::metal::Access::R; pfx_sizes[n_pfx++] = 0ULL;
    pfx_refs[n_pfx] = score;             pfx_modes[n_pfx] = gpu::metal::Access::W; pfx_sizes[n_pfx++] = sc_b;
    auto add_unique = [](const void** arr, gpu::metal::Access* modes, size_t* sizes, size_t& cnt,
                         size_t start, const void* ptr, size_t sz) {
        if (!ptr) return;
        for (size_t i = start; i < cnt; ++i) {
            if (arr[i] == ptr) return;
        }
        arr[cnt] = ptr;
        modes[cnt] = gpu::metal::Access::R;
        sizes[cnt] = sz;
        ++cnt;
    };
    const size_t pfx_at_start = n_pfx;
    for (int si = 0; si < desc.n_segs; ++si) {
        add_unique(pfx_refs, pfx_modes, pfx_sizes, n_pfx, pfx_at_start, desc.seg_at[si], 8ULL);
    }

    const bool use_dev_k = dev_k && f16_idx;
    const char* k_pfx = use_dev_k
        ? "q4_qsa_a10_score_shared_pfx_16x64_f16idx_devk"
        : (f16_idx ? "q4_qsa_a10_score_shared_pfx_16x64_f16idx"
                   : "q4_qsa_a10_score_shared_pfx_16x64");

    gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), has_sfx);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kb = k_elem_b * uint64_t(eff_pfx_blocks) * 128ULL;
        const uint64_t fl = 2ULL * uint64_t(desc.total_rows) * uint64_t(eff_pfx_blocks) * uint64_t(idx_heads) * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_b + kb + sc_b, fl});
    }
    dispatch(kMppLibName, qsa_a10_mpp_source(), k_pfx, a, stream,
             {uint32_t((eff_pfx_blocks + 63) / 64), uint32_t((desc.total_rows + 15) / 16), 1u}, 128u,
             {pfx_refs, n_pfx, true, nullptr, pfx_modes, pfx_sizes}, 0u, /*fast_math=*/false);

    if (has_sfx) {
        const void* sfx_refs[40]{};
        gpu::metal::Access sfx_modes[40]{};
        size_t sfx_sizes[40]{};
        size_t n_sfx = 0;
        sfx_refs[n_sfx] = idx_q; sfx_modes[n_sfx] = gpu::metal::Access::R; sfx_sizes[n_sfx++] = q_b;
        sfx_refs[n_sfx] = score; sfx_modes[n_sfx] = gpu::metal::Access::W; sfx_sizes[n_sfx++] = sc_b;
        const size_t sfx_dyn_start = n_sfx;
        for (int si = 0; si < desc.n_segs; ++si) {
            add_unique(sfx_refs, sfx_modes, sfx_sizes, n_sfx, sfx_dyn_start, desc.sfx_idx_pool[si], 0ULL);
            add_unique(sfx_refs, sfx_modes, sfx_sizes, n_sfx, sfx_dyn_start, desc.seg_at[si], 8ULL);
        }
        const int sfx_blocks = max_blocks - desc.pfx_blocks;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kb = k_elem_b * uint64_t(desc.n_segs) * uint64_t(sfx_blocks) * 128ULL;
            const uint64_t fl = 2ULL * uint64_t(desc.total_rows) * uint64_t(sfx_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_b + kb + sc_b, fl});
        }
        const char* k_sfx = use_dev_k
            ? "q4_qsa_a10_score_sfx_seqs_16x64_f16idx_devk"
            : (f16_idx ? "q4_qsa_a10_score_sfx_seqs_16x64_f16idx"
                       : "q4_qsa_a10_score_sfx_seqs_16x64");
        dispatch(kMppLibName, qsa_a10_mpp_source(), k_sfx, a, stream,
                 {uint32_t((sfx_blocks + 63) / 64), uint32_t(desc.n_segs), 1u}, 128u,
                 {sfx_refs, n_sfx, true, nullptr, sfx_modes, sfx_sizes}, 0u, /*fast_math=*/false);
    }
    return true;
}

static bool qsa_a10_attend_impl(QsaA10KvFmt fmt,
                                const float* q,
                                const void* k_data, const void* k_scales, uint64_t k_cs_in,
                                const void* v_data, const void* v_scales, uint64_t v_cs_in,
                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                float* part_buf, size_t part_floats,
                                int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                bool fexp, int force_splits, bool merge_v2) {
    bool want_xh = false, want_q8 = false, want_f32 = false;
    if (!check_common_guards(q, sel_ids, sel_count, qg, out_xh, out_f32, q8_out, part_buf,
                             dim, n_head, n_kv, rows, sel_cap, want_xh, want_q8, want_f32)) {
        return false;
    }

    uint64_t k_cs = 0;
    uint64_t v_cs = 0;
    if (fmt == QsaA10KvFmt::Q8) {
        if (!k_data || !v_data || !k_scales || !v_scales) return false;
        if (((uintptr_t(k_data) | uintptr_t(v_data)) & 7u) != 0u) return false;
        if (((uintptr_t(k_scales) | uintptr_t(v_scales)) & 1u) != 0u) return false;
        k_cs = k_cs_in ? k_cs_in : uint64_t(n_kv) * 256ULL;
        v_cs = v_cs_in ? v_cs_in : uint64_t(n_kv) * 256ULL;
        if (((k_cs & 31ULL) != 0ULL) || ((v_cs & 31ULL) != 0ULL)) return false;
        if (k_cs < uint64_t(n_kv) * 256ULL || v_cs < uint64_t(n_kv) * 256ULL) return false;
    } else if (fmt == QsaA10KvFmt::Nvfp4) {
        if (!k_data || !v_data) return false;
        if (((uintptr_t(k_data) | uintptr_t(v_data)) & 3u) != 0u) return false;
        k_cs = uint64_t(n_kv) * 144ULL;
        v_cs = uint64_t(n_kv) * 144ULL;
    } else {
        if (!k_data || !v_data) return false;
        if (((uintptr_t(k_data) | uintptr_t(v_data)) & 7u) != 0u) return false;
    }

    const int gpu_cores = std::max(1, hw_topo().gpu_cores);
    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int G = n_head / n_kv;
    const int n_gqa = (G + 3) / 4;
    const bool full4 = ((G & 3) == 0);
    const bool merge_v2_on = merge_v2 && qsa_a10_merge_v2_ready();
    const bool use_fexp = fexp && full4 && (ring == 0) &&
        ((fmt == QsaA10KvFmt::Q8 && qsa_a10_fexp_ready()) ||
         (fmt == QsaA10KvFmt::Nvfp4 && qsa_a10_nvfp4_fexp_ready()));
    const bool base_ready = (fmt == QsaA10KvFmt::Nvfp4) ? qsa_a10_nvfp4_ready() : qsa_a10_ready();
    if (!use_fexp && !base_ready) return false;

    int n_splits = 0;
    if (force_splits > 0) {
        n_splits = std::min({64, force_splits, max_by_buf});
    } else {
        n_splits = qsa_a10_pick_splits(rows, n_head, n_kv, dim, sel_cap, part_floats, gpu_cores);
        if (n_splits < 1) return false;
        if (merge_v2_on && rows >= 2 && rows <= 16 && sel_cap >= 1024 && gpu_cores >= 32) {
            const int hi = (rows <= 6) ? 40 : (rows <= 8) ? 32 : (rows <= 10) ? 48 : 40;
            const int max_by_sel = std::max(1, (sel_cap + 31) / 32);
            n_splits = std::max(n_splits, std::min({hi, 64, max_by_sel, max_by_buf}));
        }
    }

    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;

    QsaA10SplitArgs a{};
    a.q = q;
    a.k_data = k_data;
    a.k_scales = (fmt == QsaA10KvFmt::Q8) ? k_scales : nullptr;
    a.v_data = v_data;
    a.v_scales = (fmt == QsaA10KvFmt::Q8) ? v_scales : nullptr;
    a.sel_ids = sel_ids;
    a.sel_count = sel_count;
    a.part_acc = part_acc;
    a.part_m = part_m;
    a.part_l = part_l;
    a.k_cs = k_cs;
    a.v_cs = v_cs;
    a.sel_cap = sel_cap;
    a.n_splits = n_splits;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.rows = rows;
    a.ring = ring;
    a.scale = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b = 4ULL * ml_floats;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = (fmt == QsaA10KvFmt::Q8)
            ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * 272ULL)
            : (fmt == QsaA10KvFmt::Nvfp4)
                  ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * 144ULL)
                  : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * 256ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                    q_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL});
    }

    const void* refs[10]{};
    gpu::metal::Access modes[10]{};
    size_t sizes[10]{};
    size_t nr = 0;
    refs[nr] = q;         modes[nr] = gpu::metal::Access::R; sizes[nr++] = q_b;
    refs[nr] = a.k_data;  modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
    refs[nr] = a.v_data;  modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
    if (fmt == QsaA10KvFmt::Q8) {
        refs[nr] = a.k_scales; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
        refs[nr] = a.v_scales; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
    }
    refs[nr] = sel_ids;   modes[nr] = gpu::metal::Access::R; sizes[nr++] = ids_b;
    refs[nr] = sel_count; modes[nr] = gpu::metal::Access::R; sizes[nr++] = cnt_b;
    refs[nr] = part_acc;  modes[nr] = gpu::metal::Access::W; sizes[nr++] = acc_b;
    refs[nr] = part_m;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;
    refs[nr] = part_l;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;

    const char* ksplit = nullptr;
    if (fmt == QsaA10KvFmt::Q8) {
        ksplit = use_fexp ? "q4_qsa_a10_attend_split_q8_full4_fexp"
                          : (full4 ? "q4_qsa_a10_attend_split_q8_full4" : "q4_qsa_a10_attend_split_q8_gen");
    } else if (fmt == QsaA10KvFmt::Nvfp4) {
        ksplit = use_fexp ? "q4_qsa_a10_attend_split_nvfp4_full4_fexp"
                          : (full4 ? "q4_qsa_a10_attend_split_nvfp4_full4" : "q4_qsa_a10_attend_split_nvfp4_gen");
    } else {
        ksplit = full4 ? "q4_qsa_a10_attend_split_f16_full4" : "q4_qsa_a10_attend_split_f16_gen";
    }

    dispatch(kLibName, qsa_a10_source(), ksplit, a, stream,
             {uint32_t(rows), uint32_t(n_kv), uint32_t(n_splits)}, uint32_t(32 * n_gqa),
             {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);

    launch_qsa_a10_merge(part_acc, part_m, part_l, acc_floats, ml_floats,
                         qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                         n_splits, n_head, rows, stream, merge_v2_on);
    return true;
}

bool qsa_a10_attend_splits_for_test(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                                    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                    const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                    float* part_buf, size_t part_floats,
                                    int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                    bool fexp, int force_splits, bool merge_v2) {
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    return qsa_a10_attend_impl(
        is_q8 ? QsaA10KvFmt::Q8 : QsaA10KvFmt::F16,
        q,
        is_q8 ? static_cast<const void*>(kq8.codes) : static_cast<const void*>(keys),
        is_q8 ? static_cast<const void*>(kq8.scales) : nullptr,
        is_q8 ? kq8.rs : 0ULL,
        is_q8 ? static_cast<const void*>(vq8.codes) : static_cast<const void*>(vals),
        is_q8 ? static_cast<const void*>(vq8.scales) : nullptr,
        is_q8 ? vq8.rs : 0ULL,
        sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
        part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream,
        fexp, force_splits, merge_v2);
}

bool qsa_a10_attend_nvfp4_splits_for_test(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                          float* part_buf, size_t part_floats,
                                          int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                          bool fexp, int force_splits, bool merge_v2) {
    return qsa_a10_attend_impl(
        QsaA10KvFmt::Nvfp4,
        q, k_nvfp4, nullptr, 0ULL, v_nvfp4, nullptr, 0ULL,
        sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
        part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream,
        fexp, force_splits, merge_v2);
}

bool qsa_a10_attend_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                              const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                              const float* qg, void* out_xh, float* out_f32, void* q8_out,
                              float* part_buf, size_t part_floats,
                              int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                              bool fexp) {
    return qsa_a10_attend_nvfp4_splits_for_test(
        q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
        qg, out_xh, out_f32, q8_out, part_buf, part_floats,
        dim, n_head, n_kv, rows, scale, ring, stream, fexp,
        /*force_splits=*/0, metal_qsa_a10_merge_v2_enabled());
}

bool qsa_a10_attend_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                        const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                        const float* qg, void* out_xh, float* out_f32, void* q8_out,
                        float* part_buf, size_t part_floats,
                        int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                        bool fexp) {
    return qsa_a10_attend_splits_for_test(
        q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
        qg, out_xh, out_f32, q8_out, part_buf, part_floats,
        dim, n_head, n_kv, rows, scale, ring, stream, fexp,
        /*force_splits=*/0, metal_qsa_a10_merge_v2_enabled());
}

bool qsa_a10_attend_seqs_raw(const float* q, const Q4MetalKvSeqs& seqs,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             const float* qg, void* out_xh, float* out_f32, void* q8_out,
                             float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, float scale, void* stream,
                             bool fexp, int force_merge_v2, int force_boost) {
    const int rows = seqs.n_rows;
    bool want_xh = false, want_q8 = false, want_f32 = false;
    if (!check_common_guards(q, sel_ids, sel_count, qg, out_xh, out_f32, q8_out, part_buf,
                             dim, n_head, n_kv, rows, sel_cap, want_xh, want_q8, want_f32)) {
        return false;
    }

    if (seqs.is_nvfp4 != 0) return false;
    const bool is_q8 = (seqs.is_q8 != 0);
    const uint64_t k_cs = is_q8 ? (uint64_t(n_kv) * 256ULL) : 0ULL;
    const uint64_t v_cs = is_q8 ? (uint64_t(n_kv) * 256ULL) : 0ULL;

    bool any_pfx = false;
    for (int r = 0; r < rows; ++r) {
        if (!seqs.k_data[r] || !seqs.v_data[r]) return false;
        if (((uintptr_t(seqs.k_data[r]) | uintptr_t(seqs.v_data[r])) & 7u) != 0u) return false;
        if (is_q8) {
            if (!seqs.k_scales[r] || !seqs.v_scales[r]) return false;
            if (((uintptr_t(seqs.k_scales[r]) | uintptr_t(seqs.v_scales[r])) & 1u) != 0u) return false;
        }
        if (seqs.pfx_len[r] < 0) return false;
        if (seqs.pfx_len[r] > 0) {
            any_pfx = true;
        }
    }

    if (any_pfx) {
        if (!is_q8) return false;
        for (int r = 0; r < rows; ++r) {
            if (seqs.pfx_len[r] > 0) {
                if (!seqs.pfx_k_data[r] || !seqs.pfx_k_scales[r] ||
                    !seqs.pfx_v_data[r] || !seqs.pfx_v_scales[r]) {
                    return false;
                }
                if (((uintptr_t(seqs.pfx_k_data[r]) | uintptr_t(seqs.pfx_v_data[r])) & 7u) != 0u) return false;
                if (((uintptr_t(seqs.pfx_k_scales[r]) | uintptr_t(seqs.pfx_v_scales[r])) & 1u) != 0u) return false;
            }
        }
    }

    const int gpu_cores = std::max(1, hw_topo().gpu_cores);
    const bool want_merge_v2 = (force_merge_v2 >= 0) ? (force_merge_v2 != 0) : metal_qsa_a10_merge_v2_enabled();
    const bool merge_v2_on = want_merge_v2 && qsa_a10_merge_v2_ready();
    const int boost = (force_boost >= 0) ? force_boost : metal_qsa_seqs_split_boost();
    const int n_splits = qsa_a10_pick_splits_seqs(
        rows, n_head, n_kv, dim, sel_cap, part_floats, gpu_cores, merge_v2_on, boost);
    if (n_splits < 1) return false;

    const int G = n_head / n_kv;
    const int n_gqa = (G + 3) / 4;
    const bool full4 = ((G & 3) == 0);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b = 4ULL * ml_floats;

    if (any_pfx) {
        const bool use_fexp = fexp && full4 && qsa_a10_cow_fexp_ready();
        if (!use_fexp && !qsa_a10_cow_ready()) return false;
        const char* ksplit = use_fexp
            ? "q4_qsa_a10_attend_seqs_split_q8_full4_cow_fexp"
            : (full4 ? "q4_qsa_a10_attend_seqs_split_q8_full4_cow"
                     : "q4_qsa_a10_attend_seqs_split_q8_gen_cow");

        QsaA10SeqsCowSplitArgs a{};
        a.q = q;
        a.sel_ids = sel_ids;
        a.sel_count = sel_count;
        a.part_acc = part_acc;
        a.part_m = part_m;
        a.part_l = part_l;
        a.k_cs = k_cs;
        a.v_cs = v_cs;
        a.sel_cap = sel_cap;
        a.n_splits = n_splits;
        a.n_head = n_head;
        a.n_kv = n_kv;
        a.rows = rows;
        a.scale = scale;

        const void* refs[272]{};
        gpu::metal::Access modes[272]{};
        size_t sizes[272]{};
        size_t nr = 0;

        refs[nr] = q;         modes[nr] = gpu::metal::Access::R; sizes[nr++] = q_b;
        refs[nr] = sel_ids;   modes[nr] = gpu::metal::Access::R; sizes[nr++] = ids_b;
        refs[nr] = sel_count; modes[nr] = gpu::metal::Access::R; sizes[nr++] = cnt_b;
        refs[nr] = part_acc;  modes[nr] = gpu::metal::Access::W; sizes[nr++] = acc_b;
        refs[nr] = part_m;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;
        refs[nr] = part_l;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;

        const size_t kv_ref_start = nr;
        auto add_kv_ref = [&](const void* ptr) {
            if (!ptr) return;
            for (size_t i = kv_ref_start; i < nr; ++i) {
                if (refs[i] == ptr) return;
            }
            refs[nr] = ptr;
            modes[nr] = gpu::metal::Access::R;
            sizes[nr++] = 0ULL;
        };

        for (int r = 0; r < rows; ++r) {
            a.k_data[r] = seqs.k_data[r];
            a.k_scales[r] = seqs.k_scales[r];
            a.v_data[r] = seqs.v_data[r];
            a.v_scales[r] = seqs.v_scales[r];
            add_kv_ref(seqs.k_data[r]);
            add_kv_ref(seqs.v_data[r]);
            add_kv_ref(seqs.k_scales[r]);
            add_kv_ref(seqs.v_scales[r]);
            a.pfx_len[r] = seqs.pfx_len[r];
            if (seqs.pfx_len[r] > 0) {
                a.pfx_k_data[r] = seqs.pfx_k_data[r];
                a.pfx_k_scales[r] = seqs.pfx_k_scales[r];
                a.pfx_v_data[r] = seqs.pfx_v_data[r];
                a.pfx_v_scales[r] = seqs.pfx_v_scales[r];
                add_kv_ref(seqs.pfx_k_data[r]);
                add_kv_ref(seqs.pfx_v_data[r]);
                add_kv_ref(seqs.pfx_k_scales[r]);
                add_kv_ref(seqs.pfx_v_scales[r]);
            }
        }

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kv_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 272ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        q_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                        4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL});
        }

        dispatch(kLibName, qsa_a10_source(), ksplit, a, stream,
                 {uint32_t(rows), uint32_t(n_kv), uint32_t(n_splits)}, uint32_t(32 * n_gqa),
                 {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    } else {
        QsaA10SeqsSplitArgs a{};
        a.q = q;
        a.sel_ids = sel_ids;
        a.sel_count = sel_count;
        a.part_acc = part_acc;
        a.part_m = part_m;
        a.part_l = part_l;
        a.k_cs = k_cs;
        a.v_cs = v_cs;
        a.sel_cap = sel_cap;
        a.n_splits = n_splits;
        a.n_head = n_head;
        a.n_kv = n_kv;
        a.rows = rows;
        a.scale = scale;

        const void* refs[136]{};
        gpu::metal::Access modes[136]{};
        size_t sizes[136]{};
        size_t nr = 0;

        refs[nr] = q;         modes[nr] = gpu::metal::Access::R; sizes[nr++] = q_b;
        refs[nr] = sel_ids;   modes[nr] = gpu::metal::Access::R; sizes[nr++] = ids_b;
        refs[nr] = sel_count; modes[nr] = gpu::metal::Access::R; sizes[nr++] = cnt_b;
        refs[nr] = part_acc;  modes[nr] = gpu::metal::Access::W; sizes[nr++] = acc_b;
        refs[nr] = part_m;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;
        refs[nr] = part_l;    modes[nr] = gpu::metal::Access::W; sizes[nr++] = ml_b;

        const size_t kv_ref_start = nr;
        auto add_kv_ref = [&](const void* ptr) {
            for (size_t i = kv_ref_start; i < nr; ++i) {
                if (refs[i] == ptr) return;
            }
            refs[nr] = ptr;
            modes[nr] = gpu::metal::Access::R;
            sizes[nr++] = 0ULL;
        };

        for (int r = 0; r < rows; ++r) {
            a.k_data[r] = seqs.k_data[r];
            a.k_scales[r] = seqs.k_scales[r];
            a.v_data[r] = seqs.v_data[r];
            a.v_scales[r] = seqs.v_scales[r];
            add_kv_ref(seqs.k_data[r]);
            add_kv_ref(seqs.v_data[r]);
            if (is_q8) {
                add_kv_ref(seqs.k_scales[r]);
                add_kv_ref(seqs.v_scales[r]);
            }
        }

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kv_b = is_q8
                ? (2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 272ULL)
                : (4ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 256ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        q_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                        4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL});
        }

        const bool use_fexp = fexp && is_q8 && full4 && qsa_a10_fexp_ready();
        if (!use_fexp && !qsa_a10_ready()) return false;
        const char* ksplit = use_fexp
            ? "q4_qsa_a10_attend_seqs_split_q8_full4_fexp"
            : (is_q8
                   ? (full4 ? "q4_qsa_a10_attend_seqs_split_q8_full4" : "q4_qsa_a10_attend_seqs_split_q8_gen")
                   : (full4 ? "q4_qsa_a10_attend_seqs_split_f16_full4" : "q4_qsa_a10_attend_seqs_split_f16_gen"));

        dispatch(kLibName, qsa_a10_source(), ksplit, a, stream,
                 {uint32_t(rows), uint32_t(n_kv), uint32_t(n_splits)}, uint32_t(32 * n_gqa),
                 {refs, nr, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }

    launch_qsa_a10_merge(part_acc, part_m, part_l, acc_floats, ml_floats,
                         qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                         n_splits, n_head, rows, stream, merge_v2_on);
    return true;
}

}  // namespace metal_detail

void metal_qsa_a10_fast_set_override(int v) noexcept {
    g_override_qsa_a10_fast.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_fast_enabled() noexcept {
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    const int ov = g_override_qsa_a10_fast.load(std::memory_order_relaxed);
    bool on = false;
    if (ov >= 0) {
        on = (ov != 0);
    } else {
        static const bool env_on = [] {
            return metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_FAST") == 1;
        }();
        on = env_on;
    }
    if (!on) return false;
    return qsa_a10_ready();
}

void metal_qsa_a10_fexp_set_override(int v) noexcept {
    g_override_qsa_a10_fexp.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_fexp_enabled() noexcept {
    if (!metal_qsa_a10_fast_enabled()) return false;
    const int ov = g_override_qsa_a10_fexp.load(std::memory_order_relaxed);
    bool on = false;
    if (ov >= 0) {
        on = (ov != 0);
    } else {
        static const bool env_on = [] {
            return metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_FEXP") == 1;
        }();
        on = env_on;
    }
    if (!on) return false;
    return metal_detail::qsa_a10_fexp_ready();
}

void metal_qsa_a10_merge_v2_set_override(int v) noexcept {
    g_override_qsa_a10_merge_v2.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_merge_v2_enabled() noexcept {
    if (!metal_qsa_a10_fast_enabled()) return false;
    const int ov = g_override_qsa_a10_merge_v2.load(std::memory_order_relaxed);
    bool on = false;
    if (ov >= 0) {
        on = (ov != 0);
    } else {
        static const bool env_on = [] {
            return metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_MERGE_V2") == 1;
        }();
        on = env_on;
    }
    if (!on) return false;
    return metal_detail::qsa_a10_merge_v2_ready();
}

void metal_qsa_a10_cow_set_override(int v) noexcept {
    g_override_qsa_a10_cow.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_cow_enabled() noexcept {
    if (!metal_qsa_a10_fast_enabled()) return false;
    const int ov = g_override_qsa_a10_cow.load(std::memory_order_relaxed);
    bool on = false;
    if (ov >= 0) {
        on = (ov != 0);
    } else {
        static const bool env_on = [] {
            return metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_COW") == 1;
        }();
        on = env_on;
    }
    if (!on) return false;
    return metal_detail::qsa_a10_cow_ready();
}

void metal_qsa_seqs_split_boost_set_override(int v) noexcept {
    g_override_qsa_seqs_split_boost.store(v, std::memory_order_relaxed);
}

int metal_qsa_seqs_split_boost() noexcept {
    if (!metal_qsa_a10_fast_enabled() || !metal_qsa_a10_merge_v2_enabled()) return 0;
    const int ov = g_override_qsa_seqs_split_boost.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return (ov <= 1) ? ov : std::min(ov, 64);
    }
    static const int env_val = [] {
        return metal_detail::parse_qsa_seqs_split_boost_env(std::getenv("STRATA_METAL_QSA_SEQS_SPLIT_BOOST"));
    }();
    return env_val;
}

bool metal_qsa_seqs_split_boost_enabled() noexcept {
    return metal_qsa_seqs_split_boost() > 0;
}

void metal_qsa_decode_shared_pfx_set_override(int v) noexcept {
    g_override_qsa_decode_shared_pfx.store(v, std::memory_order_relaxed);
}

bool metal_qsa_decode_shared_pfx_enabled() noexcept {
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    const int ov = g_override_qsa_decode_shared_pfx.load(std::memory_order_relaxed);
    bool on = false;
    if (ov >= 0) {
        on = (ov != 0);
    } else {
        static const bool env_on = [] {
            return metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_DECODE_SHARED_PFX") == 1;
        }();
        on = env_on;
    }
    if (!on) return false;
    return metal_detail::qsa_a10_shared_pfx_ready();
}

void q4_qsa_a10_warm_pipelines() {
    if (metal_qsa_decode_shared_pfx_enabled()) {
        (void) metal_detail::qsa_a10_shared_pfx_ready();
    }
    if (!metal_qsa_a10_fast_enabled()) return;
    (void) qsa_a10_ready();
    (void) metal_detail::qsa_a10_nvfp4_ready();
    if (metal_qsa_a10_fexp_enabled()) {
        (void) metal_detail::qsa_a10_fexp_ready();
        (void) metal_detail::qsa_a10_nvfp4_fexp_ready();
    }
    if (metal_qsa_a10_merge_v2_enabled()) (void) metal_detail::qsa_a10_merge_v2_ready();
    if (metal_qsa_a10_cow_enabled()) {
        (void) metal_detail::qsa_a10_cow_ready();
        if (metal_qsa_a10_fexp_enabled()) (void) metal_detail::qsa_a10_cow_fexp_ready();
    }
}

bool q4_qsa_a10_score_shared_pfx(const float* idx_q, const QsaA10SharedPfxScoreDesc& desc,
                                 float* score, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block,
                                 bool f16_idx, void* stream) {
    if (!metal_qsa_decode_shared_pfx_enabled()) return false;
    return metal_detail::qsa_a10_score_shared_pfx_raw(
        idx_q, desc, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        f16_idx, stream, /*dev_k=*/f16_idx);
}

bool q4_qsa_a10_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       const float* qg, void* out_xh, float* out_f32, void* q8_out,
                       float* part_buf, size_t part_floats,
                       int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!metal_qsa_a10_fast_enabled()) return false;
    return metal_detail::qsa_a10_attend_raw(
        q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
        qg, out_xh, out_f32, q8_out, part_buf, part_floats,
        dim, n_head, n_kv, rows, scale, ring, stream,
        metal_qsa_a10_fexp_enabled());
}

bool q4_qsa_a10_attend_nvfp4_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                 const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                 const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                 float* part_buf, size_t part_floats,
                                 int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!metal_qsa_a10_fast_enabled()) return false;
    return metal_detail::qsa_a10_attend_nvfp4_raw(
        q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
        qg, out_xh, out_f32, q8_out, part_buf, part_floats,
        dim, n_head, n_kv, rows, scale, ring, stream,
        metal_qsa_a10_fexp_enabled());
}

bool q4_qsa_a10_attend_seqs(const float* q, const Q4MetalKvSeqs& seqs,
                            const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                            const float* qg, void* out_xh, float* out_f32, void* q8_out,
                            float* part_buf, size_t part_floats,
                            int dim, int n_head, int n_kv, float scale, void* stream) {
    if (!metal_qsa_a10_fast_enabled()) return false;
    const int n_check = std::min(seqs.n_rows, Q4MetalKvSeqs::kMax);
    bool any_pfx = false;
    for (int r = 0; r < n_check; ++r) {
        if (seqs.pfx_len[r] < 0) return false;
        if (seqs.pfx_len[r] > 0) {
            any_pfx = true;
        }
    }
    if (any_pfx && !metal_qsa_a10_cow_enabled()) return false;
    return metal_detail::qsa_a10_attend_seqs_raw(
        q, seqs, sel_ids, sel_cap, sel_count,
        qg, out_xh, out_f32, q8_out, part_buf, part_floats,
        dim, n_head, n_kv, scale, stream,
        metal_qsa_a10_fexp_enabled());
}

}  // namespace strata::poly
