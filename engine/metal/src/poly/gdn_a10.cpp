// metal/src/poly/gdn_a10.cpp - Opt-in Apple10 fused GDN decode + direct FP16 output for dense_a10 B.wo.
#include "gdn_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gdn_a10";
constexpr const char* kLibNameBf16 = "poly_gdn_a10_bf16";
constexpr const char* kLibNameCommitV2 = "poly_gdn_commit_v2";
constexpr const char* kLibNameCommitV2Bf16 = "poly_gdn_commit_v2_bf16";
constexpr const char* kLibNameAdjoint = "poly_gdn_adjoint";
constexpr const char* kLibNameAdjointBf16 = "poly_gdn_adjoint_bf16";
constexpr const char* kLibNameAdjointSeqs = "poly_gdn_adjoint_seqs";
constexpr const char* kLibNameAdjointSeqsBf16 = "poly_gdn_adjoint_seqs_bf16";
constexpr int kMaxVHeads = 64;
constexpr size_t kHeadDoneCount = 1024ULL;  // up to 16 seqs * 64 v_heads
constexpr size_t kHeadDoneBytes = kHeadDoneCount * sizeof(uint32_t);  // 4 KiB
constexpr size_t kHeadDoneWideCount = 64ULL * 64ULL;  // up to 64 seqs * 64 v_heads (allocated lazily)
constexpr size_t kHeadDoneWideBytes = kHeadDoneWideCount * sizeof(uint32_t);  // 16 KiB
constexpr uint32_t kHeadDonePadStride = 32u;  // 128 B Apple Silicon cacheline per head
constexpr size_t kHeadDonePaddedBytes =
    size_t(kMaxVHeads) * size_t(kHeadDonePadStride) * sizeof(uint32_t);  // 8 KiB (covers up to 64 solo heads)

std::atomic<int> g_override_gdn_a10{-1};
std::atomic<int> g_override_gdn_a10_seqs{-1};
std::atomic<int> g_override_gdn_commit_v2{-1};
std::atomic<int> g_override_gdn_a10_pad_head_done{-1};
std::atomic<int> g_override_gdn_a10_tree16_compact{-1};
std::atomic<int> g_override_gdn_a10_tree_adjoint{-1};
std::atomic<int> g_override_gdn_a10_seqs_adjoint{-1};
std::atomic<int> g_override_gdn_state_bf16{-1};
std::atomic<uint64_t> g_adjoint_dispatch_count{0};
std::atomic<uint64_t> g_adjoint_seqs_dispatch_count{0};

bool gdn_a10_seqs_flag_on() noexcept {
    const int ov = g_override_gdn_a10_seqs.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS") == 1;
    }();
    return env_on;
}

bool gdn_commit_v2_flag_on() noexcept {
    const int ov = g_override_gdn_commit_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_COMMIT_V2") == 1;
    }();
    return env_on;
}

struct GdnA10Args {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    const float* past = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    float* state = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const PolyTreeSpec16* d_tree = nullptr;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t rows = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    uint32_t head_done_stride = 1u;
};
static_assert(sizeof(GdnA10Args) == 152);

struct GdnA10RoSeqsArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GdnA10RoSeqsArgs) == 1664);
static_assert(sizeof(GdnA10RoSeqsArgs) < 4096);

static_assert(sizeof(PolyTreeSpec) == 160);
static_assert(offsetof(PolyTreeSpec, n) == 0);
static_assert(offsetof(PolyTreeSpec, is_linear) == 1);
static_assert(offsetof(PolyTreeSpec, parent) == 8);
static_assert(offsetof(PolyTreeSpec, depth) == 16);
static_assert(offsetof(PolyTreeSpec, branch_slot) == 24);
static_assert(offsetof(PolyTreeSpec, mask) == 32);
static_assert(offsetof(PolyTreeSpec, anc) == 48);
static_assert(offsetof(PolyTreeSpec, gdn_anc) == 112);
static_assert(offsetof(PolyTreeSpec, ple_anc) == 136);

struct GdnA10RoSeqsTreeArgs {
    const float* qkv_gate = nullptr;
    const float* beta_alpha = nullptr;
    const float* conv_w = nullptr;
    float* ro_raw_qkv = nullptr;
    float* ro_qkv = nullptr;
    float* ro_alpha = nullptr;
    float* ro_beta = nullptr;
    const float* dt = nullptr;
    const float* a_vec = nullptr;
    const float* o_norm = nullptr;
    float* gated_io = nullptr;
    void* out_xh = nullptr;
    uint32_t* head_done = nullptr;
    const void* past[Q4GdnRoSeqs::kMaxSeqs]{};
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t first[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t total_rows = 0;
    int32_t n_seqs = 0;
    int32_t conv_dim = 0;
    float eps = 0.0f;
    const PolyTreeSpec* d_trees = nullptr;
    int32_t tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
};
static_assert(sizeof(GdnA10RoSeqsTreeArgs) == 1928);
static_assert(sizeof(GdnA10RoSeqsTreeArgs) < 4096);
static_assert(offsetof(GdnA10RoSeqsTreeArgs, d_trees) == 1664);
static_assert(offsetof(GdnA10RoSeqsTreeArgs, tree_idx) == 1672);

struct GdnA10CommitV2Args {
    const void* layers = nullptr;
    uint64_t path_lo = 0;
    uint64_t path_hi = 0;
    int32_t v_heads = 0;
    int32_t k_heads = 0;
    int32_t n_keep = 0;
    int32_t state_blocks = 0;
    int32_t use_path = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GdnA10CommitV2Args) == 48);

// Lazy, process-lifetime per-head arrival counter buffers (never freed mid-capture).
// - head_done: 4 KiB unpadded (used when STRATA_METAL_GDN_A10_PAD_HEAD_DONE=0 and by multi-seq RO_SEQS).
// - head_done_padded: 8 KiB 128B-cacheline-padded (stride 32 uint32s/head, allocated ONLY when
//   STRATA_METAL_GDN_A10_PAD_HEAD_DONE=1 on Apple10).
// 0 bytes allocated on non-Apple10 or when STRATA_METAL_GDN_A10=0 or STRATA_METAL_DENSE_A10=0.
struct GdnA10Scratch {
    std::mutex mu;
    std::atomic<void*> head_done{nullptr};
    std::atomic<void*> head_done_padded{nullptr};
    std::atomic<void*> head_done_wide{nullptr};
    std::vector<void*> orphaned;
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;
    bool padded_failed = false;
    bool wide_failed = false;

    ~GdnA10Scratch() {
        void* p0 = head_done.load(std::memory_order_relaxed);
        void* p1 = head_done_padded.load(std::memory_order_relaxed);
        void* p2 = head_done_wide.load(std::memory_order_relaxed);
        if (p0 || p1 || p2 || !orphaned.empty()) {
            gpu::device_synchronize();
            if (p0) gpu::free_device(p0);
            if (p1) gpu::free_device(p1);
            if (p2) gpu::free_device(p2);
            for (void* op : orphaned) {
                if (op) gpu::free_device(op);
            }
        }
    }

    void* ensure_buf(std::atomic<void*>& slot, bool& fail_flag, size_t bytes, void* stream) {
        if (void* p = slot.load(std::memory_order_acquire)) return p;
        if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (void* p = slot.load(std::memory_order_relaxed)) return p;
        if (fail_flag) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, bytes) != gpu::kSuccess || !p) {
            fail_flag = true;
            return nullptr;
        }
        bool zero_ok = false;
        if (void* hv = gpu::host_view(p)) {
            std::memset(hv, 0, bytes);
            zero_ok = true;
        } else {
            zero_ok = (gpu::memset_device(p, 0, bytes) == gpu::kSuccess);
        }
        alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (!zero_ok) {
            // Keep allocation until process exit rather than freeing mid-stream.
            orphaned.push_back(p);
            fail_flag = true;
            return nullptr;
        }
        slot.store(p, std::memory_order_release);
        return p;
    }

    uint32_t* ensure(void* stream = nullptr) {
        return static_cast<uint32_t*>(ensure_buf(head_done, failed, kHeadDoneBytes, stream));
    }

    uint32_t* ensure_for(size_t need_count, void* stream = nullptr) {
        if (need_count <= kHeadDoneCount) return ensure(stream);
        if (need_count > kHeadDoneWideCount) return nullptr;
        return static_cast<uint32_t*>(ensure_buf(head_done_wide, wide_failed, kHeadDoneWideBytes, stream));
    }

    uint32_t* ensure_padded(void* stream = nullptr) {
        return static_cast<uint32_t*>(ensure_buf(head_done_padded, padded_failed, kHeadDonePaddedBytes, stream));
    }

    uint32_t* acquire_solo_head_done(void* stream, uint32_t& out_stride) {
        if (metal_detail::gdn_a10_pad_head_done_flag_on()) {
            if (uint32_t* p = ensure_padded(stream)) {
                out_stride = kHeadDonePadStride;
                return p;
            }
            if (void* p0 = head_done.load(std::memory_order_acquire)) {
                out_stride = 1u;
                return static_cast<uint32_t*>(p0);
            }
            return nullptr;
        }
        if (uint32_t* p = ensure(stream)) {
            out_stride = 1u;
            return p;
        }
        return nullptr;
    }
};

GdnA10Scratch& gdn_a10_scratch() {
    static GdnA10Scratch s;
    return s;
}

bool gdn_a10_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            const char* k0 = bf16 ? "poly_a10_gdn_fused_ro_p8_bf16" : "poly_a10_gdn_fused_ro_p8";
            const char* k1 = bf16 ? "poly_a10_gdn_state_out_h_ro_p16_bf16" : "poly_a10_gdn_state_out_h_ro_p16";
            const char* k2 = bf16 ? "poly_a10_gdn_state_out_h_mut_p16_bf16" : "poly_a10_gdn_state_out_h_mut_p16";
            return strata::poly::metal_detail::pipeline(lib, src.c_str(), k0, err) != nullptr &&
                   strata::poly::metal_detail::pipeline(lib, src.c_str(), k1, err) != nullptr &&
                   strata::poly::metal_detail::pipeline(lib, src.c_str(), k2, err) != nullptr;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_commit_v2_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameCommitV2Bf16 : kLibNameCommitV2;
            const auto& src = bf16 ? metal_detail::gdn_a10_commit_v2_bf16_source()
                                   : metal_detail::gdn_a10_commit_v2_source();
            const char* kn = bf16 ? "q4_gdn_commit_all_layers_v2_kernel_bf16"
                                  : "q4_gdn_commit_all_layers_v2_kernel";
            auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kn, err, /*fast_math=*/true);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_adjoint_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameAdjointBf16 : kLibNameAdjoint;
            const auto& src = bf16 ? metal_detail::gdn_a10_adjoint_bf16_source()
                                   : metal_detail::gdn_a10_adjoint_source();
            const char* k2 = bf16 ? "poly_a10_gdn_adjoint_s2_v2_p16_bf16"
                                  : "poly_a10_gdn_adjoint_s2_v2_p16";
            auto* p1 = strata::poly::metal_detail::pipeline(lib, src.c_str(),
                                            "poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm", err, /*fast_math=*/true);
            auto* p2 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k2, err, /*fast_math=*/true);
            return p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p2 != nullptr && gpu::metal::max_threads(p2) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_adjoint_seqs_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameAdjointSeqsBf16 : kLibNameAdjointSeqs;
            const auto& src = bf16 ? metal_detail::gdn_a10_adjoint_seqs_bf16_source()
                                   : metal_detail::gdn_a10_adjoint_seqs_source();
            const char* k16 = bf16 ? "poly_a10_gdn_adjoint_seqs_s2_p16_bf16"
                                   : "poly_a10_gdn_adjoint_seqs_s2_p16";
            const char* k8 = bf16 ? "poly_a10_gdn_adjoint_seqs_s2_p8_bf16"
                                  : "poly_a10_gdn_adjoint_seqs_s2_p8";
            auto* p1 = strata::poly::metal_detail::pipeline(lib, src.c_str(),
                                            "poly_a10_gdn_conv_l2_gates_ro_seqs_tree_tgsm", err, /*fast_math=*/true);
            auto* p16 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k16, err, /*fast_math=*/true);
            auto* p8 = strata::poly::metal_detail::pipeline(lib, src.c_str(), k8, err, /*fast_math=*/true);
            return p1 != nullptr && gpu::metal::max_threads(p1) >= 128u &&
                   p16 != nullptr && gpu::metal::max_threads(p16) >= 128u &&
                   p8 != nullptr && gpu::metal::max_threads(p8) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_state_bf16_probe_ok() noexcept {
    static const bool ok = [] {
        static constexpr const char* kProbeSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void poly_gdn_bf16_probe(device const bfloat4* in [[buffer(0)]],
                                device bfloat4* out [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    float4 v = float4(in[tid]);
    out[tid] = bfloat4(v);
}
)";
        try {
            std::string err;
            return strata::poly::metal_detail::pipeline("poly_gdn_bf16_probe", kProbeSrc, "poly_gdn_bf16_probe", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_a10_tree16_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            const char* kn = bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p32_bf16"
                                  : "poly_a10_gdn_state_out_h_ro_tree16_p32";
            auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kn, err);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_tree16_compact_ready(int mode, bool state_bf16 = false) noexcept {
    auto compile_one = [](const char* kname, bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), kname, err);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        switch (mode) {
        case 1: {
            static const bool ok1b = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p16_b2_bf16", true);
            return ok1b;
        }
        case 2: {
            static const bool ok2b = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p32_b2_bf16", true);
            return ok2b;
        }
        case 3: {
            static const bool ok3b = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p16_b4_bf16", true);
            return ok3b;
        }
        default:
            return false;
        }
    }
    switch (mode) {
    case 1: {
        static const bool ok1 = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p16_b2", false);
        return ok1;
    }
    case 2: {
        static const bool ok2 = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p32_b2", false);
        return ok2;
    }
    case 3: {
        static const bool ok3 = compile_one("poly_a10_gdn_state_out_h_ro_tree16_p16_b4", false);
        return ok3;
    }
    default:
        return false;
    }
}

bool gdn_a10_seqs_tree_ready(bool state_bf16 = false) noexcept {
    auto compile = [](bool bf16) -> bool {
        try {
            std::string err;
            const char* lib = bf16 ? kLibNameBf16 : kLibName;
            const auto& src = bf16 ? metal_detail::gdn_a10_bf16_source() : metal_detail::gdn_a10_source();
            static constexpr const char* kTreeKernelsFp32[] = {
                "poly_a10_gdn_fused_ro_seqs_tree_p16",
                "poly_a10_gdn_fused_ro_seqs_tree_p32",
                "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8",
                "poly_a10_gdn_fused_ro_seqs_tree2_p8",
            };
            static constexpr const char* kTreeKernelsBf16[] = {
                "poly_a10_gdn_fused_ro_seqs_tree_p16_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree_p32_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8_bf16",
                "poly_a10_gdn_fused_ro_seqs_tree2_p8_bf16",
            };
            const char* const* ks = bf16 ? kTreeKernelsBf16 : kTreeKernelsFp32;
            for (int i = 0; i < 4; ++i) {
                auto* p = strata::poly::metal_detail::pipeline(lib, src.c_str(), ks[i], err);
                if (p == nullptr || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    };
    if (state_bf16) {
        static const bool ok_bf16 = compile(true);
        return ok_bf16;
    }
    static const bool ok = compile(false);
    return ok;
}

bool gdn_a10_shape_fits(int s_dim, int v_heads, int k_heads, int rows) noexcept {
    return s_dim == 128 && k_heads > 0 && v_heads > 0 && v_heads <= kMaxVHeads &&
           (v_heads % k_heads) == 0 && rows >= 1 && rows <= 32;
}

bool gdn_a10_seqs_shape_fits(int s_dim, int v_heads, int k_heads, int total_rows) noexcept {
    return s_dim == 128 && k_heads > 0 && v_heads > 0 && v_heads <= kMaxVHeads &&
           (v_heads % k_heads) == 0 && total_rows >= 1 && total_rows <= 512;
}

// Pure P=8 mini-tree kernel selector based solely on segs.rows[si] (ICB/batch_graph safe).
// Precondition: non-truncated canonical trees (dt_spec->n <= segs.rows[si] and branch_slot[u] < n_branch <= 2,
// as enforced by Engine::step_windows()). Any rooted tree with >= 2 nodes of out-degree >= 2 has >= 4 non-root
// edges (n >= 5), so max_srows <= 4 mathematically guarantees branch_slot[u] <= 0 without reading dynamic
// d_trees during ICB capture. Direct callers passing truncated 2-branch trees (segs.rows[si] < dt_spec->n with
// max_srows <= 4) must pass p_tiles = 16 or 32.
int select_gdn_a10_tree_p8_variant(const Q4GdnRoSeqs& segs) noexcept {
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return -1;
    int max_srows = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int sr = segs.rows[si];
        if (sr < 1 || sr > 8) return -1;
        if (sr > max_srows) max_srows = sr;
    }
    return (max_srows <= 4) ? metal_detail::kTgsm1CtP8 : metal_detail::kTgsm2P8;
}

}  // namespace

namespace metal_detail {

const std::string& gdn_a10_source() {
    static const std::string src = read_source(STRATA_POLY_GDN_A10_SOURCE);
    return src;
}

const std::string& gdn_a10_commit_v2_source() {
    static const std::string src = std::string("#define STRATA_GDN_COMMIT_V2 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_source() {
    static const std::string src = std::string("#define STRATA_GDN_ADJOINT 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_commit_v2_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_COMMIT_V2 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_ADJOINT 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_seqs_source() {
    static const std::string src = std::string("#define STRATA_GDN_ADJOINT_SEQS 1\n") + gdn_a10_source();
    return src;
}

const std::string& gdn_a10_adjoint_seqs_bf16_source() {
    static const std::string src =
        std::string("#define STRATA_GDN_ADJOINT_SEQS 1\n#define STRATA_GDN_BF16 1\n") + gdn_a10_source();
    return src;
}

size_t gdn_a10_scratch_allocated_bytes() noexcept {
    return gdn_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

int parse_gdn_a10_mode_str(const char* raw) noexcept {
    if (!raw || !*raw) return 1;
    const std::string_view sv(raw);
    if (sv == "0" || sv == "off" || sv == "false" || sv == "no") return 0;
    if (sv == "2") return 2;
    if (sv == "16") return 16;
    if (sv == "1" || sv == "on" || sv == "true" || sv == "yes") return 1;
    return 0;
}

int parse_gdn_a10_tree16_compact_str(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    const std::string_view sv(raw);
    if (sv == "1") return 1;
    if (sv == "2") return 2;
    if (sv == "3") return 3;
    return 0;
}

bool gdn_a10_pad_head_done_flag_on() noexcept {
    const int ov = g_override_gdn_a10_pad_head_done.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_PAD_HEAD_DONE") == 1;
    }();
    return env_on;
}

bool gdn_a10_tree_adjoint_flag_on() noexcept {
    const int ov = g_override_gdn_a10_tree_adjoint.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_TREE_ADJOINT") == 1;
    }();
    return env_on;
}

bool gdn_a10_seqs_adjoint_flag_on() noexcept {
    const int ov = g_override_gdn_a10_seqs_adjoint.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_A10_SEQS_ADJOINT") == 1;
    }();
    return env_on;
}

bool gdn_state_bf16_flag_on() noexcept {
    const int ov = g_override_gdn_state_bf16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_STATE_BF16") == 1;
    }();
    return env_on;
}

bool gdn_a10_fused_ro_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                          const float* past, float* ro_raw_qkv, float* ro_qkv,
                          float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                          const float* state, const float* o_norm, float* gated_io,
                          void* out_xh, uint32_t* head_done,
                          int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                          uint32_t head_done_stride, bool state_bf16) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.past = past;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b +
                               st_b + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 10ULL * uint64_t(rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    const void* ptrs[15] = {
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
        dt, a_vec, state, o_norm, gated_io, out_xh, head_done,
    };
    const gpu::metal::Access modes[15] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW,
    };
    const size_t sizes[15] = {
        qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b,
        vh_b, vh_b, st_b, on_b, gated_b, xh_b, hd_b,
    };

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_p8_bf16" : "poly_a10_gdn_fused_ro_p16_bf16")
                            : ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_p8" : "poly_a10_gdn_fused_ro_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), 1u, 1u}, 128u,
             {ptrs, 15u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                               const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                               float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                               const float* o_norm, float* gated_io,
                               void* out_xh, uint32_t* head_done,
                               int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                               bool state_bf16) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || int64_t(first) + int64_t(srows) > int64_t(total_rows) ||
            !segs.past[si] || !segs.state[si]) {
            return false;
        }
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + st_b * uint64_t(segs.n) + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    constexpr size_t kMaxRes = 13 + 2 * Q4GdnRoSeqs::kMaxSeqs;
    const void* ptrs[kMaxRes]{};
    gpu::metal::Access modes[kMaxRes]{};
    size_t sizes[kMaxRes]{};
    size_t nr = 0;
    ptrs[nr] = qkv_gate;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = qg_b;
    ptrs[nr] = beta_alpha; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = ba_b;
    ptrs[nr] = conv_w;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = cw_b;
    ptrs[nr] = ro_raw_qkv; modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_qkv;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_alpha;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = ro_beta;    modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = dt;         modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = a_vec;      modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = o_norm;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = on_b;
    ptrs[nr] = gated_io;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    ptrs[nr] = head_done;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    // Register ORIGINAL host/device pointers so Metal ICB replay calls useResource() on every per-seq buffer.
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_p16_bf16")
                            : ((p_tiles == 8) ? "poly_a10_gdn_fused_ro_seqs_p8" : "poly_a10_gdn_fused_ro_seqs_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_tree_variant_raw(int variant, const float* qkv_gate, const float* beta_alpha,
                                            const float* conv_w, const Q4GdnRoSeqs& segs,
                                            float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                            const float* dt, const float* a_vec,
                                            const float* o_norm, float* gated_io,
                                            void* out_xh, uint32_t* head_done,
                                            const PolyTreeSpec* d_trees, const int* seq_ids,
                                            int s_dim, int v_heads, int k_heads, int total_rows,
                                            float eps, void* stream, bool state_bf16) {
    const char* kname = nullptr;
    int p_tiles = 0;
    switch (variant) {
        case kTgsm2P16:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree_p16_bf16" : "poly_a10_gdn_fused_ro_seqs_tree_p16";
            p_tiles = 16;
            break;
        case kTgsm2P32:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree_p32_bf16" : "poly_a10_gdn_fused_ro_seqs_tree_p32";
            p_tiles = 32;
            break;
        case kTgsm1CtP8:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_tree1_ct_p8";
            p_tiles = 8;
            break;
        case kTgsm2P8:
            kname = state_bf16 ? "poly_a10_gdn_fused_ro_seqs_tree2_p8_bf16" : "poly_a10_gdn_fused_ro_seqs_tree2_p8";
            p_tiles = 8;
            break;
        default: return false;
    }
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done || !d_trees) {
        return false;
    }
    if (state_bf16 && !gdn_a10_seqs_tree_ready(true)) return false;

    void* dp_trees = nullptr;
    if (gpu::host_device_pointer_raw(&dp_trees, const_cast<PolyTreeSpec*>(d_trees)) != gpu::kSuccess || !dp_trees) {
        return false;
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsTreeArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.d_trees = static_cast<const PolyTreeSpec*>(dp_trees);

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > 8 ||
            int64_t(first) + int64_t(srows) > int64_t(total_rows) || !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = seq_ids ? seq_ids[si] : si;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;

        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
        a.tree_idx[si] = tidx;
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);
    const size_t trees_b = (static_cast<size_t>(max_tree_idx) + 1u) * sizeof(PolyTreeSpec);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + st_b * uint64_t(segs.n) + on_b + 2ULL * gated_b + xh_b + trees_b;
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    constexpr size_t kMaxRes = 14 + 2 * Q4GdnRoSeqs::kMaxSeqs;
    const void* ptrs[kMaxRes]{};
    gpu::metal::Access modes[kMaxRes]{};
    size_t sizes[kMaxRes]{};
    size_t nr = 0;
    ptrs[nr] = qkv_gate;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = qg_b;
    ptrs[nr] = beta_alpha; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = ba_b;
    ptrs[nr] = conv_w;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = cw_b;
    ptrs[nr] = ro_raw_qkv; modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_qkv;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = qkv_b;
    ptrs[nr] = ro_alpha;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = ro_beta;    modes[nr] = gpu::metal::Access::W;  sizes[nr++] = ab_b;
    ptrs[nr] = dt;         modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = a_vec;      modes[nr] = gpu::metal::Access::R;  sizes[nr++] = vh_b;
    ptrs[nr] = o_norm;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = on_b;
    ptrs[nr] = gated_io;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = gated_b;
    ptrs[nr] = out_xh;     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = xh_b;
    ptrs[nr] = head_done;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = hd_b;
    // Register ORIGINAL host/device pointers so Metal ICB replay calls useResource() on every buffer.
    ptrs[nr] = d_trees;    modes[nr] = gpu::metal::Access::R;  sizes[nr++] = trees_b;
    for (int si = 0; si < segs.n; ++si) {
        ptrs[nr] = segs.past[si];  modes[nr] = gpu::metal::Access::R; sizes[nr++] = past_b;
        ptrs[nr] = segs.state[si]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = st_b;
    }

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {ptrs, nr, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_fused_ro_seqs_tree_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                    const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                    float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                    const float* o_norm, float* gated_io,
                                    void* out_xh, uint32_t* head_done,
                                    const PolyTreeSpec* d_trees, const int* seq_ids,
                                    int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                    bool state_bf16) {
    int variant = -1;
    if (p_tiles == 8) {
        variant = select_gdn_a10_tree_p8_variant(segs);
        if (variant < 0) return false;
    } else if (p_tiles == 16) {
        variant = kTgsm2P16;
    } else if (p_tiles == 32) {
        variant = kTgsm2P32;
    } else {
        return false;
    }
    return gdn_a10_fused_ro_seqs_tree_variant_raw(variant, qkv_gate, beta_alpha, conv_w, segs,
                                                  ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                  o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                  s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16);
}

bool gdn_a10_state_out_h_raw(bool ro, const float* qkv_gate, const float* qkv,
                             const float* alpha, const float* beta, float* state,
                             const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                             int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                             uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return false;
    if (!qkv_gate || !qkv || !alpha || !beta || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (state_bf16 && !gdn_a10_ready(true)) return false;

    constexpr int kP = 16;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.ro_qkv = const_cast<float*>(qkv);
    a.ro_alpha = const_cast<float*>(alpha);
    a.ro_beta = const_cast<float*>(beta);
    a.state = state;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = (ro ? st_b : 2ULL * st_b) + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b;
        const uint64_t flops = 6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    const void* ptrs[9] = {qkv_gate, qkv, alpha, beta, state, o_norm, gated_io, out_xh, head_done};
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        ro ? gpu::metal::Access::R : gpu::metal::Access::RW,
        gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::RW,
    };
    const size_t sizes[9] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b};

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16
                            ? (ro ? "poly_a10_gdn_state_out_h_ro_p16_bf16" : "poly_a10_gdn_state_out_h_mut_p16_bf16")
                            : (ro ? "poly_a10_gdn_state_out_h_ro_p16" : "poly_a10_gdn_state_out_h_mut_p16");
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {ptrs, 9u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_state_out_h_ro_tree16_raw(const float* qkv_gate, const float* qkv,
                                       const float* alpha, const float* beta, const float* state,
                                       const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                       const PolyTreeSpec16* d_tree,
                                       int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                       uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return false;
    if (!qkv_gate || !qkv || !alpha || !beta || !state || !o_norm || !gated_io || !out_xh || !head_done || !d_tree) {
        return false;
    }
    if (state_bf16 && !gdn_a10_tree16_ready(true)) return false;

    constexpr int kP = 32;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.ro_qkv = const_cast<float*>(qkv);
    a.ro_alpha = const_cast<float*>(alpha);
    a.ro_beta = const_cast<float*>(beta);
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.d_tree = d_tree;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = st_b + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b + tree_b;
        const uint64_t flops = 6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    const void* ptrs[10] = {qkv_gate, qkv, alpha, beta, state, o_norm, gated_io, out_xh, head_done, d_tree};
    const gpu::metal::Access modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t sizes[10] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b};

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    const char* kname = state_bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p32_bf16"
                                   : "poly_a10_gdn_state_out_h_ro_tree16_p32";
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {ptrs, 10u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_state_out_h_ro_tree16_compact_raw(int compact_mode, const float* qkv_gate, const float* qkv,
                                               const float* alpha, const float* beta, const float* state,
                                               const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                               const PolyTreeSpec16* d_tree,
                                               int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                               uint32_t head_done_stride, bool state_bf16) {
    if (compact_mode < 1 || compact_mode > 3) return false;
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return false;
    if (!qkv_gate || !qkv || !alpha || !beta || !state || !o_norm || !gated_io || !out_xh || !head_done || !d_tree) {
        return false;
    }
    if (state_bf16 && !gdn_a10_tree16_compact_ready(compact_mode, true)) return false;

    int kP = 16;
    const char* kname = state_bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p16_b2_bf16"
                                   : "poly_a10_gdn_state_out_h_ro_tree16_p16_b2";
    if (compact_mode == 2) {
        kP = 32;
        kname = state_bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p32_b2_bf16"
                           : "poly_a10_gdn_state_out_h_ro_tree16_p32_b2";
    } else if (compact_mode == 3) {
        kP = 16;
        kname = state_bf16 ? "poly_a10_gdn_state_out_h_ro_tree16_p16_b4_bf16"
                           : "poly_a10_gdn_state_out_h_ro_tree16_p16_b4";
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.ro_qkv = const_cast<float*>(qkv);
    a.ro_alpha = const_cast<float*>(alpha);
    a.ro_beta = const_cast<float*>(beta);
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.d_tree = d_tree;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = st_b + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b + tree_b;
        const uint64_t flops = 6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }

    const void* ptrs[10] = {qkv_gate, qkv, alpha, beta, state, o_norm, gated_io, out_xh, head_done, d_tree};
    const gpu::metal::Access modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t sizes[10] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b};

    const char* lib = state_bf16 ? kLibNameBf16 : kLibName;
    const auto& src = state_bf16 ? gdn_a10_bf16_source() : gdn_a10_source();
    dispatch(lib, src, kname, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {ptrs, 10u, true, nullptr, modes, sizes});
    return true;
}

bool gdn_a10_commit_all_layers_v2_dispatch(const void* dev_layers, uint64_t path_lo, uint64_t path_hi,
                                           int n_layers, int s_dim, int v_heads, int k_heads, int n_keep,
                                           bool use_path, const void* const* refs, const uint8_t* modes,
                                           size_t n_refs, void* stream, bool state_bf16) {
    if (!dev_layers || n_layers <= 0 || n_keep <= 0 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 ||
        (k_heads & 3) != 0 || (v_heads & 3) != 0 || (v_heads % k_heads) != 0) {
        return false;
    }
    if (use_path && n_keep > 16) return false;
    if (!gdn_commit_v2_ready(state_bf16)) return false;

    const int conv_heads = 2 * k_heads + v_heads;
    const int state_blocks = v_heads * 8;
    const int conv_blocks = (conv_heads + 3) / 4;

    GdnA10CommitV2Args a{};
    a.layers = dev_layers;
    a.path_lo = path_lo;
    a.path_hi = path_hi;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.n_keep = n_keep;
    a.state_blocks = state_blocks;
    a.use_path = use_path ? 1 : 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t st_b = (state_bf16 ? 2ULL : 4ULL) * uint64_t(n_layers) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(n_layers) * uint64_t(n_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    const char* lib = state_bf16 ? kLibNameCommitV2Bf16 : kLibNameCommitV2;
    const auto& src = state_bf16 ? gdn_a10_commit_v2_bf16_source() : gdn_a10_commit_v2_source();
    const char* kn = state_bf16 ? "q4_gdn_commit_all_layers_v2_kernel_bf16" : "q4_gdn_commit_all_layers_v2_kernel";
    dispatch(lib, src, kn, a, stream,
             {uint32_t(state_blocks + conv_blocks), uint32_t(n_layers), 1u}, 128u,
             {refs, n_refs, true, nullptr, reinterpret_cast<const gpu::metal::Access*>(modes), nullptr},
             0u, /*fast_math=*/true);
    return true;
}

namespace {

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

}  // namespace

bool gdn_a10_adjoint_tree16_raw(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                const float* past, float* ro_raw_qkv, float* ro_qkv,
                                float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                const float* state, const float* o_norm, float* gated_io,
                                void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                                int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                uint32_t head_done_stride, bool state_bf16) {
    if (head_done_stride < 1u || head_done_stride > 64u) return false;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    // Validate 16B alignment for Stage-2 float4/half4 accesses (and 8B for bfloat4 state) BEFORE dispatching Stage 1.
    const bool st_ok = state_bf16 ? is_aligned8(state) : is_aligned16(state);
    if (!is_aligned16(qkv_gate) || !is_aligned16(ro_qkv) || !st_ok ||
        !is_aligned16(o_norm) || !is_aligned16(gated_io) || !is_aligned16(out_xh)) {
        return false;
    }
    if (!gdn_a10_adjoint_ready(state_bf16)) return false;
    g_adjoint_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10Args a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.past = past;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.state = const_cast<float*>(state);
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.d_tree = d_tree;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.rows = rows;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.head_done_stride = head_done_stride;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(v_heads) * size_t(head_done_stride);
    const size_t tree_b = sizeof(PolyTreeSpec16);

    const char* lib = state_bf16 ? kLibNameAdjointBf16 : kLibNameAdjoint;
    const auto& src = state_bf16 ? gdn_a10_adjoint_bf16_source() : gdn_a10_adjoint_source();
    const char* s2_name = state_bf16 ? "poly_a10_gdn_adjoint_s2_v2_p16_bf16" : "poly_a10_gdn_adjoint_s2_v2_p16";

    // Dispatch 1: Stage-1 TGSM conv4 + SiLU + L2 + gates (no vr[16] stack spill).
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b + 2ULL * vh_b +
                               (d_tree ? tree_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(rows) * uint64_t(conv_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }
    const void* s1_ptrs[11] = {
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec, d_tree,
    };
    const gpu::metal::Access s1_modes[11] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
    };
    const size_t s1_sizes[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b, vh_b, vh_b, tree_b};
    dispatch(lib, src, "poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm", a, stream,
             {uint32_t(conv_heads), 1u, 1u}, 128u,
             {s1_ptrs, d_tree ? 11u : 10u, true, nullptr, s1_modes, s1_sizes}, 0u, /*fast_math=*/true);

    // Dispatch 2: Stage-2 adjoint query back-propagation + zero-loop-barrier vec4 epilogue (P=16, MAX_M=16).
    constexpr int kP = 16;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = st_b + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b + xh_b +
                               (d_tree ? tree_b : 0ULL);
        const uint64_t flops = 4ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }
    const void* s2_ptrs[10] = {qkv_gate, ro_qkv, ro_alpha, ro_beta, state, o_norm, gated_io, out_xh, head_done, d_tree};
    const gpu::metal::Access s2_modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R,
    };
    const size_t s2_sizes[10] = {qg_b, qkv_b, ab_b, ab_b, st_b, on_b, gated_b, xh_b, hd_b, tree_b};
    dispatch(lib, src, s2_name, a, stream,
             {uint32_t(v_heads * kP), 1u, 1u}, 128u,
             {s2_ptrs, d_tree ? 10u : 9u, true, nullptr, s2_modes, s2_sizes}, 0u, /*fast_math=*/true);
    return true;
}

bool gdn_a10_adjoint_seqs_raw(int p_tiles, bool state_bf16,
                              const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* o_norm, float* gated_io,
                              void* out_xh, uint32_t* head_done,
                              const PolyTreeSpec* d_trees, const int* seq_ids,
                              int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream) {
    if (p_tiles != 8 && p_tiles != 16) return false;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return false;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return false;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return false;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !out_xh || !head_done) {
        return false;
    }
    if (!is_aligned16(qkv_gate) || !is_aligned16(ro_qkv) || !is_aligned16(o_norm) ||
        !is_aligned16(gated_io) || !is_aligned16(out_xh)) {
        return false;
    }

    void* dp_trees = nullptr;
    if (d_trees != nullptr) {
        if (gpu::host_device_pointer_raw(&dp_trees, const_cast<PolyTreeSpec*>(d_trees)) != gpu::kSuccess || !dp_trees) {
            return false;
        }
    }

    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    GdnA10RoSeqsTreeArgs a{};
    a.qkv_gate = qkv_gate;
    a.beta_alpha = beta_alpha;
    a.conv_w = conv_w;
    a.ro_raw_qkv = ro_raw_qkv;
    a.ro_qkv = ro_qkv;
    a.ro_alpha = ro_alpha;
    a.ro_beta = ro_beta;
    a.dt = dt;
    a.a_vec = a_vec;
    a.o_norm = o_norm;
    a.gated_io = gated_io;
    a.out_xh = out_xh;
    a.head_done = head_done;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.d_trees = static_cast<const PolyTreeSpec*>(dp_trees);

    int max_tree_idx = 0;
    for (int si = 0; si < segs.n; ++si) {
        const int first = segs.first[si];
        const int srows = segs.rows[si];
        if (first < 0 || srows < 1 || srows > 8 ||
            int64_t(first) + int64_t(srows) > int64_t(total_rows) || !segs.past[si] || !segs.state[si]) {
            return false;
        }
        const int tidx = d_trees ? (seq_ids ? seq_ids[si] : si) : 0;
        if (tidx < 0) return false;
        if (tidx > max_tree_idx) max_tree_idx = tidx;

        for (int sj = 0; sj < si; ++sj) {
            const int end_i = first + srows;
            const int end_j = segs.first[sj] + segs.rows[sj];
            if (!(end_i <= segs.first[sj] || end_j <= first)) return false;
        }

        void* dp = nullptr;
        void* ds = nullptr;
        if (gpu::host_device_pointer_raw(&dp, const_cast<float*>(segs.past[si])) != gpu::kSuccess || !dp ||
            gpu::host_device_pointer_raw(&ds, const_cast<float*>(segs.state[si])) != gpu::kSuccess || !ds) {
            return false;
        }
        if (state_bf16 ? (!is_aligned8(segs.state[si]) || !is_aligned8(ds))
                       : (!is_aligned16(segs.state[si]) || !is_aligned16(ds))) {
            return false;
        }
        a.first[si] = first;
        a.rows[si] = srows;
        a.past[si] = dp;
        a.state[si] = ds;
        a.tree_idx[si] = tidx;
    }

    if (!gdn_a10_adjoint_seqs_ready(state_bf16)) return false;
    g_adjoint_seqs_dispatch_count.fetch_add(1ULL, std::memory_order_relaxed);

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t gated_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xh_b = 2ULL * size_t(total_rows) * size_t(d_inner);
    const size_t hd_b = 4ULL * size_t(segs.n) * size_t(v_heads);
    const size_t trees_b = (static_cast<size_t>(max_tree_idx) + 1u) * sizeof(PolyTreeSpec);

    const char* lib = state_bf16 ? kLibNameAdjointSeqsBf16 : kLibNameAdjointSeqs;
    const auto& src = state_bf16 ? gdn_a10_adjoint_seqs_bf16_source() : gdn_a10_adjoint_seqs_source();
    const char* s2_name = state_bf16
                              ? ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_s2_p8_bf16"
                                                : "poly_a10_gdn_adjoint_seqs_s2_p16_bf16")
                              : ((p_tiles == 8) ? "poly_a10_gdn_adjoint_seqs_s2_p8"
                                                : "poly_a10_gdn_adjoint_seqs_s2_p16");

    // Dispatch 1: Stage-1 TGSM conv4 + SiLU + L2 + gates across all sequences.
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b +
                               2ULL * vh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 10ULL * uint64_t(total_rows) * uint64_t(conv_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }
    constexpr size_t kMaxS1Res = 10 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s1_ptrs[kMaxS1Res]{};
    gpu::metal::Access s1_modes[kMaxS1Res]{};
    size_t s1_sizes[kMaxS1Res]{};
    size_t s1_nr = 0;
    s1_ptrs[s1_nr] = qkv_gate;   s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = qg_b;
    s1_ptrs[s1_nr] = beta_alpha; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = ba_b;
    s1_ptrs[s1_nr] = conv_w;     s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = cw_b;
    s1_ptrs[s1_nr] = ro_raw_qkv; s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_qkv;     s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = qkv_b;
    s1_ptrs[s1_nr] = ro_alpha;   s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = ro_beta;    s1_modes[s1_nr] = gpu::metal::Access::W; s1_sizes[s1_nr++] = ab_b;
    s1_ptrs[s1_nr] = dt;         s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    s1_ptrs[s1_nr] = a_vec;      s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = vh_b;
    if (d_trees) {
        s1_ptrs[s1_nr] = d_trees; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = trees_b;
    }
    for (int si = 0; si < segs.n; ++si) {
        s1_ptrs[s1_nr] = segs.past[si]; s1_modes[s1_nr] = gpu::metal::Access::R; s1_sizes[s1_nr++] = past_b;
    }
    dispatch(lib, src, "poly_a10_gdn_conv_l2_gates_ro_seqs_tree_tgsm", a, stream,
             {uint32_t(conv_heads), uint32_t(segs.n), 1u}, 128u,
             {s1_ptrs, s1_nr, true, nullptr, s1_modes, s1_sizes}, 0u, /*fast_math=*/true);

    // Dispatch 2: Stage-2 multi-sequence adjoint query back-propagation + zero-loop-barrier vec4 epilogue.
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = st_b * uint64_t(segs.n) + qkv_b + 2ULL * ab_b + qg_b + on_b + 2ULL * gated_b +
                               xh_b + (d_trees ? trees_b : 0ULL);
        const uint64_t flops = 4ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim) +
                               6ULL * uint64_t(total_rows) * uint64_t(d_inner);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, bytes, flops});
    }
    constexpr size_t kMaxS2Res = 9 + Q4GdnRoSeqs::kMaxSeqs;
    const void* s2_ptrs[kMaxS2Res]{};
    gpu::metal::Access s2_modes[kMaxS2Res]{};
    size_t s2_sizes[kMaxS2Res]{};
    size_t s2_nr = 0;
    s2_ptrs[s2_nr] = qkv_gate;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qg_b;
    s2_ptrs[s2_nr] = ro_qkv;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = qkv_b;
    s2_ptrs[s2_nr] = ro_alpha;  s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = ro_beta;   s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = ab_b;
    s2_ptrs[s2_nr] = o_norm;    s2_modes[s2_nr] = gpu::metal::Access::R;  s2_sizes[s2_nr++] = on_b;
    s2_ptrs[s2_nr] = gated_io;  s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = gated_b;
    s2_ptrs[s2_nr] = out_xh;    s2_modes[s2_nr] = gpu::metal::Access::W;  s2_sizes[s2_nr++] = xh_b;
    s2_ptrs[s2_nr] = head_done; s2_modes[s2_nr] = gpu::metal::Access::RW; s2_sizes[s2_nr++] = hd_b;
    if (d_trees) {
        s2_ptrs[s2_nr] = d_trees; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = trees_b;
    }
    for (int si = 0; si < segs.n; ++si) {
        s2_ptrs[s2_nr] = segs.state[si]; s2_modes[s2_nr] = gpu::metal::Access::R; s2_sizes[s2_nr++] = st_b;
    }
    dispatch(lib, src, s2_name, a, stream,
             {uint32_t(v_heads * p_tiles), uint32_t(segs.n), 1u}, 128u,
             {s2_ptrs, s2_nr, true, nullptr, s2_modes, s2_sizes}, 0u, /*fast_math=*/true);
    return true;
}

uint64_t gdn_a10_adjoint_dispatch_count_for_test() noexcept {
    return g_adjoint_dispatch_count.load(std::memory_order_relaxed);
}

uint64_t gdn_a10_adjoint_seqs_dispatch_count_for_test() noexcept {
    return g_adjoint_seqs_dispatch_count.load(std::memory_order_relaxed);
}

uint32_t* gdn_a10_ensure_head_done_for_test(size_t need_count, void* stream) {
    return gdn_a10_scratch().ensure_for(need_count, stream);
}

}  // namespace metal_detail

int metal_gdn_a10_mode() noexcept {
    const int ov = g_override_gdn_a10.load(std::memory_order_relaxed);
    if (ov >= 0) {
        if (ov == 0 || ov == 1 || ov == 2 || ov == 16) return ov;
        return 0;
    }
    static const int env_mode = [] {
        return metal_detail::parse_gdn_a10_mode_str(std::getenv("STRATA_METAL_GDN_A10"));
    }();
    return env_mode;
}

void metal_gdn_a10_set_override(int v) noexcept {
    g_override_gdn_a10.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_enabled() noexcept {
    if (metal_gdn_a10_mode() == 0) return false;
    if (!metal_dense_a10_enabled()) return false;
    return gdn_a10_ready();
}

bool metal_gdn_a10_seqs_enabled() noexcept {
    return metal_gdn_a10_enabled() && gdn_a10_seqs_flag_on();
}

void metal_gdn_a10_set_seqs_override(int v) noexcept {
    g_override_gdn_a10_seqs.store(v, std::memory_order_relaxed);
}

bool metal_gdn_commit_v2_enabled() noexcept {
    if (!gdn_commit_v2_flag_on()) return false;
    if (!metal_dense_a10_enabled()) return false;
    return gdn_commit_v2_ready();
}

void metal_gdn_commit_v2_set_override(int v) noexcept {
    g_override_gdn_commit_v2.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_pad_head_done_enabled() noexcept {
    return metal_gdn_a10_enabled() && metal_detail::gdn_a10_pad_head_done_flag_on();
}

void metal_gdn_a10_set_pad_head_done_override_for_test(int v) noexcept {
    g_override_gdn_a10_pad_head_done.store(v, std::memory_order_relaxed);
}

int metal_gdn_a10_tree16_compact_mode() noexcept {
    const int ov = g_override_gdn_a10_tree16_compact.load(std::memory_order_relaxed);
    if (ov >= 0) return (ov >= 1 && ov <= 3) ? ov : 0;
    static const int env_mode = [] {
        return metal_detail::parse_gdn_a10_tree16_compact_str(std::getenv("STRATA_METAL_GDN_A10_TREE16_COMPACT"));
    }();
    return env_mode;
}

void metal_gdn_a10_set_tree16_compact_override(int v) noexcept {
    g_override_gdn_a10_tree16_compact.store(v, std::memory_order_relaxed);
}

bool metal_gdn_a10_tree_adjoint_enabled() noexcept {
    if (!metal_detail::gdn_a10_tree_adjoint_flag_on()) return false;
    if (!metal_gdn_a10_enabled()) return false;
    return gdn_a10_adjoint_ready(false);
}

void metal_gdn_a10_set_tree_adjoint_override(int v) noexcept {
    g_override_gdn_a10_tree_adjoint.store(v, std::memory_order_relaxed);
}

bool metal_gdn_state_bf16_hw_supported(const metal_detail::MetalHwTopo& topo) noexcept {
    return topo.is_apple10 || topo.gpu_gen >= 15;
}

void metal_gdn_state_bf16_set_override(int v) noexcept {
    g_override_gdn_state_bf16.store(v, std::memory_order_relaxed);
}

bool metal_gdn_state_bf16_enabled() noexcept {
    if (!metal_detail::gdn_state_bf16_flag_on()) return false;
    const auto& topo = metal_detail::hw_topo();
    if (!metal_gdn_state_bf16_hw_supported(topo)) {
        static std::once_flag once_hw;
        std::call_once(once_hw, [&topo] {
            std::fprintf(stderr,
                         "strata-poly: STRATA_METAL_GDN_STATE_BF16=1 requires Apple GPU gen >= 15 (M3/M4/M5+); "
                         "got gpu_gen=%d, falling back to FP32\n",
                         topo.gpu_gen);
        });
        return false;
    }
    if (!gdn_state_bf16_probe_ok()) {
        static std::once_flag once_probe;
        std::call_once(once_probe, [] {
            std::fprintf(stderr,
                         "strata-poly: STRATA_METAL_GDN_STATE_BF16=1 MSL bfloat4 probe failed; "
                         "falling back to FP32\n");
        });
        return false;
    }
    return true;
}

bool metal_gdn_a10_seqs_adjoint_enabled(bool state_bf16) noexcept {
    if (!metal_detail::gdn_a10_seqs_adjoint_flag_on()) return false;
    if (!metal_gdn_a10_enabled()) return false;
    return gdn_a10_adjoint_seqs_ready(state_bf16);
}

void metal_gdn_a10_set_seqs_adjoint_override(int v) noexcept {
    g_override_gdn_a10_seqs_adjoint.store(v, std::memory_order_relaxed);
}

void warm_gdn_a10_pipelines() {
    const bool warm_bf16 = metal_gdn_state_bf16_enabled();
    if (metal_gdn_a10_enabled()) {
        static const bool warmed = [] {
            const auto& src = metal_detail::gdn_a10_source();
            std::string err;
            static constexpr const char* kKernels[] = {
                "poly_a10_gdn_fused_ro_p8",
                "poly_a10_gdn_fused_ro_p16",
                "poly_a10_gdn_state_out_h_ro_p16",
                "poly_a10_gdn_state_out_h_mut_p16",
            };
            for (const char* k : kKernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
            return true;
        }();
        (void) warmed;
        if (warm_bf16) {
            static const bool warmed_bf16 = [] {
                const auto& src = metal_detail::gdn_a10_bf16_source();
                std::string err;
                static constexpr const char* kKernelsBf16[] = {
                    "poly_a10_gdn_fused_ro_p8_bf16",
                    "poly_a10_gdn_fused_ro_p16_bf16",
                    "poly_a10_gdn_state_out_h_ro_p16_bf16",
                    "poly_a10_gdn_state_out_h_mut_p16_bf16",
                };
                for (const char* k : kKernelsBf16) {
                    strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), k, err);
                }
                return true;
            }();
            (void) warmed_bf16;
        }
        auto& sc = gdn_a10_scratch();
        if (metal_detail::gdn_a10_pad_head_done_flag_on()) {
            (void) sc.ensure_padded(nullptr);
        } else {
            (void) sc.ensure(nullptr);
        }
        const int compact_mode = metal_gdn_a10_tree16_compact_mode();
        if (compact_mode != 0) {
            (void) gdn_a10_tree16_compact_ready(compact_mode, false);
            if (warm_bf16) (void) gdn_a10_tree16_compact_ready(compact_mode, true);
        }
        if (metal_gdn_a10_tree_adjoint_enabled() && warm_bf16) {
            (void) gdn_a10_adjoint_ready(true);
        }
        if (metal_gdn_a10_seqs_adjoint_enabled(warm_bf16)) {
            (void) sc.ensure(nullptr);
        }
        if (metal_gdn_a10_seqs_enabled()) {
            (void) sc.ensure(nullptr);
            static const bool warmed_seqs = [] {
                const auto& src = metal_detail::gdn_a10_source();
                std::string err;
                static constexpr const char* kSeqsKernels[] = {
                    "poly_a10_gdn_fused_ro_seqs_p8",
                    "poly_a10_gdn_fused_ro_seqs_p16",
                };
                for (const char* k : kSeqsKernels) {
                    strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
                }
                return true;
            }();
            (void) warmed_seqs;
            if (warm_bf16) {
                static const bool warmed_seqs_bf16 = [] {
                    const auto& src = metal_detail::gdn_a10_bf16_source();
                    std::string err;
                    static constexpr const char* kSeqsKernelsBf16[] = {
                        "poly_a10_gdn_fused_ro_seqs_p8_bf16",
                        "poly_a10_gdn_fused_ro_seqs_p16_bf16",
                    };
                    for (const char* k : kSeqsKernelsBf16) {
                        strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), k, err);
                    }
                    return true;
                }();
                (void) warmed_seqs_bf16;
            }
        }
    }
    if (metal_gdn_commit_v2_enabled()) {
        static const bool warmed_commit_v2 = [] {
            const auto& src = metal_detail::gdn_a10_commit_v2_source();
            std::string err;
            (void) strata::poly::metal_detail::pipeline(kLibNameCommitV2, src.c_str(),
                                        "q4_gdn_commit_all_layers_v2_kernel", err, /*fast_math=*/true);
            return true;
        }();
        (void) warmed_commit_v2;
        if (warm_bf16) (void) gdn_commit_v2_ready(true);
    }
}

void warm_gdn_a10_seqs_tree_pipelines(bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return;
    (void) gdn_a10_scratch().ensure(nullptr);
    (void) gdn_a10_seqs_tree_ready(state_bf16);
    if (metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) {
        (void) gdn_a10_adjoint_seqs_ready(state_bf16);
    }
}

void* metal_gdn_a10_decode_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const float* past, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* state, const float* o_norm, float* gated_io,
                              int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                              bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    if (metal_gdn_a10_tree_adjoint_enabled() && rows <= 16 &&
        metal_detail::gdn_a10_adjoint_tree16_raw(
            qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, state, o_norm, gated_io, out_xh, head_done, /*d_tree=*/nullptr,
            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return out_xh;
    }

    const int mode = metal_gdn_a10_mode();
    if (mode == 2) {
        // Validate all Stage 2 invariants BEFORE dispatching Stage 1 so nullptr has strictly 0 GPU side effects.
        if (hd_stride < 1u || hd_stride > 64u) return nullptr;
        if (state_bf16 && !gdn_a10_ready(true)) return nullptr;
        if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
        if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
              reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
        if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;
        metal_detail::q4_gdn_conv_l2_gates_ro_launch(qkv_gate, beta_alpha, conv_w, past,
                                                     ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
                                                     dt, a_vec, s_dim, v_heads, k_heads, rows, eps, stream);
        if (!metal_detail::gdn_a10_state_out_h_raw(/*ro=*/true, qkv_gate, ro_qkv, ro_alpha, ro_beta,
                                                   const_cast<float*>(state), o_norm, gated_io, out_xh, head_done,
                                                   s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
            return nullptr;
        }
        return out_xh;
    }

    const int p_tiles = (mode == 16) ? 16 : 8;
    if (!metal_detail::gdn_a10_fused_ro_raw(p_tiles, qkv_gate, beta_alpha, conv_w, past,
                                            ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                            state, o_norm, gated_io, out_xh, head_done,
                                            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                     const float* past, float* ro_raw_qkv, float* ro_qkv,
                                     float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                     const float* state, const float* o_norm, float* gated_io,
                                     const PolyTreeSpec16* d_tree,
                                     int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                     bool state_bf16) {
    if (!metal_gdn_a10_enabled() || !gdn_a10_tree16_ready(state_bf16)) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows) || rows > 16) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !state || !o_norm || !gated_io || !d_tree) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    if (metal_gdn_a10_tree_adjoint_enabled() && rows <= 16 &&
        metal_detail::gdn_a10_adjoint_tree16_raw(
            qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
            dt, a_vec, state, o_norm, gated_io, out_xh, head_done, d_tree,
            s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return out_xh;
    }

    // Validate all Stage 2 invariants BEFORE dispatching Stage 1 so nullptr has strictly 0 GPU side effects.
    if (hd_stride < 1u || hd_stride > 64u) return nullptr;
    if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
    if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
          reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
    if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;

    metal_detail::q4_gdn_conv_l2_gates_ro_tree16_launch(qkv_gate, beta_alpha, conv_w, past,
                                                        ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
                                                        dt, a_vec, d_tree, s_dim, v_heads, k_heads, rows, eps, stream);
    const int compact_mode = metal_gdn_a10_tree16_compact_mode();
    if (compact_mode != 0 && gdn_a10_tree16_compact_ready(compact_mode, state_bf16)) {
        if (metal_detail::gdn_a10_state_out_h_ro_tree16_compact_raw(
                compact_mode, qkv_gate, ro_qkv, ro_alpha, ro_beta,
                state, o_norm, gated_io, out_xh, head_done, d_tree,
                s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
            return out_xh;
        }
    }
    if (!metal_detail::gdn_a10_state_out_h_ro_tree16_raw(qkv_gate, ro_qkv, ro_alpha, ro_beta,
                                                         state, o_norm, gated_io, out_xh, head_done, d_tree,
                                                         s_dim, v_heads, k_heads, rows, eps, stream, hd_stride,
                                                         state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                   float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                   const float* o_norm, float* gated_io,
                                   int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                   bool state_bf16) {
    if (!metal_gdn_a10_seqs_enabled()) return nullptr;
    const int mode = metal_gdn_a10_mode();
    if (mode == 2) return nullptr;  // Mode 2 falls back cleanly to q4_gdn_decode_fused_seqs_ro
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t* head_done = gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (!head_done) return nullptr;

    const int p_tiles = (mode == 16) ? 16 : 8;
    if (!metal_detail::gdn_a10_fused_ro_seqs_raw(p_tiles, qkv_gate, beta_alpha, conv_w, segs,
                                                 ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                 o_norm, gated_io, out_xh, head_done,
                                                 s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs_adjoint(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_io,
                                           const PolyTreeSpec* d_trees, const int* seq_ids,
                                           int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                           void* stream, bool state_bf16) {
    if (!metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) return nullptr;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    for (int si = 0; si < segs.n; ++si) {
        if (segs.rows[si] < 1 || segs.rows[si] > 8) return nullptr;
    }
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t* head_done = gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (!head_done) return nullptr;

    const int p_tiles = (metal_gdn_a10_mode() == 1) ? 8 : 16;
    if (!metal_detail::gdn_a10_adjoint_seqs_raw(p_tiles, state_bf16, qkv_gate, beta_alpha, conv_w, segs,
                                                ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                s_dim, v_heads, k_heads, total_rows, eps, stream)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_ro_seqs_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* gated_io,
                                        const PolyTreeSpec* d_trees, const int* seq_ids,
                                        int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                        void* stream, int p_tiles, bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    const int eff_p = (p_tiles == 0) ? 8 : p_tiles;
    if (eff_p != 8 && eff_p != 16 && eff_p != 32) return nullptr;
    if (!gdn_a10_seqs_tree_ready(state_bf16)) return nullptr;
    if (!gdn_a10_seqs_shape_fits(s_dim, v_heads, k_heads, total_rows)) return nullptr;
    if (segs.n < 1 || segs.n > Q4GdnRoSeqs::kMaxSeqs) return nullptr;
    if (size_t(segs.n) * size_t(v_heads) > kHeadDoneWideCount) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !ro_raw_qkv || !ro_qkv || !ro_alpha || !ro_beta ||
        !dt || !a_vec || !o_norm || !gated_io || !d_trees) {
        return nullptr;
    }
    if (eff_p == 8 && select_gdn_a10_tree_p8_variant(segs) < 0) return nullptr;

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, total_rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t* head_done = gdn_a10_scratch().ensure_for(size_t(segs.n) * size_t(v_heads), stream);
    if (!head_done) return nullptr;

    if (!metal_detail::gdn_a10_fused_ro_seqs_tree_raw(eff_p, qkv_gate, beta_alpha, conv_w, segs,
                                                      ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec,
                                                      o_norm, gated_io, out_xh, head_done, d_trees, seq_ids,
                                                      s_dim, v_heads, k_heads, total_rows, eps, stream, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

void* metal_gdn_a10_decode_mutable(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                   const float* dt, const float* a_vec, float* state, const float* o_norm,
                                   float* gated_io, int s_dim, int v_heads, int k_heads, int rows,
                                   float eps, void* stream, bool state_bf16) {
    if (!metal_gdn_a10_enabled()) return nullptr;
    if (!gdn_a10_shape_fits(s_dim, v_heads, k_heads, rows)) return nullptr;
    if (!qkv_gate || !beta_alpha || !conv_w || !past || !qkv_tmp || !alpha_tmp || !beta_tmp ||
        !dt || !a_vec || !state || !o_norm || !gated_io) {
        return nullptr;
    }

    const int d_inner = v_heads * s_dim;
    void* out_xh = metal_dense_a10_xh_buf(d_inner, rows, /*use_sh_slot=*/false, stream);
    if (!out_xh) return nullptr;
    uint32_t hd_stride = 1u;
    uint32_t* head_done = gdn_a10_scratch().acquire_solo_head_done(stream, hd_stride);
    if (!head_done) return nullptr;

    // Validate all Stage 2 invariants BEFORE dispatching Stage 1 (which mutates S.past in-place)
    // so returning nullptr has strictly 0 GPU side effects.
    if (hd_stride < 1u || hd_stride > 64u) return nullptr;
    if (state_bf16 && !gdn_a10_ready(true)) return nullptr;
    if ((reinterpret_cast<uintptr_t>(state) & (state_bf16 ? 7ULL : 15ULL)) != 0ULL) return nullptr;
    if (((reinterpret_cast<uintptr_t>(qkv_gate) | reinterpret_cast<uintptr_t>(o_norm) |
          reinterpret_cast<uintptr_t>(gated_io)) & 15ULL) != 0ULL) return nullptr;
    if ((reinterpret_cast<uintptr_t>(out_xh) & 7ULL) != 0ULL) return nullptr;

    metal_detail::q4_gdn_conv_l2_gates_launch(qkv_gate, beta_alpha, conv_w, past,
                                              qkv_tmp, alpha_tmp, beta_tmp, dt, a_vec,
                                              s_dim, v_heads, k_heads, rows, eps, stream);
    if (!metal_detail::gdn_a10_state_out_h_raw(/*ro=*/false, qkv_gate, qkv_tmp, alpha_tmp, beta_tmp,
                                               state, o_norm, gated_io, out_xh, head_done,
                                               s_dim, v_heads, k_heads, rows, eps, stream, hd_stride, state_bf16)) {
        return nullptr;
    }
    return out_xh;
}

}  // namespace strata::poly
