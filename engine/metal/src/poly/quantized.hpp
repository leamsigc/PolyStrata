#pragma once
#include "strata/gpu/metal.hpp"
#include <cstdint>
#include <string>
namespace strata::kernels {
struct MmvqIds;
// Run all picks, but choose the K1 reduction width for one independent sequence.
bool native_mmvq_ids(int type, const MmvqIds& a, int count, int ni, int no, void* stream, int picks_per_seq);
}
namespace strata::poly {
/// Alias-safe epoch guard for reusing X_i8 + Xs inside dq_store across SameX dense INT8 prefill calls.
/// Epoch 0 disables caching / never reuses. Active epoch is thread_local so concurrent threads never clobber
/// each other and restoring epoch 0 never wipes a cached entry until invalidated or overwritten.
uint64_t dense_i8_x_epoch() noexcept;
void set_dense_i8_x_epoch(uint64_t epoch) noexcept;
void invalidate_dense_i8_x_cache() noexcept;
void invalidate_dense_i8_x_cache_if(uint64_t epoch) noexcept;
void clear_dense_i8_prequant() noexcept;
/// Runtime ablation toggle for STRATA_METAL_DENSE_I8_XCACHE (default on when STRATA_METAL_DENSE_I8 is active).
void set_dense_i8_x_cache_enabled(bool on) noexcept;
/// RAII guard that sets the calling thread's dense INT8 X_i8 cache epoch and restores the previous epoch on exit.
struct DenseI8EpochScope {
    uint64_t prev = 0;
    explicit DenseI8EpochScope(uint64_t ep) noexcept : prev(dense_i8_x_epoch()) {
        set_dense_i8_x_epoch(ep);
    }
    ~DenseI8EpochScope() {
        set_dense_i8_x_epoch(prev);
    }
    DenseI8EpochScope(const DenseI8EpochScope&) = delete;
    DenseI8EpochScope& operator=(const DenseI8EpochScope&) = delete;
};
}
namespace strata::poly::metal_detail {
struct QArgs {
    const void* p[24]{};
    uint64_t stride=0,xstride=0,ystride=0,offset=0;
    int ni=0,no=0,rows=0,count=0,every=1,kind=0;
};
static_assert(sizeof(QArgs)==248);

void qrun(const std::string&,const QArgs&,void*,gpu::metal::Grid,size_t=0);
const char* quant_name(int);
/// The GPU is Apple10 (M5 family), probed once (honors hw_topo test override).
bool is_apple10();
/// Active Apple10 16-row decode tile mode (0=off, 1=large-matrix auto/1, 2=all).
int metal_mulr16_mode();
/// GPU expert deduplication table size (256 on >=16 GPU cores or Apple10 under autotune, 64 elsewhere).
int metal_dedup_max_count() noexcept;
/// Matrix-unit backend for Mmq::mul / mm_gemm_ex: Metal 4 MPP (mm.metal), pure Metal 3 simdgroup (mm_m3.metal),
/// or scalar Q8_1 fallback (None).
enum class MmBackend : int { None = 0, Metal3Simdgroup = 1, Metal4Mpp = 2 };
/// Active matrix-unit backend (honors STRATA_METAL_MM_BACKEND and set_mm_backend_for_test).
MmBackend mm_backend();
const char* mm_backend_name();
/// Test override: -1 = env/auto, 0 = None (scalar), 1 = Metal3Simdgroup, 2 = Metal4Mpp.
void set_mm_backend_for_test(int mode) noexcept;
/// Concatenated MSL 3.1 source for poly_mm_m3 (block_source() + mm_m3.metal), for runtime dispatch and compile gates.
const std::string& mm_m3_source();
/// Mmq::quantize() keeps rows of `cols` values in fp16 and Mmq::mul() multiplies them on the matrix units (mm.metal
/// on Metal 4, mm_m3.metal on Metal 3): with --metal-optimize, where the active matrix backend compiles and cols
/// divides the backend's K step (mm_tile.tk on Metal 4, 32 on Metal 3). Else q8_1 rows and poly_mul, as before.
bool mm_rows(int64_t cols);
bool mm_gemm_ready();
/// Active Metal FlashAttention backend ("metal4", "metal3-mma", or "scalar").
const char* metal_flash_backend_name();
enum class GemmPrec : int { F32 = 0, F16 = 1, F16_BF16 = 2, BF16 = 3 };
/// y (m rows of n floats) = a (m rows of k values) times b (n rows of k values) by matmul2d, fp32/fp16/bf16 rows where
/// they lie (mm.metal's poly_gemm).  False when the matrix units are not there (as mm_rows()): nothing is queued.
bool mm_gemm(const void* a,const void* b,float* y,int m,int n,int k,bool f32,void* stream);
bool mm_gemm_ex(const void* a,const void* b,float* y,int m,int n,int k,GemmPrec prec,void* stream);
void to_half(const float* x,void* out_h,int64_t cols,int64_t ld,int64_t rows,void* stream);
/// Off: q8_1 rows and poly_mul even where mm_rows() could hold (STRATA_METAL_MM=0 sets it at start), for tests and
/// comparisons.
void allow_mm_rows(bool on);
/// mm.metal's tile as "rows,outputs,values,simdgroups" (an instance mm.metal has); null: the default.  For benchmarks.
void set_mm_tile(const char* tile);
/// Test hook: mode -1 = env default, 0 = off, 1 = k256, 2 = row; force_non_a10 bypasses is_apple10() guard;
/// min_n / min_k / max_k >= 0 override the shape gates (-1 keeps env default; max_k = 0 means unlimited).
void set_dense_i8_mode(int mode, bool force_non_a10 = false, int min_n = -1, int min_k = -1, int max_k = -1);
/// Test hook: mode -1 = env default, 0 = off, 1 = on; force_non_a10 bypasses is_apple10() / use_gemm_64() guard.
void set_gemm_auto_tile_mode(int mode, bool force_non_a10 = false);
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_GEMM_SPLITK.
void set_gemm_splitk_mode(int mode);
/// Test hook: mode -1 = env default, 0 = off, 1 = on.
void set_mm_16x32_mode(int mode);
/// Test hook: parse an MM tile string ("TM,TN,TK,SG" or "TMxTNxTKxSG") using the same validator as STRATA_METAL_MM_TILE*.
bool parse_mm_tile_str(const char* s, int& tm, int& tn, int& tk, int& sg);
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DQ_CACHE_I8.
void set_dq_cache_i8_enabled_for_test(int mode);
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_Q8_DECODE_V2;
/// fast_mode -1 = env/default, 0 = fast2, 1 = fast4_2, 2 = fast4.
void set_q8_decode_v2_for_test(int mode, int fast_mode = -1) noexcept;
bool metal_q8_decode_v2_enabled() noexcept;
int metal_q8_fast_mode() noexcept;
/// M5 decode fast-path toggle (STRATA_METAL_M5_DECODE, unset = is_apple10()) and test override (-1/0/1).
bool metal_m5_decode_enabled();
void set_m5_decode_for_test(int mode) noexcept;
/// Specialized multi-row IQ4_XS decode kernels (STRATA_METAL_IQ4XS_FAST, unset = Apple10 && > 24 GiB,
/// or verified Apple9 M4 with autotune ON: gpu_gen>=16, 8..16 GPU cores, <= 24 GiB)
/// and test override (-1 = env/auto, 0 = off, 1 = on).
bool metal_iq4xs_fast_enabled();
void set_iq4xs_fast_for_test(int mode) noexcept;
/// Opt-in Apple10 Metal 4 prefill acceleration (STRATA_METAL_PREFILL_A10, default 0).
/// Gated on hw_topo().is_apple10 && gpu::metal::optimize() (unless test force_non_a10 is set).
bool metal_prefill_a10_enabled() noexcept;
/// Sub-toggle for Apple10 dense INT8 & narrow-N prefill promotion (STRATA_METAL_PREFILL_A10_DENSE, default ON when master is ON).
bool metal_prefill_a10_dense_enabled() noexcept;
/// Test hook: master/dense in {-1 = env default, 0 = off, 1 = on}; force_non_a10 bypasses is_apple10() guard.
void set_prefill_a10_for_test(int master, int dense = -1, bool force_non_a10 = false) noexcept;
/// Test hook to force a specific poly_gemm_i8_row tile or Split-K variant (Auto = production selector).
enum class DenseI8RowTile : int { Auto = 0, T64x32 = 1, T64x64 = 2, T128x64 = 3, SplitK2_64x64 = 4, SplitK2_128x64 = 5 };
void set_dense_i8_row_tile_for_test(DenseI8RowTile tile) noexcept;
/// Opt-in Apple10 dense INT8 small-N SplitK2_128x64 promotion and 128-thread quantizer trimming for K <= 2048
/// (STRATA_METAL_DENSE_I8_SPLITK_SMALL_N, default 0).
bool dense_i8_splitk_small_n_enabled() noexcept;
/// Test hook: mode -1 = env default, 0 = off, 1 = on for STRATA_METAL_DENSE_I8_SPLITK_SMALL_N.
void set_dense_i8_splitk_small_n_for_test(int mode) noexcept;
/// Read-only MSL source for poly_mm (block_source() + mm.metal), for compile checks and parity tests.
const std::string& mm_source();
/// Release one active DqStore lease (paired with DqStoreLease / dense_i8_prepare_prequant_row_x).
void dq_store_end_lease() noexcept;
/// RAII lease on DqStore device scratch: keeps DqStore pinned against concurrent release_uncaptured()
/// until the caller finishes encoding GPU commands using `ptr`.
struct DqStoreLease {
    void* ptr = nullptr;
    bool leased = false;

    DqStoreLease() = default;
    DqStoreLease(void* p, bool is_leased) noexcept : ptr(p), leased(is_leased) {}
    DqStoreLease(const DqStoreLease&) = delete;
    DqStoreLease& operator=(const DqStoreLease&) = delete;
    DqStoreLease(DqStoreLease&& o) noexcept : ptr(o.ptr), leased(o.leased) {
        o.ptr = nullptr;
        o.leased = false;
    }
    DqStoreLease& operator=(DqStoreLease&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            leased = o.leased;
            o.ptr = nullptr;
            o.leased = false;
        }
        return *this;
    }
    void reset() noexcept {
        if (leased) {
            dq_store_end_lease();
            leased = false;
        }
        ptr = nullptr;
    }
    ~DqStoreLease() { reset(); }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};
/// Shared bounded scratch (<= 64 MiB) for Metal dequant / INT8 prefill paths.
/// Calls strata::poly::invalidate_dense_i8_x_cache() whenever non-null memory is returned.
/// The streamless overload conservatively pins DqStore against uncaptured release (unknown caller stream may be capturing).
void* dq_store_ensure(size_t bytes);
void* dq_store_ensure(size_t bytes, void* s);
/// Lease-protected DqStore acquisition (non-pinning on uncaptured streams, safe against concurrent release_uncaptured()).
DqStoreLease dq_store_ensure_leased(size_t bytes, void* s);
/// Returns device pointer to FP16 [nr, nc] weights (cached in layer_dq_cache when active, else dq_store),
/// passing F16 (type 1) weights through directly, or nullptr if unsupported / too large / alloc fails.
const void* dq_to_half_cached(const void* w, int type, int64_t nr, int64_t nc, void* s);
/// Same as dq_to_half_cached(), additionally populating `lease` when backed by DqStore so callers can hold
/// the RAII lease across dispatch encoding.
const void* dq_to_half_cached_leased(const void* w, int type, int64_t nr, int64_t nc, void* s, DqStoreLease& lease);
size_t dq_store_max_bytes() noexcept;
/// Read-only diagnostics for DqStore geometric power-of-2 capacity and retired-slab bytes.
size_t dq_store_cap_bytes() noexcept;
size_t dq_store_retired_bytes() noexcept;
/// Release DqStore device allocations (current + retired slabs) when not pinned by graph capture,
/// no active RAII lease is held, and the calling stream is not capturing. Synchronizes before freeing
/// and invalidates DenseI8XCache under the store lock.
void dq_store_release_uncaptured(void* s) noexcept;
/// Whether end_read() / dq_cache_free() should release uncaptured DqStore scratch
/// (STRATA_METAL_DQ_STORE_RELEASE: 0 disables, 1 enables, unset defaults ON on <= 18 GiB unified memory
/// and keeps the #955 Apple10/splitk/GR-i8 condition everywhere else).
bool dq_store_release_on_end_read_enabled() noexcept;
/// Test-only override for STRATA_METAL_DQ_STORE_RELEASE: -1 = read env, 0 = force off, 1 = force on.
void set_dq_store_release_for_test(int mode) noexcept;
/// Test-only hook to clear DqStore's sticky capture pin after isolated capture-pin unit tests.
void dq_store_reset_capture_pin_for_test() noexcept;
/// Thread-local RAII guard to keep Mmq::mul() on FP16 even when STRATA_METAL_DENSE_I8 is active
/// (e.g., STRATA_METAL_MOE_I8=gu down-projection fallback for non-by_at / cold experts).
struct ScopedSuppressDenseI8 {
    bool prev = false;
    explicit ScopedSuppressDenseI8(bool suppress = true) noexcept;
    ~ScopedSuppressDenseI8() noexcept;
    ScopedSuppressDenseI8(const ScopedSuppressDenseI8&) = delete;
    ScopedSuppressDenseI8& operator=(const ScopedSuppressDenseI8&) = delete;
};
/// Whether SameX should assign epochs for INT8 reuse on this device.
bool dense_i8_x_cache_active() noexcept;
/// Test counters for dense INT8 X_i8 cache verification.
uint64_t dense_i8_x_cache_hits() noexcept;
uint64_t dense_i8_x_cache_misses() noexcept;
/// One-shot pre-quantized row-INT8 activation slot inside DqStore (used by GR dual-output
/// poly_a10_gr_{write_}norm_half_4s_i8 to skip poly_half_to_i8_row on the immediately following Mmq::mul).
/// Holds an RAII DqStore lease while `leased == true` so concurrent release_uncaptured cannot free DqStore
/// mid-dispatch, even if an exception unwinds before commit.
struct DenseI8PrequantSlot {
    void* base = nullptr;
    void* x_i8 = nullptr;
    void* xs = nullptr;
    size_t x_part = 0;
    uint64_t prep_gen = 0;
    bool leased = false;

    DenseI8PrequantSlot() = default;
    DenseI8PrequantSlot(const DenseI8PrequantSlot&) = delete;
    DenseI8PrequantSlot& operator=(const DenseI8PrequantSlot&) = delete;
    DenseI8PrequantSlot(DenseI8PrequantSlot&& o) noexcept
        : base(o.base), x_i8(o.x_i8), xs(o.xs), x_part(o.x_part), prep_gen(o.prep_gen), leased(o.leased) {
        o.leased = false;
    }
    DenseI8PrequantSlot& operator=(DenseI8PrequantSlot&& o) noexcept {
        if (this != &o) {
            release_lease();
            base = o.base;
            x_i8 = o.x_i8;
            xs = o.xs;
            x_part = o.x_part;
            prep_gen = o.prep_gen;
            leased = o.leased;
            o.leased = false;
        }
        return *this;
    }
    void release_lease() noexcept {
        if (leased) {
            dq_store_end_lease();
            leased = false;
        }
    }
    ~DenseI8PrequantSlot() { release_lease(); }
};
bool dense_i8_prepare_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                     DenseI8PrequantSlot& out) noexcept;
void dense_i8_commit_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                    const DenseI8PrequantSlot& slot) noexcept;
void dense_i8_clear_prequant_for_x(const void* x) noexcept;
/// Diagnostics for layer-local dense FP16 / INT8 dequant cache tests.
struct DqCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    size_t arena_bytes = 0;
    size_t used_bytes = 0;
    bool active = false;
    bool i8_enabled = true;
};
DqCacheStats dq_cache_stats();
void dq_cache_reset_stats();
void prewarm_gdn_mpp();
void prewarm_qsa_mpp();
void prewarm_gr_mpp();
/// Fused residual add (optional) + RMS norm + FP16 output (for Metal prefill paths); falls back when unoptimized.
/// When y_half is non-null, requires y != nullptr and (n % 4) == 0 so fused and fallback paths share one contract.
void add_rms_norm_half(float* x, const float* add, const float* w, float* y, void* y_half,
                       int n, int rows, float eps, void* stream);
/// Direct 2-pointer fused Gate + Up + SwiGLU/GeGLU + Q8_1 for dense FFN decode (rows = 1..8; Q4_K, Q5_K, Q6_K, Q8_0).
bool dense_gu_swiglu_q8_supported(int ggml_type, int ni, int n_ff, int rows);
bool dense_gu_swiglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                        const void* x_q8_1, void* q8_out,
                        int rows, int ni, int n_ff, void* stream);
bool dense_gu_geglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                       const void* x_q8_1, void* q8_out,
                       int rows, int ni, int n_ff, void* stream);
/// Separate-pointer GeGLU directly into FP16 output (for Metal prefill without an FP32 h_ round-trip).
void geglu_half(const float* gate, const float* up, uint16_t* out_h, int64_t n, void* stream);
/// Test hooks: -1 = env/default, 0 = off, 1 = on.
void set_fused_norm_q8_for_test(int mode) noexcept;
void set_dense_gu_swiglu_for_test(int mode) noexcept;
}
