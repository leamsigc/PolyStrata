// metal/src/poly/gdn_a10.hpp - Opt-in Apple10 fused GDN decode + direct FP16 output for dense_a10 B.wo.
// Controlled by STRATA_METAL_GDN_A10 (default 1 when metal_dense_a10_enabled(); 0 = off, 1 = Option B1 P=8,
// 16 = Option B1 P=16, 2 = Option A2 2-dispatch P=16). Allocates 0 bytes and compiles 0 pipelines on
// non-Apple10 or when disabled.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

struct PolyCommitPath;
struct PolyTreeSpec;
struct PolyTreeSpec16;
struct Q4GdnRoLayer;
struct Q4GdnRoSeqs;
namespace metal_detail { struct MetalHwTopo; }

/// Effective STRATA_METAL_GDN_A10 mode: 0 = off, 1 = 1-dispatch P=8 (default), 16 = 1-dispatch P=16,
/// 2 = 2-dispatch Option A2 P=16.
int metal_gdn_a10_mode() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10 (-1 = env default, 0 = off, 1, 2, 16).
void metal_gdn_a10_set_override(int v) noexcept;

/// True iff metal_dense_a10_enabled() && metal_gdn_a10_mode() != 0 && gdn_a10 pipelines are ready.
/// On non-Apple10 or when disabled: allocates 0 bytes and compiles 0 pipelines.
bool metal_gdn_a10_enabled() noexcept;

/// Opt-in gate for 1-dispatch multi-sequence RO-GDN -> direct FP16 B.wo (STRATA_METAL_GDN_A10_SEQS, default OFF / 0).
/// Requires metal_gdn_a10_enabled() and STRATA_METAL_GDN_A10_SEQS=1.
bool metal_gdn_a10_seqs_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10_SEQS (-1 = env default, 0 = off, 1 = on).
void metal_gdn_a10_set_seqs_override(int v) noexcept;

/// Opt-in gate for vectorized P=8 float4 fast_math GDN commit v2 (STRATA_METAL_GDN_COMMIT_V2, default OFF / 0).
/// True iff metal_dense_a10_enabled() && STRATA_METAL_GDN_COMMIT_V2=1 && q4_gdn_commit_all_layers_v2_kernel
/// compiled in poly_gdn_commit_v2 with max_threads >= 128. 0 compile overhead when 0, 0 B extra VRAM.
bool metal_gdn_commit_v2_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_COMMIT_V2 (-1 = env default, 0 = off, 1 = on).
void metal_gdn_commit_v2_set_override(int v) noexcept;

/// Opt-in gate for 128B cacheline-padded per-head arrival counter head_done (STRATA_METAL_GDN_A10_PAD_HEAD_DONE,
/// default OFF / 0). Uses stride 32 uint32s (128 B) per solo head on Apple10 to eliminate false sharing across
/// head-done atomics. Allocates 0 bytes when STRATA_METAL_GDN_A10=0 or on non-Apple10.
bool metal_gdn_a10_pad_head_done_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10_PAD_HEAD_DONE (-1 = env default, 0 = off, 1 = on).
void metal_gdn_a10_set_pad_head_done_override_for_test(int v) noexcept;

/// Opt-in gate for read-only Adjoint Query Back-Propagation Tree16/linear GDN decode
/// (STRATA_METAL_GDN_A10_TREE_ADJOINT, default OFF / 0). Uses 2-dispatch stage1_tgsm +
/// poly_a10_gdn_adjoint_s2_v2_p16 (MAX_M=16, fast_math=true, zero-loop-barrier vec4 epilogue,
/// 0 B extra VRAM). 0 compile overhead & 0 extra VRAM when disabled or on non-Apple10.
bool metal_gdn_a10_tree_adjoint_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10_TREE_ADJOINT (-1 = env default, 0 = off, 1 = on).
void metal_gdn_a10_set_tree_adjoint_override(int v) noexcept;

/// Opt-in gate for BF16 Qwen4 GDN recurrent state S.s (STRATA_METAL_GDN_STATE_BF16, default OFF / 0).
/// Requires hardware BF16 (is_apple10 || gpu_gen >= 15, i.e., M3/M4/M5+) and a passing lazy MSL bfloat4 probe.
/// Compiles 0 pipelines and allocates 0 bytes when disabled.
bool metal_gdn_state_bf16_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_STATE_BF16 (-1 = env default, 0 = off, 1 = on).
void metal_gdn_state_bf16_set_override(int v) noexcept;

/// Pure hardware capability check for BF16 GDN state (M3=15, M4=16, M5/Apple10>=17; M1/M2 return false).
bool metal_gdn_state_bf16_hw_supported(const metal_detail::MetalHwTopo& topo) noexcept;

/// Opt-in gate for multi-sequence read-only Adjoint Query Back-Propagation GDN decode
/// (STRATA_METAL_GDN_A10_SEQS_ADJOINT, default OFF / 0). Supports mini-tree M<=8 and linear multi-seq
/// (d_trees == nullptr or is_linear != 0) with both FP32 and BF16 S.s. 0 compile overhead & 0 extra VRAM when off.
bool metal_gdn_a10_seqs_adjoint_enabled(bool state_bf16 = false) noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10_SEQS_ADJOINT (-1 = env default, 0 = off, 1 = on).
void metal_gdn_a10_set_seqs_adjoint_override(int v) noexcept;

/// Compile all gdn_a10 pipelines (and multi-seq / commit_v2 / adjoint_seqs pipelines when enabled) and pre-allocate
/// head_done scratch once when gdn_a10 is enabled. Zero-cost immediate return when disabled
/// or on non-Apple10. Safe before ICB capture.
void warm_gdn_a10_pipelines();

/// Lazily compile the 1-dispatch multi-sequence mini-tree GDN pipelines (and adjoint seqs pipelines when enabled)
/// and ensure head_done scratch when metal_gdn_a10_enabled(). Not called when mini-tree is unused.
void warm_gdn_a10_seqs_tree_pipelines(bool state_bf16 = false);

/// Fused RO verify GDN decode -> DenseA10Scratch::xh_main FP16 buffer for lin_half(B.wo, ...).
/// Returns device half* (xh_main) on success, or nullptr if ineligible / disabled / scratch fails.
/// Mode 1: 1-dispatch P=8; Mode 16: 1-dispatch P=16; Mode 2: 2-dispatch Option A2 P=16.
void* metal_gdn_a10_decode_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const float* past, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* state, const float* o_norm, float* gated_io,
                              int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                              bool state_bf16 = false);

/// Opt-in gate for 2-dispatch compact-TGSM Tree16 RO-GDN Stage 2 (STRATA_METAL_GDN_A10_TREE16_COMPACT, default 0).
/// Stage 1 (q4_gdn_conv_l2_gates_ro_tree16) stays unchanged; rare branch slots >= MAX_B replay exactly from a.state + ro_*.
///   0 = OFF (poly_a10_gdn_state_out_h_ro_tree16_p32, 14 KiB TGSM, 7 slots)
///   1 = p16_b2 (P=16, MAX_B=2,  8 KiB TGSM, 512 TGs @ v_heads=32, max 1024 @ kMaxVHeads=64)
///   2 = p32_b2 (P=32, MAX_B=2,  4 KiB TGSM, 1024 TGs @ v_heads=32, max 2048 @ kMaxVHeads=64)
///   3 = p16_b4 (P=16, MAX_B=4, 16 KiB TGSM, 512 TGs @ v_heads=32, max 1024 @ kMaxVHeads=64)
int metal_gdn_a10_tree16_compact_mode() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_A10_TREE16_COMPACT (-1 = env default, 0/1/2/3).
void metal_gdn_a10_set_tree16_compact_override(int v) noexcept;

/// Tree16 (B <= 16) RO verify GDN decode (P=32, 14 KiB branch checkpoints) -> DenseA10Scratch::xh_main FP16 buffer.
/// Returns device half* (xh_main) on success, or nullptr if ineligible / disabled / scratch fails.
void* metal_gdn_a10_decode_ro_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                     const float* past, float* ro_raw_qkv, float* ro_qkv,
                                     float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                     const float* state, const float* o_norm, float* gated_io,
                                     const PolyTreeSpec16* d_tree,
                                     int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                     bool state_bf16 = false);

/// 1-dispatch multi-sequence fused RO verify GDN decode -> DenseA10Scratch::xh_main FP16 buffer for lin_half(B.wo, ...).
/// Mode 1: P=8; Mode 16: P=16; Mode 2: returns nullptr (caller falls back to q4_gdn_decode_fused_ro_seqs).
void* metal_gdn_a10_decode_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                   float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                   const float* o_norm, float* gated_io,
                                   int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                   bool state_bf16 = false);

/// 2-dispatch multi-sequence read-only Adjoint Query Back-Propagation GDN decode (rows[si] <= 8, arbitrary
/// tree branching or linear when d_trees == nullptr / is_linear != 0; supports FP32 and BF16 S.s).
/// Returns device half* (xh_main) on success, or nullptr on disabled/ineligible/misaligned.
void* metal_gdn_a10_decode_ro_seqs_adjoint(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const float* o_norm, float* gated_io,
                                           const PolyTreeSpec* d_trees, const int* seq_ids,
                                           int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                           void* stream, bool state_bf16 = false);

/// 1-dispatch multi-sequence mini-tree (rows <= 8, max_branch_nodes <= 2 per sequence) fused RO verify
/// GDN decode -> DenseA10Scratch::xh_main FP16 buffer for lin_half(B.wo, ...).
/// p_tiles = 0 or 8 auto-selects tree1_ct_p8 (max_srows <= 4) or tree2_p8 (max_srows >= 5);
/// p_tiles = 16 / 32 select the explicit legacy variants. Lazily compiles tree pipelines only when called.
/// Precondition for p_tiles = 0 / 8: non-truncated canonical trees (dt_spec->n <= segs.rows[si],
/// branch_slot[u] < n_branch <= 2, as enforced by Engine::step_windows()) so max_srows <= 4 guarantees
/// branch_slot[u] <= 0 without reading dynamic d_trees during ICB capture. Direct callers passing truncated
/// 2-branch trees (segs.rows[si] < dt_spec->n with max_srows <= 4) must pass p_tiles = 16 or 32.
void* metal_gdn_a10_decode_ro_seqs_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                        const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                        float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                        const float* o_norm, float* gated_io,
                                        const PolyTreeSpec* d_trees, const int* seq_ids,
                                        int s_dim, int v_heads, int k_heads, int total_rows, float eps,
                                        void* stream, int p_tiles = 0, bool state_bf16 = false);

/// Fused mutable single-sequence GDN decode (Option A2 2-dispatch P=16, no snapshots) -> xh_main FP16 buffer.
/// Returns device half* (xh_main) on success, or nullptr if ineligible / disabled / scratch fails.
void* metal_gdn_a10_decode_mutable(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                   const float* dt, const float* a_vec, float* state, const float* o_norm,
                                   float* gated_io, int s_dim, int v_heads, int k_heads, int rows,
                                   float eps, void* stream, bool state_bf16 = false);

namespace metal_detail {

/// Embedded/read MSL source for gdn_a10.metal (for compile-checks and parity tests).
const std::string& gdn_a10_source();

/// MSL source for vectorized P=8 float4 fast_math GDN commit v2 (separate library poly_gdn_commit_v2).
const std::string& gdn_a10_commit_v2_source();

/// MSL source for Adjoint Query Back-Propagation read-only Tree16/linear GDN champion
/// (separate lazy library poly_gdn_adjoint, cached as poly_gdn_adjoint_fm with fast_math=true).
const std::string& gdn_a10_adjoint_source();

/// MSL source variants compiled lazily only when BF16 state or multi-seq adjoint is enabled.
const std::string& gdn_a10_bf16_source();
const std::string& gdn_a10_commit_v2_bf16_source();
const std::string& gdn_a10_adjoint_bf16_source();
const std::string& gdn_a10_adjoint_seqs_source();
const std::string& gdn_a10_adjoint_seqs_bf16_source();

/// Bytes currently allocated in GdnA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t gdn_a10_scratch_allocated_bytes() noexcept;

/// Pure mode string parser for unit testing (null/empty -> 1, "0" -> 0, "1" -> 1, "2" -> 2, "16" -> 16).
int parse_gdn_a10_mode_str(const char* raw) noexcept;

/// Pure mode string parser for STRATA_METAL_GDN_A10_TREE16_COMPACT (null/empty/invalid -> 0, "1".."3" -> 1..3).
int parse_gdn_a10_tree16_compact_str(const char* raw) noexcept;

/// Pure flag helper for STRATA_METAL_GDN_A10_PAD_HEAD_DONE (respects test override, independent of hw_topo).
bool gdn_a10_pad_head_done_flag_on() noexcept;

/// Stage-1 conv+SiLU+L2+gates launchers factored from qwen4.cpp (reused by Option A2 & parity tests).
void q4_gdn_conv_l2_gates_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                 const float* dt, const float* a_vec,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                 void* snap_past = nullptr, size_t stride = 0, unsigned snaps = 0,
                                 int snap_fmt = 0, uint32_t* snap_ovf = nullptr);

void q4_gdn_conv_l2_gates_ro_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                    const float* past, float* ro_raw_qkv, float* ro_qkv,
                                    float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream);

void q4_gdn_conv_l2_gates_ro_tree16_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const float* past, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const PolyTreeSpec16* d_tree,
                                           int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream);

/// Direct raw kernel launchers into caller-supplied out_xh and head_done buffers (for live parity & bench
/// on both non-Apple10 and Apple10 without touching GdnA10Scratch / DenseA10Scratch).
bool gdn_a10_fused_ro_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                          const float* past, float* ro_raw_qkv, float* ro_qkv,
                          float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                          const float* state, const float* o_norm, float* gated_io,
                          void* out_xh, uint32_t* head_done,
                          int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                          uint32_t head_done_stride = 1u, bool state_bf16 = false);

bool gdn_a10_fused_ro_seqs_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                               const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                               float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                               const float* o_norm, float* gated_io,
                               void* out_xh, uint32_t* head_done,
                               int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                               bool state_bf16 = false);

enum GdnA10TreeKernelKind : int {
    kTgsm2P16 = 0,
    kTgsm2P32 = 1,
    kTgsm1CtP8 = 2,  // Precondition: at most 1 branch node per sequence (branch_slot[u] <= 0; guaranteed for n <= 4).
    kTgsm2P8 = 3,
};

/// Precondition for p_tiles = 8: non-truncated canonical trees (dt_spec->n <= segs.rows[si],
/// branch_slot[u] < n_branch <= 2, as enforced by Engine::step_windows()) so max_srows <= 4 guarantees
/// branch_slot[u] <= 0 without reading dynamic d_trees during ICB capture. Direct callers passing truncated
/// 2-branch trees (segs.rows[si] < dt_spec->n with max_srows <= 4) must pass p_tiles = 16 or 32.
bool gdn_a10_fused_ro_seqs_tree_raw(int p_tiles, const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                    const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                    float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                    const float* o_norm, float* gated_io,
                                    void* out_xh, uint32_t* head_done,
                                    const PolyTreeSpec* d_trees, const int* seq_ids,
                                    int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                                    bool state_bf16 = false);

/// Variant launcher for multi-seq mini-tree GDN kernels (variant = GdnA10TreeKernelKind).
/// Precondition for kTgsm1CtP8: at most 1 branch node per sequence (branch_slot[u] <= 0).
bool gdn_a10_fused_ro_seqs_tree_variant_raw(int variant, const float* qkv_gate, const float* beta_alpha,
                                            const float* conv_w, const Q4GdnRoSeqs& segs,
                                            float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                            const float* dt, const float* a_vec,
                                            const float* o_norm, float* gated_io,
                                            void* out_xh, uint32_t* head_done,
                                            const PolyTreeSpec* d_trees, const int* seq_ids,
                                            int s_dim, int v_heads, int k_heads, int total_rows,
                                            float eps, void* stream, bool state_bf16 = false);

bool gdn_a10_state_out_h_raw(bool ro, const float* qkv_gate, const float* qkv,
                             const float* alpha, const float* beta, float* state,
                             const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                             int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                             uint32_t head_done_stride = 1u, bool state_bf16 = false);

bool gdn_a10_state_out_h_ro_tree16_raw(const float* qkv_gate, const float* qkv,
                                       const float* alpha, const float* beta, const float* state,
                                       const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                       const PolyTreeSpec16* d_tree,
                                       int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                       uint32_t head_done_stride = 1u, bool state_bf16 = false);

/// Direct raw launcher for 2-dispatch compact-TGSM Tree16 RO-GDN Stage 2 (for live parity on M4 & Apple10).
/// compact_mode: 1 = p16_b2 (8 KiB, 512 TGs @ vh=32), 2 = p32_b2 (4 KiB, 1024 TGs @ vh=32), 3 = p16_b4 (16 KiB, 512 TGs @ vh=32).
bool gdn_a10_state_out_h_ro_tree16_compact_raw(int compact_mode, const float* qkv_gate, const float* qkv,
                                               const float* alpha, const float* beta, const float* state,
                                               const float* o_norm, float* gated_io, void* out_xh, uint32_t* head_done,
                                               const PolyTreeSpec16* d_tree,
                                               int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                               uint32_t head_done_stride = 1u, bool state_bf16 = false);

/// Dispatch vectorized P=8 float4/bfloat4 fast_math q4_gdn_commit_all_layers_v2_kernel inside poly_gdn_commit_v2[_bf16]
/// using a caller-prepared device layer table & residency arrays (zero poly_qwen4_fm compile).
bool gdn_a10_commit_all_layers_v2_dispatch(const void* dev_layers, uint64_t path_lo, uint64_t path_hi,
                                           int n_layers, int s_dim, int v_heads, int k_heads, int n_keep,
                                           bool use_path, const void* const* refs, const uint8_t* modes,
                                           size_t n_refs, void* stream, bool state_bf16 = false);

/// Direct raw launcher for vectorized P=8 float4/bfloat4 fast_math q4_gdn_commit_all_layers_v2_kernel (for live parity & bench).
void q4_gdn_commit_all_layers_v2_raw(const Q4GdnRoLayer* d_layers, int n_layers,
                                     int s_dim, int v_heads, int k_heads, int n_keep,
                                     const PolyCommitPath* path, void* stream, bool state_bf16 = false);

/// Pure flag helper for STRATA_METAL_GDN_A10_TREE_ADJOINT (respects test override, independent of hw_topo).
bool gdn_a10_tree_adjoint_flag_on() noexcept;

/// Pure flag helper for STRATA_METAL_GDN_A10_SEQS_ADJOINT (respects test override, independent of hw_topo).
bool gdn_a10_seqs_adjoint_flag_on() noexcept;

/// Pure flag helper for STRATA_METAL_GDN_STATE_BF16 (respects test override, independent of hw_topo).
bool gdn_state_bf16_flag_on() noexcept;

/// Direct raw launcher for the winning 2-dispatch adjoint Tree16/linear GDN champion
/// (poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm + poly_a10_gdn_adjoint_s2_v2_p16[_bf16], fast_math=true).
/// d_tree may be nullptr (linear chain). Requires 16B alignment on qkv_gate, ro_qkv, o_norm, gated_io, out_xh,
/// and 16B (FP32) / 8B (BF16) on state; returns false before dispatching if any check fails.
bool gdn_a10_adjoint_tree16_raw(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                const float* past, float* ro_raw_qkv, float* ro_qkv,
                                float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                const float* state, const float* o_norm, float* gated_io,
                                void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                                int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                uint32_t head_done_stride = 1u, bool state_bf16 = false);

/// Direct raw launcher for 2-dispatch multi-sequence read-only adjoint GDN (p_tiles = 8 or 16, FP32 or BF16 S.s).
/// d_trees may be nullptr (linear multi-seq); seq_ids may be nullptr (defaults to si).
bool gdn_a10_adjoint_seqs_raw(int p_tiles, bool state_bf16,
                              const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                              float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                              const float* o_norm, float* gated_io,
                              void* out_xh, uint32_t* head_done,
                              const PolyTreeSpec* d_trees, const int* seq_ids,
                              int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream);

/// Test-only counter incremented once per validated gdn_a10_adjoint_tree16_raw launch.
uint64_t gdn_a10_adjoint_dispatch_count_for_test() noexcept;

/// Test-only counter incremented once per validated gdn_a10_adjoint_seqs_raw launch.
uint64_t gdn_a10_adjoint_seqs_dispatch_count_for_test() noexcept;

/// Lazy head_done allocator: <= 1024 uint32s (4 KiB) for <= 16 seqs, grows separate 16 KiB wide buffer only above 1024.
uint32_t* gdn_a10_ensure_head_done_for_test(size_t need_count, void* stream = nullptr);

}  // namespace metal_detail
}  // namespace strata::poly
