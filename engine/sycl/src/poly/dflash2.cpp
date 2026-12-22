// engine/sycl/src/poly/dflash2.cpp - Qwen4's DFlash2 drafter (src/poly/dflash2_poly.cu) on SYCL: the host code.
//
// dflash2_poly.cu's host code (the config and safetensors readers, the weight upload, the context and block passes,
// the graphs) as it is, over poly_compat's CUDA runtime names (strata::gpu on SYCL), as the shared host files compile
// for this port.  In place of the CUDA file's kernels stand host functions of the same names, each one launch of
// dflash2_kernels.cpp's translation with the CUDA launch's grid, so the launches (poly_launch_pdl and <<<>>> calls)
// read as in the CUDA file.  What differs from the CUDA file, each place marked STRATA_GPU_SYCL:
//   - the tensor-core kernels run on Xe's dpas where the device has it (dflash2_kernels.cpp): attn_part_tc with
//     kv_ring_bf16's bf16 ring (attn_tc, kv_bf16), gemm_tc and gemm_batch_tc on int8 dpas (xmx_i8; the CUDA build's
//     sm80); STRATA_POLY_DF2_ATTN_TC=0, STRATA_POLY_DF2_GEMM_TC=0 and (SYCL only) STRATA_POLY_DF2_BATCH_TC=0 turn
//     them off.  gemm_bf16_tc (BF16 weights, off by default on CUDA too) and the gfx11 WMMA attention stay CUDA's and
//     HIP's;
//   - the target head's interleaved product (native_mmvq_il) and the wide masked-MMA product (wide_mmvq) are CUDA's:
//     native_mmvq, as CUDA does for Q6_K by default;
//   - the opt-in Q4_0 draft head and 2-bit screen head run on draft_head_q4.cpp's and draft_head_screen.cpp's SYCL
//     translations (the screen's integer dots on dp4a, as CUDA's fallback below sm_80);
//   - the tree mode (select_tree) is off on SYCL, as dflash2_poly.hpp declares it there;
//   - programmatic dependent launch (sm_90) does not exist here: poly_launch_pdl is an ordinary launch.
// A draft only proposes tokens: the target checks each, so the drafter changes how many are accepted, never the text.
#include "dflash2_poly.hpp"
#include "dflash2_kernels.hpp"
#include "draft_head_q4.hpp"
#include "draft_head_screen.hpp"
#include "poly_pdl.hpp"
#include "wide_mmvq.hpp"

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>


#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>


namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct OnDevice {
    int prev = 0;
    bool restore = false;
    explicit OnDevice(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) restore = true;
        }
    }
    ~OnDevice() {
        if (restore) (void) cudaSetDevice(prev);
    }
};

inline void check_kernel(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2_poly kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2_poly kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// ============================================================================
// Device primitives (CUDA + HIP Wave32 dual-compatible)
// ============================================================================

constexpr int kHd = 128;
[[maybe_unused]] constexpr int kAttnChunk = 64;     // 64 keys/CTA -> 33 chunks for 2048 window; saturates 114+ SMs even at NKV=2
constexpr int kMaxAttnChunks = 33; // ceil((2047 + 8) / 64) = 33
constexpr int kTopBlocks = 64;
[[maybe_unused]] constexpr int kMaxTopBlocks = 256; // max partial top-k blocks (64 standard, up to 256 fused Q4 head top-k)
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192; // supports up to 64 * 8192 = 524,288 vocab

// ============================================================================
// The kernels: host launchers named as dflash2_poly.cu's kernels (dflash2_kernels.cpp has their translations)
// ============================================================================

// a fused product's matrices, as the CUDA file passes them (Df2Seg's d: the fp16 scales of Q8_0 and Q4_0)
struct Df2Seg {
    const void* q;
    const __half* d;
    float* y;
    int n_out;
    int row0;
};
struct Df2Segs {
    Df2Seg s[3];
    int n;
    int total_rows;
};

// every segment's rows a multiple of 16 (gemm_xmx's work-groups take 16 rows of one segment)
inline bool segs_rows16(const Df2Segs& s) {
    for (int i = 0; i < s.n; ++i)
        if (s.s[i].n_out % 16 != 0) return false;
    return true;
}
inline df2k::Segs to_k(const Df2Segs& s) {
    df2k::Segs k{};
    for (int i = 0; i < 3; ++i)
        k.s[i] = df2k::Seg{s.s[i].q, reinterpret_cast<const uint16_t*>(s.s[i].d), s.s[i].y, s.s[i].n_out, s.s[i].row0};
    k.n = s.n;
    k.total_rows = s.total_rows;
    return k;
}

inline void* sq(cudaStream_t st) { return static_cast<void*>(st); }

// poly_pdl.hpp's poly_launch_pdl without the PDL attribute (sm_90 CUDA only): `launcher(grid, block, smem, stream,
// args...)`, the arguments converted to the kernel's parameter types as a CUDA launch converts them
template <typename... KArgs, typename... Args>
inline void poly_launch_pdl(void (*launcher)(dim3, dim3, size_t, cudaStream_t, KArgs...), dim3 grid, dim3 block,
                            size_t smem, cudaStream_t stream, Args&&... args) {
    launcher(grid, block, smem, stream, static_cast<KArgs>(args)...);
}

// load-time conversion
void bf16_to_f32_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint16_t* src, float* dst, size_t n, float add) {
    df2k::bf16_to_f32(g.x, b.x, sq(st), src, dst, n, add);
}
void add_const_f32_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, float* dst, size_t n, float add) {
    df2k::add_const_f32(g.x, b.x, sq(st), dst, n, add);
}
void bf16_to_q8_tile_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint16_t* src, int8_t* qs, __half* dpl,
                            int n_in, int64_t n_blocks) {
    df2k::bf16_to_q8_tile(g.x, b.x, sq(st), src, qs, reinterpret_cast<uint16_t*>(dpl), n_in, n_blocks);
}
void bf16_to_q4_tile_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint16_t* src, uint8_t* qs, __half* dpl,
                            int n_in, int64_t n_blocks) {
    df2k::bf16_to_q4_tile(g.x, b.x, sq(st), src, qs, reinterpret_cast<uint16_t*>(dpl), n_in, n_blocks);
}
void bf16_to_q4_rows_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint16_t* src, uint8_t* dst,
                            int64_t n_blocks) {
    df2k::bf16_to_q4_rows(g.x, b.x, sq(st), src, dst, n_blocks);
}
void gather_rows_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint8_t* src, int64_t row_bytes,
                        const int32_t* idx, int64_t n_rows, uint8_t* dst) {
    df2k::gather_rows(g.x, b.x, sq(st), src, row_bytes, idx, n_rows, dst);
}

// embeddings, metadata, taps
void embed_gather_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const uint8_t* tok_embd, uint32_t tok_type,
                         int64_t n_vocab, const int32_t* tokens, int n_embd, float* out) {
    df2k::embed_gather(g.x, g.y, b.x, sq(st), tok_embd, tok_type, n_vocab, tokens, n_embd, out);
}
void host_embed_fill_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* anchor_emb, const float* mask_emb,
                            float* out, int n_embd, int rows) {
    df2k::host_embed_fill(g.x, b.x, sq(st), anchor_emb, mask_emb, out, n_embd, rows);
}
void copy_i32_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, int32_t* dst, const int32_t* src, int n) {
    df2k::copy_i32(g.x, b.x, sq(st), dst, src, n);
}
void iota_pos_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, int32_t* pos, int32_t pos0, int rows) {
    df2k::iota_pos(g.x, b.x, sq(st), pos, pos0, rows);
}
void tap_hc_mean_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* R, float* out, int64_t out_stride, int n,
                        int hc) {
    df2k::tap_hc_mean(g.x, g.y, b.x, sq(st), R, out, out_stride, n, hc);
}
void tap_copy_rows_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* src, int64_t src_stride, float* out,
                          int64_t out_stride, int n) {
    df2k::tap_copy_rows(g.x, g.y, b.x, sq(st), src, src_stride, out, out_stride, n);
}

// quantization, norms, convolutions, rotations
void quant_rows_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* x, int K, int8_t* xq, float* xd) {
    df2k::quant_rows(g.x, g.y, b.x, sq(st), x, K, xq, xd);
}
void rms_quant_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* h, const float* gamma, float* xn, int N,
                      float eps, int8_t* xq, float* xd) {
    df2k::rms_quant(g.x, b.x, sq(st), h, gamma, xn, N, eps, xq, xd);
}
void conv_quant_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* x, const float* dyn, int dyn_stride,
                       const float* base, int H, int group, float* xc, int8_t* xq, float* xd) {
    df2k::conv_quant(g.x, g.y, b.x, sq(st), x, dyn, dyn_stride, base, H, group, xc, xq, xd);
}
void conv_rms_quant_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* x, const float* dyn, int dyn_stride,
                           const float* base, float* h, const float* gamma, float* xn, int H, int group, float eps,
                           int8_t* xq, float* xd) {
    df2k::conv_rms_quant(g.x, b.x, sq(st), x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, xq, xd);
}
void swiglu_quant_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* gate, const float* up, int I, float* out,
                         int8_t* xq, float* xd) {
    df2k::swiglu_quant(g.x, g.y, b.x, sq(st), gate, up, I, out, xq, xd);
}
void rope_inv_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, double theta, double* inv) {
    df2k::rope_inv(g.x, b.x, sq(st), theta, inv);
}
void rope_table_inv_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const int32_t* pos, int rows, const double* inv_tab,
                           float* table) {
    df2k::rope_table_inv(g.x, b.x, sq(st), pos, rows, inv_tab, table);
}
void norm_rope_qk_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* q, const float* k, const float* gq,
                         const float* gk, const float* table, float* qo, float* ko, int q_heads, int k_heads,
                         float eps) {
    df2k::norm_rope_qk(g.x, g.y, b.x, sq(st), q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
}
void kv_ring_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* kin, const float* vin, const float* gk,
                    const int32_t* pos, const float* table, float* kring, float* vring, int slots, int heads,
                    float eps, int64_t* tag, const int32_t* epoch_ptr) {
    df2k::kv_ring(g.x, g.y, b.x, sq(st), kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch_ptr);
}

// attention
void attn_part_f32_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* q, const float* kring,
                          const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                          int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
                          float* part, const int64_t* tag, const int32_t* epoch_ptr) {
    df2k::attn_part_f32(g.x, g.y, b.x, sq(st), q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, n_heads,
                        n_kv, q_tiles, n_blk, is_causal, part, tag, epoch_ptr);
}
// attn_part_tc on Xe's dpas (dflash2_kernels.cpp's attn_part_xmx): the CUDA launch's grid, its own work-group size
template <bool KV_BF16>
void attn_part_tc_kernel(dim3 g, dim3, size_t, cudaStream_t st, const float* q, const void* kring, const void* vring,
                         const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots, int window,
                         int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part, const int64_t* tag,
                         const int32_t* epoch_ptr) {
    df2k::attn_part_xmx(KV_BF16, g.x, g.y, sq(st), q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, n_heads,
                        n_kv, q_tiles, n_blk, is_causal, part, tag, epoch_ptr);
}
void kv_ring_bf16_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* kin, const float* vin, const float* gk,
                         const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                         float eps, int64_t* tag, const int32_t* epoch_ptr) {
    df2k::kv_ring_bf16(g.x, g.y, b.x, sq(st), kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch_ptr);
}
void attn_merge_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* part, const int32_t* anchor_pos,
                       int window, int n_heads, int n_kv, int q_tiles, int n_blk, float* ao_out, int8_t* xq,
                       float* xd) {
    df2k::attn_merge(g.x, b.x, sq(st), part, anchor_pos, window, n_heads, n_kv, q_tiles, n_blk, ao_out, xq, xd);
}

// products: the (W, R, U) the host code launches are the ones dflash2_kernels.cpp instantiates
template <int W, int R, int U>
void gemm8_rows_kernel(dim3 g, dim3, size_t, cudaStream_t st, Df2Segs segs, const int8_t* xq, const float* xd,
                       int n_in, int ncols) {
    df2k::gemm8_rows(W, R, U, g.x, sq(st), to_k(segs), xq, xd, n_in, ncols);
}
template <int W, int R, int U>
void gemm4_rows_kernel(dim3 g, dim3, size_t, cudaStream_t st, Df2Segs segs, const int8_t* xq, const float* xd,
                       int n_in, int ncols) {
    df2k::gemm4_rows(W, R, U, g.x, sq(st), to_k(segs), xq, xd, n_in, ncols);
}
template <int W, int R>
void gemm_bf16_f32_kernel(dim3 g, dim3, size_t, cudaStream_t st, Df2Segs segs, const float* x, int n_in, int ncols) {
    df2k::gemm_bf16_f32(W, R, g.x, sq(st), to_k(segs), x, n_in, ncols);
}

// gemm_tc / gemm_batch_tc on Xe's int8 dpas (dflash2_kernels.cpp's gemm_xmx): the CUDA launches' grids
template <bool Q4>
void gemm_tc_kernel(dim3 g, dim3, size_t, cudaStream_t st, Df2Segs segs, const int8_t* xq, const float* xd, int n_in,
                    int ncols) {
    df2k::gemm_xmx(Q4, false, g.x, 1, sq(st), to_k(segs), xq, xd, n_in, ncols);
}
template <bool Q4>
void gemm_batch_tc_kernel(dim3 g, dim3, size_t, cudaStream_t st, Df2Segs segs, const int8_t* xq, const float* xd,
                          int n_in, int ncols) {
    df2k::gemm_xmx(Q4, true, g.x, g.y, sq(st), to_k(segs), xq, xd, n_in, ncols);
}

// the 16 best of each row and the selector's walk
void topk_part_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* logits, int n, float* cval, int32_t* cidx) {
    df2k::topk_part(g.x, g.y, b.x, sq(st), logits, n, cval, cidx);
}
void topk_merge_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* cval, const int32_t* cidx,
                       const int32_t* idx_map, int n_blocks, float* val, int32_t* tok) {
    df2k::topk_merge(g.x, b.x, sq(st), cval, cidx, idx_map, n_blocks, val, tok);
}
template <bool Q4>
void select_kernel(dim3 g, dim3 b, size_t, cudaStream_t st, const float* hp, const float* unary, const int32_t* tok,
                   const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size,
                   float out_mult, float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                   const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p) {
    df2k::select(Q4, g.x, b.x, sq(st), hp, unary, tok, pred_cb, succ_cb, rank, rows, vocab_size, out_mult, softcap,
                 anchor_tok, out_tok, out_prob, draw_meta, out_q_ids, out_q_p);
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    // keep ASCII range or placeholder
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        // number
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        struct Span {
            uint64_t begin, end;
            std::string name;
        };
        std::vector<Span> spans;
        spans.reserve(root.obj.size());
        const uint64_t payload_avail = file_size - data_base;
        auto dtype_elem_bytes = [](const std::string& dt) -> uint64_t {
            if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2u;
            if (dt == "F32" || dt == "I32" || dt == "U32") return 4u;
            if (dt == "F64" || dt == "I64" || dt == "U64") return 8u;
            if (dt == "I8" || dt == "U8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1u;
            return 0u;
        };
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2 || off->arr[0].type != JsonVal::kNum ||
                off->arr[1].type != JsonVal::kNum || off->arr[0].i64 < 0 || off->arr[1].i64 < 0) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            uint64_t elems = 1;
            for (const auto& d : sh->arr) {
                if (d.type != JsonVal::kNum || d.i64 < 0) {
                    err = "dflash2_poly: negative or non-numeric shape dimension for " + k;
                    return false;
                }
                const uint64_t ud = (uint64_t) d.i64;
                if (ud > 0 && elems > (UINT64_MAX / ud)) {
                    err = "dflash2_poly: shape overflow for tensor " + k;
                    return false;
                }
                elems *= ud;
                e.shape.push_back(d.i64);
            }
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || e.end > payload_avail) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            const uint64_t eb = dtype_elem_bytes(e.dtype);
            if (eb > 0) {
                if (elems > (UINT64_MAX / eb) || elems * eb != (e.end - e.begin)) {
                    err = "dflash2_poly: byte length mismatch for tensor " + k;
                    return false;
                }
            }
            spans.push_back(Span{e.begin, e.end, k});
            tensors.emplace(k, std::move(e));
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
        });
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].begin < spans[i - 1].end) {
                err = "dflash2_poly: overlapping tensor byte ranges ('" + spans[i - 1].name + "' and '" +
                      spans[i].name + "') in " + p;
                return false;
            }
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

// Runtime hardware capability checks (cached per process)
bool cuda_sm80_or_newer(int dev) {
#if defined(__HIPCC__) || defined(STRATA_GPU_SYCL)   // SYCL: no tensor-core kernels
    (void) dev;
    return false;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
bool hip_is_gfx11_wmma(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
}
bool hip_is_rdna34(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
            strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
}
#endif

struct Df2PdlScope {
    bool prev_poly = false;
#if !defined(__HIPCC__)
    bool prev_kern = false;
#endif
    explicit Df2PdlScope(bool on) {
        prev_poly = poly_pdl_scope();
        poly_pdl_scope() = on;
#if !defined(__HIPCC__)
        prev_kern = strata::kernels::pdl_scope();
        if (on) strata::kernels::pdl_scope() = true;
#endif
    }
    ~Df2PdlScope() {
        poly_pdl_scope() = prev_poly;
#if !defined(__HIPCC__)
        strata::kernels::pdl_scope() = prev_kern;
#endif
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ4_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;   // [2][2][N]
        const float* mlp_conv_base = nullptr;    // [2][2][N]
    };

    struct CtxBatch {
        static constexpr int kB = 64;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
    };

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ4_0;
    bool cb_q4 = false;
    bool head_q4 = false;
    bool head_screen = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    int sm_count = 0;
    uint64_t vram = 0;
    int ndraft = 7;

    // Weight arena
    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;   // BF16 or Q4_0 raw bytes
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    // Target bindings
    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;   // mapped host
    float* m_anchor_emb = nullptr;   // device alias

    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    int32_t* dvocab = nullptr;       // owned if draft_vocab provided
    uint8_t* dhead = nullptr;        // owned if draft_vocab provided (non-Q4 path)
    void* q4_head = nullptr;         // owned if head_q4 enabled (planar Q4_0 draft LM head)
    void* q4_act = nullptr;          // owned if head_q4 enabled (planar Q8_0 activation scratch)
    void* screen_table = nullptr;    // owned or borrowed if head_screen enabled (2-bit bit-plane shortlist table)
    bool screen_table_owned = false;
    const void* ext_screen_table = nullptr;   // optional externally owned table set via set_shared_screen_table()
    void* screen_scratch = nullptr;  // owned if head_screen enabled (per-tile top candidates scratch)
    uint64_t head_vram = 0;          // bytes owned by current bind_head() (subtracted on rebind)

    // Streams, events, graphs
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;
    cudaStream_t early = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_hs[2] = {};
    cudaEvent_t ev_ctx[8] = {};
    cudaEvent_t early_done = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    cudaEvent_t ev_head_a = nullptr;
    cudaEvent_t ev_head_b = nullptr;
    bool fork_active = false;
    bool timing = false;
    bool head_timing = false;
    bool ctx_pending = false;
    bool early_inflight = false;
    bool draft_waited_early = false;
    bool launched = false;
    bool last_draw_active = false;
    int64_t last_draw_pos = -1;
    int32_t last_draw_anchor = -1;
    Clock::time_point launch_t0{};

    // Graphs: exec[0] = n_new==0 (block only), exec[1..kMaxRows] = context(n_new) + block
    // exec_ctx[1..kMaxRows] = early context commit only (on `early` stream for `landing`)
    // exec_mega = n_new==0 mega-graph variant (device d_meta already populated by verify-tail kernel)
    cudaGraphExec_t exec[kMaxRows + 1] = {};
    cudaGraphExec_t exec_ctx[kMaxRows + 1] = {};
    cudaGraphExec_t exec_mega = nullptr;
    const float* graph_taps = nullptr;

    // Device scratch & ring buffers
    // d_meta layout (32 ints):
    //   [0..7]   context positions (up to 8)
    //   [8..15]  block positions (up to 8)
    //   [16]     anchor token id
    //   [17]     anchor position `s`
    //   [18]     ring epoch
    //   [19]     Leviathan draw_temp bits (0 = greedy argmax; > 0 = stochastic top-16 draw)
    //   [20..21] Leviathan Philox seed (lo, hi)
    //   [22..23] Leviathan Philox counter (lo, hi)
    //   [24..31] block token ids (anchor, mask, ..., mask)
    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;   // mapped host
    int32_t* m_meta = nullptr;   // device alias
    int32_t* d_meta_early = nullptr;
    int32_t* h_meta_early = nullptr;
    int32_t* m_meta_early = nullptr;
    int32_t* h_out = nullptr;    // mapped host: [0..15] tokens, [16..31] probs, [32..143] q_ids, [144..255] q_p
    int32_t* out_tok = nullptr;  // device alias
    float* out_prob = nullptr;   // device alias
    int32_t* out_q_ids = nullptr;  // device alias [kMaxDrafts * kTopK]
    float* out_q_p = nullptr;      // device alias [kMaxDrafts * kTopK]
    PolyTreeSpec* h_tree = nullptr; // mapped pinned PolyTreeSpec (160 B)
    PolyTreeSpec* d_tree = nullptr; // device alias
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_width = 4;

    float* landing = nullptr;    // [kMaxRows][n_taps * N]
    float* kring[8] = {};
    float* vring[8] = {};
    uint16_t* kring_b[8] = {};
    uint16_t* vring_b[8] = {};
    bool kv_bf16 = false;
    int64_t* tag = nullptr;      // [kRing]
    int32_t epoch = 0;

    double* rope_inv = nullptr;  // [64]
    float* rt_ctx = nullptr;     // [kMaxRows * 128]
    float* rt_blk = nullptr;     // rt_ctx + kMaxRows * 128

    // Planar Q8 activations for drafter GEMMs + Q8_1 for target LM head
    uint8_t* xq_head = nullptr;
    uint8_t* xil_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;

    // Intermediate float buffers
    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;

    // Hardware & opt-in optimization flags
    bool sm80 = false;
    bool attn_tc = false;
    bool gemm_tc = false;
    bool xmx_i8 = false;     // SYCL: int8 dpas for gemm_tc / gemm_batch_tc (the CUDA build: sm80)
    bool batch_tc = true;    // SYCL: STRATA_POLY_DF2_BATCH_TC=0 keeps gemm_batch_tc off
    bool bf16_f32 = false;
    bool fork_default = true;
    bool pdl_on = false;       ///< opt-in STRATA_POLY_DF2_PDL=1: programmatic dependent launch inside DF2 graphs (sm_90+)
    bool fused_topk = false;   ///< opt-in STRATA_POLY_DF2_FUSED_TOPK=1: fused Q4_0 draft head GEMV + per-CTA top-16
    int q4_variant = 17;
    int q8_tune = 1;
#if defined(__HIP_PLATFORM_AMD__)
    bool hip_wmma = false;
    bool hip_rdna34 = false;
#endif

    void drop_graphs(bool drop_early = false) {
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        if (exec_mega) {
            cudaGraphExecDestroy(exec_mega);
            exec_mega = nullptr;
        }
        if (drop_early) {
            if (early) cudaStreamSynchronize(early);
            early_inflight = false;
            draft_waited_early = false;
            for (auto& e : exec_ctx) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
        }
        graph_taps = nullptr;
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        delete cb;
    }

    void release_all() {
        if (device < 0) return;
        const OnDevice on_dev(device);
        if (early) cudaStreamSynchronize(early);
        if (cs) cudaStreamSynchronize(cs);
        if (cs2) cudaStreamSynchronize(cs2);
        early_inflight = false;
        draft_waited_early = false;
        drop_graphs(true);
        free_ctx_batch();
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(blob);
        blob = nullptr;
        fr(mask_emb_dev);
        mask_emb_dev = nullptr;
        if (h_anchor_emb) {
            cudaFreeHost(h_anchor_emb);
            h_anchor_emb = nullptr;
            m_anchor_emb = nullptr;
        }
        fr(dvocab);
        dvocab = nullptr;
        fr(dhead);
        dhead = nullptr;
        fr(q4_head);
        q4_head = nullptr;
        fr(q4_act);
        q4_act = nullptr;
        if (screen_table_owned) fr(screen_table);
        screen_table = nullptr;
        screen_table_owned = false;
        ext_screen_table = nullptr;
        fr(screen_scratch);
        screen_scratch = nullptr;
        head_vram = 0;
        fr(d_meta);
        d_meta = nullptr;
        if (h_meta) {
            cudaFreeHost(h_meta);
            h_meta = nullptr;
            m_meta = nullptr;
        }
        fr(d_meta_early);
        d_meta_early = nullptr;
        if (h_meta_early) {
            cudaFreeHost(h_meta_early);
            h_meta_early = nullptr;
            m_meta_early = nullptr;
        }
        if (h_out) {
            cudaFreeHost(h_out);
            h_out = nullptr;
            out_tok = nullptr;
            out_prob = nullptr;
            out_q_ids = nullptr;
            out_q_p = nullptr;
        }
        if (h_tree) {
            cudaFreeHost(h_tree);
            h_tree = nullptr;
            d_tree = nullptr;
        }
        fr(landing);
        landing = nullptr;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]);
            fr(vring[l]);
            fr(kring_b[l]);
            fr(vring_b[l]);
            kring[l] = nullptr;
            vring[l] = nullptr;
            kring_b[l] = nullptr;
            vring_b[l] = nullptr;
        }
        fr(tag);
        tag = nullptr;
        fr(rope_inv);
        rope_inv = nullptr;
        fr(rt_ctx);
        rt_ctx = nullptr;
        rt_blk = nullptr;
        fr(xq_head);
        xq_head = nullptr;
        fr(xil_head);
        xil_head = nullptr;
        fr(xqp);
        xqp = nullptr;
        fr(xdp);
        xdp = nullptr;
        fr(xqc);
        xqc = nullptr;
        fr(xdc);
        xdc = nullptr;
        fr(fcy);
        fr(hctx);
        fr(kc);
        fr(vc);
        fr(h);
        fr(xn);
        fr(xc);
        fr(dyn);
        fr(q);
        fr(qn);
        fr(k);
        fr(v);
        fr(kblk);
        fr(ao);
        fr(o);
        fr(gate);
        fr(up);
        fr(swi);
        fr(mlp);
        fr(part);
        fr(fn);
        fr(logits);
        fr(topval);
        fr(hsel);
        fr(toptok);
        fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        if (cs) {
            cudaStreamDestroy(cs);
            cs = nullptr;
        }
        if (cs2) {
            cudaStreamDestroy(cs2);
            cs2 = nullptr;
        }
        if (early) {
            cudaStreamDestroy(early);
            early = nullptr;
        }
        if (ev_fork) {
            cudaEventDestroy(ev_fork);
            ev_fork = nullptr;
        }
        if (ev_join) {
            cudaEventDestroy(ev_join);
            ev_join = nullptr;
        }
        if (early_done) {
            cudaEventDestroy(early_done);
            early_done = nullptr;
        }
        for (auto& e : ev_hs) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        for (auto& e : ev_ctx) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        if (ev_a) {
            cudaEventDestroy(ev_a);
            ev_a = nullptr;
        }
        if (ev_b) {
            cudaEventDestroy(ev_b);
            ev_b = nullptr;
        }
        if (ev_head_a) {
            cudaEventDestroy(ev_head_a);
            ev_head_a = nullptr;
        }
        if (ev_head_b) {
            cudaEventDestroy(ev_head_b);
            ev_head_b = nullptr;
        }
        timing = false;
        head_timing = false;
        last_draw_active = false;
        loaded = false;
        bound_embed = false;
        bound_head = false;
        device = -1;
        vram = 0;
    }

    ~Impl() { release_all(); }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        Df2Segs segs{};
        int total_rows = 0;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const __half* dptr = nullptr;
            if (fmt == WeightQuant::kQ8_0) dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * n_in);
            else if (fmt == WeightQuant::kQ4_0)
                dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * (n_in / 2));
            segs.s[i] = Df2Seg{base, dptr, outs[i], m.n_out, total_rows};
            total_rows += m.n_out;
        }
        segs.n = n_mats;
        segs.total_rows = total_rows;

        if (fmt == WeightQuant::kBF16) {
            if (ncols > 8) {
                for (int c0 = 0; c0 < ncols; c0 += 8) {
                    const int nc = std::min(8, ncols - c0);
                    float* sub_outs[3];
                    for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                    launch_gemm(mats, sub_outs, n_mats, f32_in + (size_t) c0 * (size_t) n_in, nullptr, nullptr, nc, st);
                }
                return;
            }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_SYCL)
            if (sm80 && !bf16_f32 && (n_in % 64 == 0) && (total_rows % 16 == 0)) {
                poly_launch_pdl(gemm_bf16_tc_kernel, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs, f32_in,
                                n_in, ncols);
                check_kernel("gemm_bf16_tc");
                return;
            }
#endif
            if (total_rows <= 1024) {
                constexpr int W = 4, R = 1;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            } else {
                constexpr int W = 4, R = 2;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            }
            check_kernel("gemm_bf16_f32");
            return;
        }

        const bool is_q4 = (fmt == WeightQuant::kQ4_0);
        const int8_t* xqp_ptr = reinterpret_cast<const int8_t*>(xq_in);
        if (ncols > 8) {
#if !defined(__HIPCC__)
            if ((sm80 || (xmx_i8 && batch_tc && segs_rows16(segs))) && (total_rows & 15) == 0) {
                const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 63) / 64));
                if (is_q4) poly_launch_pdl(gemm_batch_tc_kernel<true>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                else poly_launch_pdl(gemm_batch_tc_kernel<false>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                check_kernel(is_q4 ? "gemm4_batch_tc" : "gemm8_batch_tc");
                return;
            }
#endif
            const int nb = n_in / 32;
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                launch_gemm(mats, sub_outs, n_mats, nullptr, xq_in + (size_t) c0 * (size_t) n_in,
                            xd_in + (size_t) c0 * (size_t) nb, nc, st);
            }
            return;
        }

#if !defined(__HIPCC__)
        if (gemm_tc && (sm80 || (xmx_i8 && segs_rows16(segs))) && ncols >= 2 && total_rows >= 1024 && (total_rows & 15) == 0) {
            if (is_q4)
                poly_launch_pdl(gemm_tc_kernel<true>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            else
                poly_launch_pdl(gemm_tc_kernel<false>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            check_kernel(is_q4 ? "gemm4_tc" : "gemm8_tc");
            return;
        }
#endif

        if (is_q4) {
            int v4 = q4_variant;
#if defined(__HIP_PLATFORM_AMD__)
            if (v4 == 0 && hip_rdna34) v4 = total_rows <= 640 ? 31 : 26;
#endif
            if (v4 == 0) v4 = 20;   // measured fastest on RTX 4090 D for N=2048 (4 warps/block, 1 row/warp, unroll 8; STRATA_DF2_GEMM=17 selects 2x2)
            auto run_q4 = [&](auto W_tag, auto R_tag, auto U_tag) {
                constexpr int W = decltype(W_tag)::value;
                constexpr int R = decltype(R_tag)::value;
                constexpr int U = decltype(U_tag)::value;
                const int warps = ((total_rows + 7) / 8) * (8 / R);
                const int grid = (warps + W - 1) / W;
                poly_launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                                xd_in, n_in, ncols);
            };
            using std::integral_constant;
            switch (v4) {
            case 26: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 1>{}); break;
            case 31: run_q4(integral_constant<int, 1>{}, integral_constant<int, 1>{}, integral_constant<int, 1>{}); break;
            case 20: run_q4(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{}); break;
            case 13: run_q4(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            case 10: run_q4(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{}); break;
            case 17:
            default: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            }
            check_kernel("gemm4_rows");
            return;
        }

        // Q8_0 tuned rows-per-warp table (matches strata dflash2.cu: 20 <=1024, 13 <=3072, 10 >=12000, else 4x8)
        auto run_q8 = [&](auto W_tag, auto R_tag, auto U_tag) {
            constexpr int W = decltype(W_tag)::value;
            constexpr int R = decltype(R_tag)::value;
            constexpr int U = decltype(U_tag)::value;
            const int warps = ((total_rows + 7) / 8) * (8 / R);
            const int grid = (warps + W - 1) / W;
            poly_launch_pdl(gemm8_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                            xd_in, n_in, ncols);
        };
        using std::integral_constant;
        if (q8_tune == 17) {
            run_q8(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else if (total_rows <= 1024) {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{});
        } else if (total_rows <= 3072) {
            run_q8(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{});
        }
        check_kernel("gemm8_rows");
    }

    void launch_attention(int layer_idx, cudaStream_t st) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = (gqa + 3) / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;

#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma) {
            attn_part_wmma_gfx11_kernel(dim3(n_tiles, kMaxAttnChunks), 128, 0, st,
                qn, kring[layer_idx], vring[layer_idx], kblk, v, d_meta + 17, kRing, win, cfg.num_heads,
                cfg.num_kv_heads, q_tiles, B, causal, part, tag, d_meta + 18);
            check_kernel("attn_part_wmma_gfx11");
        } else
#elif !defined(__HIPCC__)
        if (attn_tc) {
            if (kv_bf16) {
                poly_launch_pdl(attn_part_tc_kernel<true>, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks), dim3(128), 0, st,
                                qn, (const void*) kring_b[layer_idx], (const void*) vring_b[layer_idx], kblk, v, d_meta + 17, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part, tag, d_meta + 18);
            } else {
                poly_launch_pdl(attn_part_tc_kernel<false>, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks), dim3(128), 0, st,
                                qn, (const void*) kring[layer_idx], (const void*) vring[layer_idx], kblk, v, d_meta + 17, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part, tag, d_meta + 18);
            }
            check_kernel("attn_part_tc");
        } else
#endif
        {
            poly_launch_pdl(attn_part_f32_kernel, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks), dim3(128), 0, st,
                            qn, kring[layer_idx], vring[layer_idx], kblk, v, d_meta + 17, kRing, win, cfg.num_heads,
                            cfg.num_kv_heads, q_tiles, B, causal, part, tag, d_meta + 18);
            check_kernel("attn_part_f32");
        }

        const bool bf16 = (wquant == WeightQuant::kBF16);
        poly_launch_pdl(attn_merge_kernel, dim3((unsigned) (n_tiles * 32)), dim3(kHd), 0, st, part, d_meta + 17, win,
                        cfg.num_heads, cfg.num_kv_heads, q_tiles, B, bf16 ? ao : (float*) nullptr,
                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp), bf16 ? (float*) nullptr : xdp);
        check_kernel("attn_merge");
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err,
                           const int32_t* epoch_ptr = nullptr, bool allow_fork_ev = true) {
        try {
            const int32_t* ep = epoch_ptr ? epoch_ptr : (d_meta + 18);
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {kc_buf, vc_buf};
                launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st);
                if (kv_bf16) {
                    poly_launch_pdl(kv_ring_bf16_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0, st,
                                    kc_buf, vc_buf, L.k_norm, pos, rt, kring_b[l], vring_b[l], kRing, cfg.num_kv_heads,
                                    cfg.rms_norm_eps, l == 0 ? tag : (int64_t*) nullptr, ep);
                } else {
                    poly_launch_pdl(kv_ring_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0, st,
                                    kc_buf, vc_buf, L.k_norm, pos, rt, kring[l], vring[l], kRing, cfg.num_kv_heads,
                                    cfg.rms_norm_eps, l == 0 ? tag : (int64_t*) nullptr, ep);
                }
                check_kernel("kv_ring");
                if (allow_fork_ev && fork_active) cudaEventRecord(ev_ctx[l], st);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope,
                        const int32_t* meta_dev = nullptr, bool allow_fork_ev = true) {
        try {
            const int32_t* md = meta_dev ? meta_dev : d_meta;
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) n), dim3(64), 0, st, md + 0, n, rope_inv,
                                rt_ctx);
                check_kernel("rope_table_ctx");
            }
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((tap_n / 32 + 7) / 8), (unsigned) n), dim3(256), 0,
                                st, taps, tap_n, reinterpret_cast<int8_t*>(xqc), xdc);
                check_kernel("quant_rows_ctx");
            }
            const MatSlot* fcm[1] = {&fc_w};
            float* fco[1] = {fcy};
            launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st);
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) n), dim3(256), 0, st, fcy, hidden_norm,
                            bf16 ? hctx : (float*) nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqc),
                            bf16 ? (float*) nullptr : xdc);
            check_kernel("rms_quant_ctx");
            return record_context_kv(n, hctx, xqc, xdc, md + 0, rt_ctx, kc, vc, st, err, md + 18, allow_fork_ev);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_context_early(const float* taps, int n, cudaStream_t st, std::string& err) {
        copy_i32_kernel(1, 32, 0, st, d_meta_early, m_meta_early, 32);
        check_kernel("copy_meta_early");
        return record_context(taps, n, st, err, true, d_meta_early, false);
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope, bool wait_ctx) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);

            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) B), dim3(64), 0, st, d_meta + 8, B, rope_inv,
                                rt_blk);
                check_kernel("rope_table_blk");
            }

            // Fill block input embeddings h[0..B-1]
            if (embed_kind == EmbedKind::kDeviceBuf) {
                poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B), dim3(256), 0, st,
                                static_cast<const uint8_t*>(tok_embd_dev), tok_embd_type, tok_embd_vocab, d_meta + 24,
                                N, h);
                check_kernel("embed_gather");
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + 24, B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                poly_launch_pdl(host_embed_fill_kernel, dim3((unsigned) ((N + 255) / 256)), dim3(256), 0, st,
                                m_anchor_emb, mask_emb_dev, h, N, B);
                check_kernel("host_embed_fill");
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            // Layer 0 input RMSNorm
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) B), dim3(256), 0, st, h, layers[0].input_norm, xn, N,
                            cfg.rms_norm_eps, bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                            bf16 ? (float*) nullptr : xdp);
            check_kernel("rms_quant_l0");

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                // 1. Attention dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.attn_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp);
                check_kernel("conv_quant_attn");

                // 2. Q, K, V fused projection
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st);
                }

                // 3. Q/K norm + RoPE
                poly_launch_pdl(norm_rope_qk_kernel, dim3((unsigned) B, (unsigned) (cfg.num_heads + cfg.num_kv_heads)),
                                dim3(kHd), 0, st, q, k, L.q_norm, L.k_norm, rt_blk, qn, kblk, cfg.num_heads,
                                cfg.num_kv_heads, cfg.rms_norm_eps);
                check_kernel("norm_rope_qk");

                // 4. Synchronize with forked context update for this layer, then GQA attention
                if (wait_ctx && fork_active) cudaStreamWaitEvent(st, ev_ctx[l], 0);
                launch_attention(l, st);

                // 5. O projection
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st);
                }

                // 6. Attention conv finish + residual + post_attention_layernorm
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(1024), 0, st, o, dyn + dyn_half,
                                dyn_stride, L.attn_conv_base + 2 * N, h, L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp);
                check_kernel("conv_rms_quant_attn");

                // 7. MLP dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.mlp_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp);
                check_kernel("conv_quant_mlp");

                // 8. Gate + Up fused projection
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {gate, up};
                    launch_gemm(m, y, 2, xc, xqp, xdp, B, st);
                }

                // 9. SwiGLU
                poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B), dim3(256), 0,
                                st, gate, up, I, bf16 ? swi : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp);
                check_kernel("swiglu_quant");

                // 10. Down projection
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {mlp};
                    launch_gemm(m, y, 1, swi, xqp, xdp, B, st);
                }

                // 11. MLP conv finish + residual + next layer input_norm (or final norm -> fn)
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool quant_next = (!bf16) && (l + 1 < cfg.num_layers);
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(1024), 0, st, mlp, dyn + dyn_half,
                                dyn_stride, L.mlp_conv_base + 2 * N, h, next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                quant_next ? reinterpret_cast<int8_t*>(xqp) : (int8_t*) nullptr,
                                quant_next ? xdp : (float*) nullptr);
                check_kernel("conv_rms_quant_mlp");
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) ndraft), dim3(256), 0,
                                st, mask_rows, N, reinterpret_cast<int8_t*>(xqp), xdp);
                check_kernel("quant_rows_sel");
            }

            // Overlap selector hidden_projection on cs2 beside the heavy LM head + topk on cs
            const bool hs_fork = fork_active && cs2 != nullptr && ev_hs[0] != nullptr;
            if (hs_fork) {
                cudaEventRecord(ev_hs[0], st);
                cudaStreamWaitEvent(cs2, ev_hs[0], 0);
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, cs2);
                cudaEventRecord(ev_hs[1], cs2);
            }

            // Target LM head (opt-in universal 2-bit shortlist + exact rescoring, planar Q4_0 draft head, or native)
            if (head_timing && ev_head_a) cudaEventRecord(ev_head_a, st);
            if (screen_table != nullptr) {
                kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                draft_head_screen_topk(screen_table, head_w, head_type, xq_head, mask_rows, N, n_dvocab, ndraft, kTopK,
                                       head_scale, dvocab, screen_scratch, topval, toptok, st);
            } else if (q4_head != nullptr && fused_topk && N <= 2048 && ndraft <= 8) {
                const int max_b = std::min<int>(kMaxTopBlocks, std::max<int>(1, (int) ((n_dvocab + 255) / 256)));
                int n_blocks = max_b;
                if (sm_count > 0 && sm_count <= max_b) {
                    n_blocks = (max_b / sm_count) * sm_count;
                }
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * (size_t) n_blocks * kTopK);
                q4_draft_head_gemv_topk(q4_head, mask_rows, q4_act, cval, cidx, N, n_dvocab, ndraft, n_blocks,
                                        head_scale, st);
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                n_blocks, topval, toptok);
                check_kernel("topk_merge");
            } else {
                if (q4_head != nullptr) {
                    q4_draft_head_gemv(q4_head, mask_rows, q4_act, logits, N, n_dvocab, ndraft, head_scale, st);
                } else {
                    if (head_type == 0u) {
                        gemv_f32(static_cast<const float*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                                 ndraft, st);
                    } else if (head_type == 30u) {
                        gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows, logits, N, (int) n_dvocab,
                                  (int) n_dvocab, ndraft, st);
                    } else {
                        kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                        static const int il_env = [] {
                            const char* e = std::getenv("STRATA_POLY_DF2_HEAD_IL");
                            if (!e || !*e) return -1;
                            return e[0] == '0' ? 0 : 1;
                        }();
                        // Measured on RTX 4090 D: direct native_mmvq is ~30-34 us faster than native_mmvq_il on Q6_K (type 14).
                        const bool il_on = (il_env >= 0) ? (il_env != 0) : (head_type != 14u);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                        static const bool head_mma_on = [] {
                            const char* e = std::getenv("STRATA_POLY_DF2_HEAD_MMA");
                            return !(e && e[0] == '0');
                        }();
                        if (head_mma_on && wide_mmvq::enabled() &&
                            wide_mmvq::run((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st)) {
                            // Fast INT8 TC MMA Q6_K/Q5_K/Q4_K/Q8_0 draft head (~2.1x faster than native_mmvq at ndraft=7)
                        } else
#endif
#if !defined(STRATA_GPU_SYCL)
                        if (il_on && kernels::native_mmvq_il_supported((int) head_type, ndraft, (int) n_dvocab)) {
                            kernels::native_q8_1_interleave(xq_head, xil_head, N, ndraft, st);
                            kernels::native_mmvq_il((int) head_type, head_w, xq_head, xil_head, logits, N, (int) n_dvocab,
                                                    ndraft, st);
                        } else
#endif
                        {
                            (void) il_on;
                            kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st);
                        }
                    }
                    if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (ndraft * n_dvocab), false, st);
                }

                // Top-16 per draft row
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
                poly_launch_pdl(topk_part_kernel, dim3((unsigned) ndraft, (unsigned) kTopBlocks), dim3(256), 0, st,
                                logits, (int) n_dvocab, cval, cidx);
                check_kernel("topk_part");
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                kTopBlocks, topval, toptok);
                check_kernel("topk_merge");
            }
            if (head_timing && ev_head_b) cudaEventRecord(ev_head_b, st);

            if (hs_fork) {
                cudaStreamWaitEvent(st, ev_hs[1], 0);
            } else {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st);
            }

#if !defined(STRATA_GPU_SYCL)
            if (tree_on && d_tree != nullptr) {
                if (cb_q4) {
                    poly_launch_pdl(select_tree_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p,
                                    d_tree, tree_temp, tree_decay, tree_width);
                } else {
                    poly_launch_pdl(select_tree_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p,
                                    d_tree, tree_temp, tree_decay, tree_width);
                }
            } else
#endif
            if (cb_q4) {
                poly_launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p);
            } else {
                poly_launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p);
            }
            check_kernel("select");
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err) {
        copy_i32_kernel(1, 32, 0, st, d_meta, m_meta, 32);
        check_kernel("copy_meta");
        if (n_new > 0) {
            // Compute both context [0..7] and block [8..15] RoPE tables in one launch before forking
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) (2 * kMaxRows)), dim3(64), 0, st, d_meta,
                            2 * kMaxRows, rope_inv, rt_ctx);
            check_kernel("rope_table_both");
            fork_active = fork_default && cs2 != nullptr;
            if (fork_active) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(cs2, ev_fork, 0);
            }
            bool ok = record_context(taps, n_new, fork_active ? cs2 : st, err, false);
            if (fork_active) cudaEventRecord(ev_join, cs2);
            if (ok) ok = record_block(st, err, false, true);
            if (fork_active) cudaStreamWaitEvent(st, ev_join, 0);
            fork_active = false;
            return ok;
        } else {
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st, d_meta + 8,
                            cfg.block_size, rope_inv, rt_blk);
            check_kernel("rope_table_blk");
            fork_active = fork_default && cs2 != nullptr;
            bool ok = record_block(st, err, false, false);
            fork_active = false;
            return ok;
        }
    }

    bool record_round_mega(cudaStream_t st, std::string& err) {
        poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st, d_meta + 8,
                        cfg.block_size, rope_inv, rt_blk);
        check_kernel("rope_table_blk");
        fork_active = fork_default && cs2 != nullptr;
        bool ok = record_block(st, err, false, false);
        fork_active = false;
        return ok;
    }

    bool capture_mega_graph(std::string& err) {
        if (exec_mega) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(mega) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round_mega(cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_mega, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: mega graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_mega, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round(taps, n_new, cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_early_graph(int n, const float* taps, std::string& err) {
        if (n < 1 || n > kMaxRows) return false;
        if (exec_ctx[n]) return true;
        if (cudaStreamBeginCapture(early, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(early) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_context_early(taps, n, early, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(early, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_ctx[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: early commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        const cudaError_t ue = cudaGraphUpload(exec_ctx[n], early);
        const cudaError_t se = cudaStreamSynchronize(early);
        if (ue != cudaSuccess || se != cudaSuccess) {
            cudaGraphExecDestroy(exec_ctx[n]);
            exec_ctx[n] = nullptr;
            err = std::string("dflash2_poly: early commit graph upload failed: ") +
                  cudaGetErrorString(ue != cudaSuccess ? ue : se);
            return false;
        }
        return true;
    }

    bool ensure_ctx_batch() {
        if (ctx_batch) return true;
        auto* cb = new CtxBatch();
        constexpr int B = CtxBatch::kB;
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                        dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                        dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                        dev(&cb->kc, (size_t) B * cfg.num_kv_heads * kHd) &&
                        dev(&cb->vc, (size_t) B * cfg.num_kv_heads * kHd);
        if (!ok) {
            (void) cudaGetLastError();
            ctx_batch = cb;
            free_ctx_batch();
            return false;
        }
        ctx_batch = cb;
        return true;
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() {
    if (impl_ && (impl_->timing || impl_->head_timing) && rounds > 0) {
        std::fprintf(stderr,
                     "dflash2_poly: timing (%lld rounds): avg draft=%.3f ms, gpu=%.3f ms, head=%.3f ms "
                     "(screen=%d, q4=%d, graphs=%d, n_dvocab=%lld)\n",
                     (long long) rounds, ms_draft / (double) rounds, ms_gpu / (double) rounds,
                     ms_head / (double) rounds, impl_->screen_table ? 1 : 0, impl_->q4_head ? 1 : 0,
                     impl_->graphs_on ? 1 : 0, (long long) impl_->n_dvocab);
    }
    delete impl_;
}

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    // 1. Parse config.json
    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_d = [&](const JsonVal& obj, const char* k, double def) -> double {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    C.is_causal = get_b(jcfg, "is_causal", false);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    double rope_theta_d = get_d(jcfg, "rope_theta", 10000.0);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) rope_theta_d = get_d(*rs, "rope_theta", rope_theta_d);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) rope_theta_d = get_d(*rp, "rope_theta", rope_theta_d);
    C.rope_theta = (float) rope_theta_d;

    if (opts.ring_window_fallback && !C.use_sliding_window) {
        C.use_sliding_window = true;
        C.sliding_window = kRing - 16;
        std::fprintf(stderr,
                     "strata-poly: dflash2_poly: config has use_sliding_window=false; enabling bounded %d-token "
                     "drafter ring fallback (target remains full-context lossless)\n",
                     C.sliding_window);
    }

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    // Strict config & tap bounds validation
    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 3072 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || (C.num_heads % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    // 2. Determine weight quantization mode
    WeightQuant wq = opts.quant;
    if (wq == WeightQuant::kAuto) {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // Q4_0 saves ~302 MiB VRAM vs Q8_0 (fitting +320 more GPU experts on 8 GB cards) and runs faster on CUDA;
        // target verification stays 100% lossless. Override with STRATA_POLY_DF2_QUANT=q8_0|bf16.
        wq = WeightQuant::kQ4_0;
#else
        wq = WeightQuant::kQ8_0;
#endif
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(e, "q8_0") == 0 || std::strcmp(e, "Q8_0") == 0 || std::strcmp(e, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0)
                wq = WeightQuant::kQ4_0;
        }
    }
    impl_->wquant = wq;
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    impl_->cb_q4 = true;
#else
    impl_->cb_q4 = opts.codebook_q4;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_CB_Q4"); e && *e) impl_->cb_q4 = (e[0] == '1');
    impl_->head_q4 = opts.head_q4;
    impl_->head_screen = !impl_->head_q4 && (opts.head_screen || draft_head_screen_enabled());

    // 3. Open model.safetensors & validate all tensor names/shapes
    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {   // kCodebook
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
        if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
        if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
    }
    blob_bytes = align256(blob_bytes);

    // 4. Allocate device weight arena & convert/tile directly on GPU
    impl_->device = device;
    const OnDevice on_dev(device);
    impl_->sm80 = cuda_sm80_or_newer(device);
#if defined(__HIP_PLATFORM_AMD__)
    impl_->hip_wmma = hip_is_gfx11_wmma(device);
    if (const char* e = std::getenv("STRATA_DFLASH_WMMA"); e && e[0] == '0') impl_->hip_wmma = false;
    impl_->hip_rdna34 = hip_is_rdna34(device);
    impl_->fork_default = false;
#else
#if defined(STRATA_GPU_SYCL)
    impl_->attn_tc = df2k::xmx_bf16(nullptr);   // the attention on XMX where the device has bf16 dpas
#else
    impl_->attn_tc = impl_->sm80;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_ATTN_TC"); e && e[0] == '0') impl_->attn_tc = false;
    impl_->kv_bf16 = impl_->attn_tc;
    if (const char* e = std::getenv("STRATA_POLY_DF2_KV_BF16"); e && e[0] == '0') impl_->kv_bf16 = false;
#if defined(STRATA_GPU_SYCL)
    impl_->xmx_i8 = df2k::xmx_s8(nullptr);
    if (const char* e = std::getenv("STRATA_POLY_DF2_BATCH_TC"); e && e[0] == '0') impl_->batch_tc = false;
    impl_->gemm_tc = impl_->xmx_i8;
#else
    impl_->gemm_tc = impl_->sm80;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_GEMM_TC"); e && *e) impl_->gemm_tc = (e[0] != '0');
    impl_->bf16_f32 = true;   // measured 20% faster than BF16 TC on ncols<=8 AND exact FP32 inputs (cos=1.000000)
    if (const char* e = std::getenv("STRATA_POLY_DF2_BF16_TC"); e && e[0] == '1') impl_->bf16_f32 = false;
    if (const char* e = std::getenv("STRATA_POLY_DF2_BF16_F32"); e && *e) impl_->bf16_f32 = (e[0] != '0');
    impl_->fork_default = true;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_FORK"); e && *e) impl_->fork_default = (e[0] == '1');
    if (const char* e = std::getenv("STRATA_DF2_GEMM"); e && *e) {
        const int v = std::atoi(e);
        if (v > 0) {
            impl_->q4_variant = v;
            impl_->q8_tune = v;
        }
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_GEMM4"); e && *e) impl_->q4_variant = std::atoi(e);
    {
        const char* e = std::getenv("STRATA_POLY_DF2_PDL");
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->pdl_on = !(e && e[0] == '0');
#else
        impl_->pdl_on = false;
        (void) e;
#endif
    }
    {
        const char* e = std::getenv("STRATA_POLY_DF2_FUSED_TOPK");
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->fused_topk = !(e && e[0] == '0');
#else
        impl_->fused_topk = (e && e[0] == '1');
#endif
    }
    impl_->sm_count = 0;
    if (cudaDeviceGetAttribute(&impl_->sm_count, cudaDevAttrMultiProcessorCount, impl_->device) != cudaSuccess) {
        (void) cudaGetLastError();
        impl_->sm_count = 0;
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() {
            if (p) cudaFree(p);
        }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    for (const PlanItem& item : plan) {
        const SafeTensorsFile::Entry* e = st.find(item.name);
        if (!st.read_into(sf, *e, hbuf, err)) {
            impl_->release_all();
            return false;
        }
        const int64_t nel = item.rows * item.cols;
        uint8_t* dst = impl_->blob + item.dst_off;
        slot_off[item.name] = item.dst_off;

        if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
            if (e->dtype == "F32") {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                if (item.gemma_add1) {
                    add_const_f32_kernel((unsigned) ((nel + 255) / 256), 256, 0, nullptr, reinterpret_cast<float*>(dst),
                                                                                  (size_t) nel, 1.0f);
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                bf16_to_f32_kernel((unsigned) ((nel + 255) / 256), 256, 0, nullptr,
                    reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<float*>(dst), (size_t) nel,
                    item.gemma_add1 ? 1.0f : 0.0f);
            }
        } else if (item.kind == PlanItem::kCodebook) {
            if (e->dtype != "BF16") {
                err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (!impl_->cb_q4) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                bf16_to_q4_rows_kernel((unsigned) ((nblk + 255) / 256), 256, 0, nullptr,
                    reinterpret_cast<const uint16_t*>(tmp_dev), dst, nblk);
            }
        } else {   // kMat
            if (e->dtype != "BF16") {
                err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (wq == WeightQuant::kBF16) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                if (wq == WeightQuant::kQ8_0) {
                    bf16_to_q8_tile_kernel((unsigned) ((nblk + 255) / 256), 256, 0, nullptr,
                        reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<int8_t*>(dst),
                        reinterpret_cast<__half*>(dst + (size_t) nel), (int) item.cols, nblk);
                } else {
                    bf16_to_q4_tile_kernel((unsigned) ((nblk + 255) / 256), 256, 0, nullptr,
                        reinterpret_cast<const uint16_t*>(tmp_dev), dst,
                        reinterpret_cast<__half*>(dst + (size_t) nel / 2), (int) item.cols, nblk);
                }
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("dflash2_poly: GPU conversion failed for ") + item.name + ": " +
                  cudaGetErrorString(cudaGetLastError());
            impl_->release_all();
            return false;
        }
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
        L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
        L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
        L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
        L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
    }

    // 5. Create streams & events
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    const bool hi_prio = [] {
        const char* e = std::getenv("STRATA_POLY_DF2_PRIO");
        return e && e[0] == '1';
    }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&impl_->cs, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->cs2, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->early, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    const bool hi_prio = [] {
        const char* e = std::getenv("STRATA_POLY_DF2_PRIO");
        return !(e && e[0] == '0');
    }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&impl_->cs, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->cs2, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->early, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2_poly: failed creating streams";
        impl_->release_all();
        return false;
    }
    bool ev_ok = cudaEventCreateWithFlags(&impl_->ev_fork, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_join, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->early_done, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[0], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[1], cudaEventDisableTiming) == cudaSuccess;
    for (int l = 0; ev_ok && l < 8; ++l)
        ev_ok = cudaEventCreateWithFlags(&impl_->ev_ctx[l], cudaEventDisableTiming) == cudaSuccess;
    if (!ev_ok) {
        err = "dflash2_poly: failed creating events";
        impl_->release_all();
        return false;
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_TIMING"); e && e[0] == '1') {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_HEAD_TIMING"); e && e[0] == '1') {
        impl_->head_timing = true;
        impl_->graphs_on = false;   // stream-level events measure exact LM head stage duration
        cudaEventCreate(&impl_->ev_head_a);
        cudaEventCreate(&impl_->ev_head_b);
        if (!impl_->timing) {
            impl_->timing = true;
            cudaEventCreate(&impl_->ev_a);
            cudaEventCreate(&impl_->ev_b);
        }
    }

    // 6. Allocate scratch, KV ring, and mapped staging buffers
    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = kMaxRows;
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * (((C.num_heads / C.num_kv_heads) + 3) / 4);

    bool ok = dev_alloc(&impl_->d_meta, 32) &&
              dev_alloc(&impl_->d_meta_early, 32) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, kMaxRows) + 4096) &&
#if !defined(STRATA_GPU_SYCL)
              dev_alloc(&impl_->xil_head, kernels::native_q8_1_il_bytes(N, kMaxRows) + 4096) &&
#endif
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, B * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, B * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * B * 128) &&
              dev_alloc(&impl_->rope_inv, 64) &&
              dev_alloc(&impl_->fcy, B * N) &&
              dev_alloc(&impl_->hctx, B * N) &&
              dev_alloc(&impl_->kc, B * KV) &&
              dev_alloc(&impl_->vc, B * KV) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate, B * I) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->part, (size_t) kMaxAttnChunks * (size_t) n_tiles * 32 * 130) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->toptok, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->hsel, (size_t) kMaxDrafts * R) &&
              dev_alloc(&impl_->topscratch, (size_t) kMaxDrafts * kMaxTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, B * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing);
    for (int l = 0; ok && l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            ok = dev_alloc(&impl_->kring_b[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring_b[l], (size_t) kRing * C.num_kv_heads * kHd);
        } else {
            ok = dev_alloc(&impl_->kring[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring[l], (size_t) kRing * C.num_kv_heads * kHd);
        }
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers in VRAM";
        impl_->release_all();
        return false;
    }

    void* hd = nullptr;
    void* dd = nullptr;
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped early meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta_early = static_cast<int32_t*>(hd);
    impl_->m_meta_early = static_cast<int32_t*>(dd);
    const size_t out_ints = 32u + 2u * (size_t) kMaxDrafts * (size_t) kTopK;
    if (!alloc_mapped(out_ints * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;
    impl_->out_q_ids = static_cast<int32_t*>(dd) + 32;
    impl_->out_q_p = reinterpret_cast<float*>(dd) + 32 + kMaxDrafts * kTopK;
    if (!alloc_mapped(sizeof(PolyTreeSpec), &hd, &dd)) {
        err = "dflash2_poly: mapped tree spec allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_tree = static_cast<PolyTreeSpec*>(hd);
    impl_->d_tree = static_cast<PolyTreeSpec*>(dd);
    fill_linear_poly_tree(*impl_->h_tree, B);

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    // Stream-ordered initialization on impl_->cs (zero legacy-stream cudaMemset races; Strata 7d447c688).
    // Zero `landing` too so startup warm_commit() reads deterministic zeros before any target window runs (#1734).
    cudaMemsetAsync(impl_->rt_ctx, 0, 2 * B * 128 * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
    cudaMemsetAsync(impl_->landing, 0, B * (size_t) TAP_N * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqp, 0, B * max_k_act + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqc, 0, B * (size_t) TAP_N + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdc, 0, (B * ((size_t) TAP_N / 32) + 64) * sizeof(float), impl_->cs);
    for (int l = 0; l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            cudaMemsetAsync(impl_->kring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
            cudaMemsetAsync(impl_->vring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
        } else {
            cudaMemsetAsync(impl_->kring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
            cudaMemsetAsync(impl_->vring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
        }
    }
    rope_inv_kernel(1, 64, 0, impl_->cs, rope_theta_d, impl_->rope_inv);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void* hd = nullptr;
        void* dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpy(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (impl_->head_q4) {
        if (!q4_draft_head_type_supported(head_type)) {
            err = "dflash2_poly: head_q4 does not support head GGUF type " + std::to_string(head_type);
            return false;
        }
        const int align = q4_draft_head_type_align(head_type);
        if ((impl_->cfg.hidden_size % align) != 0) {
            err = "dflash2_poly: head_q4 requires hidden_size divisible by " + std::to_string(align);
            return false;
        }
    } else if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type) &&
               !(impl_->head_screen && draft_head_screen_supported(head_type, impl_->cfg.hidden_size))) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }

    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    if (impl_->dvocab) {
        cudaFree(impl_->dvocab);
        impl_->dvocab = nullptr;
    }
    if (impl_->dhead) {
        cudaFree(impl_->dhead);
        impl_->dhead = nullptr;
    }
    if (impl_->q4_head) {
        cudaFree(impl_->q4_head);
        impl_->q4_head = nullptr;
    }
    if (impl_->q4_act) {
        cudaFree(impl_->q4_act);
        impl_->q4_act = nullptr;
    }
    if (impl_->screen_table) {
        if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
        impl_->screen_table = nullptr;
        impl_->screen_table_owned = false;
    }
    if (impl_->screen_scratch) {
        cudaFree(impl_->screen_scratch);
        impl_->screen_scratch = nullptr;
    }
    if (impl_->logits) {
        cudaFree(impl_->logits);
        impl_->logits = nullptr;
    }
    if (impl_->vram >= impl_->head_vram) impl_->vram -= impl_->head_vram;
    impl_->head_vram = 0;
    impl_->bound_head = false;

    auto free_new_head = [&]() {
        if (impl_->dvocab) {
            cudaFree(impl_->dvocab);
            impl_->dvocab = nullptr;
        }
        if (impl_->dhead) {
            cudaFree(impl_->dhead);
            impl_->dhead = nullptr;
        }
        if (impl_->q4_head) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
        }
        if (impl_->q4_act) {
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
        }
        if (impl_->screen_table) {
            if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
            impl_->screen_table = nullptr;
            impl_->screen_table_owned = false;
        }
        if (impl_->screen_scratch) {
            cudaFree(impl_->screen_scratch);
            impl_->screen_scratch = nullptr;
        }
    };

    const int N = impl_->cfg.hidden_size;
    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;
    uint64_t added_vram = 0;

    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        active_rows = (int64_t) draft_vocab.size();
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }

    bool used_screen = false;
    if (impl_->head_screen && !impl_->head_q4 && draft_head_screen_supported(head_type, N)) {
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const bool borrow_shared = (impl_->ext_screen_table != nullptr && draft_vocab.empty());
        const size_t tbl_bytes = borrow_shared ? 0u : draft_head_screen_bytes(N, active_rows);
        const size_t scr_bytes = draft_head_screen_topk_scratch_bytes(active_rows, kMaxDrafts);
        size_t free_b = 0, total_b = 0;
        const bool have_info = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        const size_t need_b = dv_bytes + tbl_bytes + scr_bytes + (borrow_shared ? (64ULL << 20) : (256ULL << 20));
        if (have_info && free_b < need_b) {
            std::fprintf(stderr,
                         "dflash2_poly: 2-bit shortlist head needs %.1f MiB (+%u MiB margin), only %.1f MiB free; "
                         "falling back to native head\n",
                         double(dv_bytes + tbl_bytes + scr_bytes) / 1048576.0, borrow_shared ? 64u : 256u,
                         double(free_b) / 1048576.0);
        } else {
            bool s_ok = true;
            if (dv_bytes > 0) {
                s_ok = cudaMalloc((void**) &impl_->dvocab, dv_bytes) == cudaSuccess &&
                       cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (s_ok) {
                if (borrow_shared) {
                    impl_->screen_table = const_cast<void*>(impl_->ext_screen_table);
                    impl_->screen_table_owned = false;
                } else {
                    s_ok = cudaMalloc(&impl_->screen_table, tbl_bytes) == cudaSuccess;
                    impl_->screen_table_owned = s_ok;
                }
            }
            if (s_ok) s_ok = cudaMalloc(&impl_->screen_scratch, scr_bytes) == cudaSuccess;
            if (s_ok && !borrow_shared) {
                try {
                    draft_head_screen_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows,
                                           impl_->screen_table, impl_->cs);
                    s_ok = (cudaStreamSynchronize(impl_->cs) == cudaSuccess);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "dflash2_poly: 2-bit shortlist pack failed (%s); falling back to native head\n",
                                 ex.what());
                    s_ok = false;
                }
            }
            if (s_ok) {
                added_vram += dv_bytes + tbl_bytes + scr_bytes;
                active_head = head_w_dev;   // native target head stays untouched for exact rescoring
                used_screen = true;
                std::fprintf(stderr,
                             "dflash2_poly: 2-bit shortlist draft head active (rows=%lld/%lld, type=%u, table=%.1f MiB%s, "
                             "scratch=%.1f MiB)\n",
                             (long long) active_rows, (long long) head_rows, head_type,
                             double(draft_head_screen_bytes(N, active_rows)) / 1048576.0,
                             borrow_shared ? " shared" : "", double(scr_bytes) / 1048576.0);
            } else {
                (void) cudaGetLastError();
                free_new_head();
            }
        }
    }

    if (used_screen) {
        // already packed & ready above
    } else if (impl_->head_q4) {
        size_t dv_bytes = 0;
        if (!draft_vocab.empty()) {
            dv_bytes = draft_vocab.size() * sizeof(int32_t);
            if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess) {
                err = "dflash2_poly: draft vocab index table does not fit in VRAM";
                return false;
            }
            cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        }
        const size_t q4_bytes = q4_draft_head_bytes(N, active_rows);
        const size_t act_bytes = q4_draft_head_act_bytes(N, kMaxDrafts);
        if (cudaMalloc(&impl_->q4_head, q4_bytes) != cudaSuccess ||
            cudaMalloc(&impl_->q4_act, act_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->q4_head) {
                cudaFree(impl_->q4_head);
                impl_->q4_head = nullptr;
            }
            if (impl_->q4_act) {
                cudaFree(impl_->q4_act);
                impl_->q4_act = nullptr;
            }
            err = "dflash2_poly: Q4_0 draft head does not fit in VRAM";
            return false;
        }
        try {
            q4_draft_head_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows, impl_->q4_head,
                               impl_->cs);
        } catch (const std::exception& ex) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            err = std::string("dflash2_poly: Q4_0 draft head pack failed: ") + ex.what();
            return false;
        }
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: Q4_0 draft head pack sync failed";
            return false;
        }
        added_vram += dv_bytes + q4_bytes + act_bytes;
        active_head = impl_->q4_head;
    } else if (!draft_vocab.empty()) {
        const size_t row_bytes = (head_type == 0u)    ? ((size_t) N * 4u)
                                 : (head_type == 30u) ? ((size_t) N * 2u)
                                                      : kernels::native_mmvq_weight_bytes((int) head_type, N, 1);
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const size_t dh_bytes = draft_vocab.size() * row_bytes;
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->dhead) {
                cudaFree(impl_->dhead);
                impl_->dhead = nullptr;
            }
            err = "dflash2_poly: draft head subset does not fit in VRAM";
            return false;
        }
        cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        gather_rows_kernel((unsigned) draft_vocab.size(), 256, 0, nullptr, static_cast<const uint8_t*>(head_w_dev),
                                                                   (int64_t) row_bytes, impl_->dvocab,
                                                                   (int64_t) draft_vocab.size(), impl_->dhead);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: draft head gather failed";
            return false;
        }
        added_vram += dv_bytes + dh_bytes;
        active_head = impl_->dhead;
    }

    const bool skip_logits = (impl_->head_q4 && impl_->fused_topk && N <= 2048) || used_screen;
    if (!skip_logits) {
        const size_t logits_bytes = (size_t) kMaxDrafts * (size_t) active_rows * sizeof(float);
        if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: failed allocating draft logits buffer";
            return false;
        }
        added_vram += logits_bytes;
    }
    impl_->head_vram = added_vram;
    impl_->vram += added_vram;
    impl_->head_w = active_head;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::set_shared_screen_table(const void* tbl) {
    if (impl_) impl_->ext_screen_table = tbl;
}

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
        if (impl_->draft_waited_early) {
            impl_->early_inflight = false;
            impl_->draft_waited_early = false;
        }
    }
    if (impl_->early_inflight) {
        (void) cudaEventSynchronize(impl_->early_done);
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    ++impl_->epoch;
    if (impl_->epoch == 0) {
        cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        impl_->epoch = 1;
    }
}

bool DFlash2Drafter::early_commit_sync(std::string& err) {
    if (!impl_->early_inflight) return true;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaEventSynchronize(impl_->early_done);
    impl_->early_inflight = false;
    impl_->draft_waited_early = false;
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: early_commit_sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

void DFlash2Drafter::wait_early_commit(void* stream) {
    if (!impl_->early_inflight || !impl_->early_done || !stream) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), impl_->early_done, 0);
}

bool DFlash2Drafter::warm_commit(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before warm_commit()";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit idle sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const size_t tap_floats = (size_t) impl_->cfg.tap_layers.size() * (size_t) impl_->cfg.hidden_size;
    if (cudaMemsetAsync(impl_->landing, 0, (size_t) kMaxRows * tap_floats * sizeof(float), impl_->early) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero landing: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (impl_->graphs_on) {
        for (int n = 1; n <= kMaxRows; ++n) {
            if (!impl_->capture_early_graph(n, impl_->landing, err)) return false;
        }
    }
    // Run one throwaway 1-row commit on the idle device so lazy CUDA module loading finishes before any live
    // doorbell verify window (Basalt #1734). Also run 2 rows if INT8 TC GEMM is enabled (ncols >= 2 path).
    auto run_throwaway = [&](int n) -> bool {
        for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = i;
        impl_->h_meta_early[18] = impl_->epoch;
        if (impl_->graphs_on && impl_->exec_ctx[n]) {
            const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
            if (le != cudaSuccess) {
                err = std::string("dflash2_poly: warm_commit launch: ") + cudaGetErrorString(le);
                return false;
            }
        } else {
            if (!impl_->record_context_early(impl_->landing, n, impl_->early, err)) return false;
        }
        const cudaError_t se = cudaStreamSynchronize(impl_->early);
        if (se != cudaSuccess) {
            err = std::string("dflash2_poly: warm_commit sync: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };
    if (!run_throwaway(1)) return false;
    if (impl_->gemm_tc && kMaxRows >= 2) {
        if (!run_throwaway(2)) return false;
    }
    reset();
    return true;
}

bool DFlash2Drafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n < 1 || n > kMaxRows || taps_dev == nullptr || pos0 < 0) {
        err = "dflash2_poly: invalid commit_after args";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: commit_after exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const OnDevice on_dev(impl_->device);
    for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = (int32_t) (pos0 + i);
    impl_->h_meta_early[18] = impl_->epoch;
    if (ev_after != nullptr) {
        const cudaError_t we = cudaStreamWaitEvent(impl_->early, static_cast<cudaEvent_t>(ev_after), 0);
        if (we != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after wait: ") + cudaGetErrorString(we);
            return false;
        }
    }
    if (impl_->graphs_on && taps_dev == impl_->landing && impl_->exec_ctx[n] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_context_early(taps_dev, n, impl_->early, err)) return false;
    }
    const cudaError_t re = cudaEventRecord(impl_->early_done, impl_->early);
    if (re != cudaSuccess) {
        err = std::string("dflash2_poly: commit_after event record: ") + cudaGetErrorString(re);
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    const OnDevice on_dev(impl_->device);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (n > kMaxRows) {
        err = "dflash2_poly: context_async supports at most 8 rows (use context() for larger batches)";
        return false;
    }
    if (!context_wait(err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: context_async wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[18] = impl_->epoch;
    copy_i32_kernel(1, 32, 0, impl_->cs, impl_->d_meta, impl_->m_meta, 32);
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    // If n exceeds the sliding window, only the tail window rows can ever be attended
    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->epoch;
    copy_i32_kernel(1, 32, 0, impl_->cs, impl_->d_meta, impl_->m_meta, 32);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            iota_pos_kernel((m + 255) / 256, 256, 0, impl_->cs, cb->pos, (int32_t) (pos0 + off), m);
            rope_table_inv_kernel(m, 64, 0, impl_->cs, cb->pos, m, impl_->rope_inv, cb->rt);
            if (!bf16) {
                quant_rows_kernel(dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs,
                    src, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            rms_quant_kernel(m, 256, 0, impl_->cs, cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                       impl_->cfg.rms_norm_eps,
                                                       bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                       bf16 ? nullptr : cb->xdc);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->epoch;
            copy_i32_kernel(1, 32, 0, impl_->cs, impl_->d_meta, impl_->m_meta, 32);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    if (!impl_->graphs_on) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
    }
    for (int n = 0; n <= kMaxRows; ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf) {
        if (!impl_->capture_mega_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (!context_wait(err)) return false;

    const OnDevice on_dev(impl_->device);
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length " + std::to_string(s) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    const int B = impl_->cfg.block_size;

    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->epoch;
    {
        auto& dctx = dflash2_draw_context();
        const float dt = dctx.temperature;
        int32_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
        impl_->h_meta[19] = dt_bits;
        impl_->h_meta[20] = (int32_t) (uint32_t) (dctx.seed & 0xffffffffull);
        impl_->h_meta[21] = (int32_t) (uint32_t) (dctx.seed >> 32);
        impl_->h_meta[22] = (int32_t) (uint32_t) (dctx.counter & 0xffffffffull);
        impl_->h_meta[23] = (int32_t) (uint32_t) (dctx.counter >> 32);
        impl_->last_draw_active = (dt > 0.0f);
        impl_->last_draw_pos = s;
        impl_->last_draw_anchor = anchor;
        if (impl_->last_draw_active) dctx.valid = false;
    }
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < B; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    for (int i = B; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
    if (use_graph) {
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = impl_->cfg.block_size - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts) drafts[i] = impl_->h_out[i];
            if (probs) probs[i] = hp[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    if (impl_->last_draw_active) {
        auto& dctx = dflash2_draw_context();
        const int n_out = std::min(impl_->ndraft, kMaxDrafts);
        const int32_t* hq_ids = impl_->h_out + 32;
        const float* hq_p = reinterpret_cast<const float*>(impl_->h_out) + 32 + kMaxDrafts * kTopK;
        std::memcpy(dctx.q_ids, hq_ids, (size_t) n_out * kTopK * sizeof(int32_t));
        std::memcpy(dctx.q_p, hq_p, (size_t) n_out * kTopK * sizeof(float));
        dctx.pos = impl_->last_draw_pos;
        dctx.anchor = impl_->last_draw_anchor;
        dctx.n_drafts = n_out;
        dctx.top_k = kTopK;
        dctx.valid = true;
        impl_->last_draw_active = false;
    }
    if (impl_->head_timing && impl_->ev_head_a && impl_->ev_head_b) {
        float hg = 0.0f;
        if (cudaEventElapsedTime(&hg, impl_->ev_head_a, impl_->ev_head_b) == cudaSuccess) ms_head += hg;
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft_launch_mega(void* verify_ev, std::string& err) {
    if (!loaded() || !bound() || impl_->embed_kind != Impl::EmbedKind::kDeviceBuf) {
        err = "dflash2_poly: mega launch requires loaded + bound device_embed";
        return false;
    }
    if (!context_wait(err)) return false;

    const OnDevice on_dev(impl_->device);
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    impl_->last_draw_active = false;
    if (impl_->graphs_on && !impl_->exec_mega) {
        const Clock::time_point tc = Clock::now();
        if (!impl_->capture_mega_graph(err)) return false;
        ms_capture += ms_since(tc);
    }
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    if (verify_ev != nullptr) {
        if (cudaStreamWaitEvent(impl_->cs, static_cast<cudaEvent_t>(verify_ev), 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait verify: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (impl_->graphs_on && impl_->exec_mega) {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec_mega, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: mega cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round_mega(impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }
    impl_->launched = true;
    return true;
}

void DFlash2Drafter::draft_discard_inflight() {
    if (!impl_ || !impl_->launched) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamSynchronize(impl_->cs);
    impl_->launched = false;
    impl_->last_draw_active = false;
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
}

int32_t* DFlash2Drafter::device_meta() const { return impl_ ? impl_->d_meta : nullptr; }
int32_t DFlash2Drafter::epoch_value() const { return impl_ ? impl_->epoch : 0; }
bool DFlash2Drafter::uses_device_embed() const {
    return impl_ && impl_->bound_embed && impl_->embed_kind == Impl::EmbedKind::kDeviceBuf;
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

#if !defined(STRATA_GPU_SYCL)   // dflash2_poly.hpp: inline on SYCL
void DFlash2Drafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    max_width = std::max(1, std::min(max_width, 16));
    const bool changed = (impl_->tree_on != on) || (impl_->tree_temp != temp) ||
                         (impl_->tree_decay != depth_decay) || (impl_->tree_width != max_width);
    if (!changed) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_width = max_width;
}

bool DFlash2Drafter::tree_mode() const { return impl_ && impl_->tree_on && impl_->h_tree != nullptr; }

const PolyTreeSpec* DFlash2Drafter::last_tree() const {
    return (impl_ && impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}
#endif

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs(true);
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
bool DFlash2Drafter::head_screen() const { return impl_->screen_table != nullptr; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpy(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpy(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    tap_hc_mean_kernel(dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                       static_cast<cudaStream_t>(stream), hc_streams, out, out_stride, n_embd, hc);
    check_kernel("tap_hc_mean");
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    tap_copy_rows_kernel(dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                         static_cast<cudaStream_t>(stream), src, src_stride, out, out_stride, n_embd);
    check_kernel("tap_copy_rows");
}

// poly_pdl.hpp's scope flag (kernels.cu on CUDA and HIP, not in this build): PDL is never used here
bool& poly_pdl_scope() {
    thread_local bool on = false;
    return on;
}

}  // namespace strata::poly
