// metal/src/poly/qwen4_ple_mtp.cpp - Native Metal host launchers for zero-copy GPU PLE,
// GPU token_embd gather, GPU-chained MTP pick, and DFlash2 fused greedy accept.
#include "qwen4_ple_mtp.hpp"
#include "launch.hpp"
#include "quantized.hpp"

#include <Metal/Metal.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

struct PleMtpArgs {
    const void* p[8]{};
    uint64_t u64[4]{};
    int n[8]{};
    float f[2]{};
};
static_assert(sizeof(PleMtpArgs) == 136);

const char* gather_type_suffix(uint32_t ggml_type) noexcept {
    if (ggml_type == 0u) return "f32";
    if (ggml_type == 1u) return "f16";
    if (ggml_type == 30u) return "bf16";
    return metal_detail::quant_name(static_cast<int>(ggml_type));
}

bool gather_type_is_unquant(uint32_t ggml_type) noexcept {
    return ggml_type == 0u || ggml_type == 1u || ggml_type == 30u;
}

const std::string& ple_mtp_source() {
    static const std::string src =
        "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
        metal_detail::read_source(STRATA_POLY_QUANT_COMMON) +
        metal_detail::read_source(STRATA_POLY_DEQUANT_SOURCE) +
        metal_detail::read_source(STRATA_POLY_QWEN4_PLE_MTP_SOURCE);
    return src;
}

inline uint32_t grid_div(size_t n, uint32_t per) {
    return static_cast<uint32_t>((n + size_t(per) - 1) / size_t(per));
}

}  // namespace

size_t metal_max_buffer_length() noexcept {
    MTL::Device* dev = gpu::metal::device();
    return dev ? static_cast<size_t>(dev->maxBufferLength()) : 0u;
}

bool q4_metal_gather_type_supported(uint32_t ggml_type) noexcept {
    return gather_type_suffix(ggml_type) != nullptr;
}

void q4_ple_gather_dequant(const void* ple_table_dev, uint32_t ple_type, size_t row_bytes, uint64_t table_rows,
                           const int32_t* d_ctx, const uint64_t* d_mult, const uint64_t* d_offsets,
                           const uint64_t* d_vocab_sizes, float* out,
                           int ngram, int per_gram, int n_heads, int head_dim, int rows, void* stream) {
    if (rows <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const char* suf = gather_type_suffix(ple_type);
    if (!suf) throw std::invalid_argument("q4_ple_gather_dequant: unsupported GGUF type " + std::to_string(ple_type));
    if (!gather_type_is_unquant(ple_type) && (head_dim % 16 != 0))
        throw std::invalid_argument("q4_ple_gather_dequant: quantized head_dim must be a multiple of 16");

    PleMtpArgs a;
    a.p[0] = ple_table_dev;
    a.p[1] = d_ctx;
    a.p[2] = d_mult;
    a.p[3] = d_offsets;
    a.p[4] = d_vocab_sizes;
    a.p[5] = out;
    a.u64[0] = static_cast<uint64_t>(row_bytes);
    a.u64[1] = table_rows;
    a.n[0] = ngram;
    a.n[1] = per_gram;
    a.n[2] = n_heads;
    a.n[3] = head_dim;

    const gpu::metal::Access modes[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[6] = {
        size_t(table_rows) * row_bytes,
        size_t(rows) * size_t(ngram) * sizeof(int32_t),
        size_t(ngram) * sizeof(uint64_t),
        size_t(n_heads) * sizeof(uint64_t),
        size_t(n_heads) * sizeof(uint64_t),
        size_t(rows) * size_t(n_heads) * size_t(head_dim) * sizeof(float),
    };
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(rows) * uint64_t(n_heads) * (uint64_t(row_bytes) + 4ULL * uint64_t(head_dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 0});
    }
    const std::string kname = std::string("q4_ple_gather_") + suf;
    metal_detail::dispatch("poly_qwen4_ple_mtp", ple_mtp_source(), kname.c_str(), a, stream,
                           {uint32_t(n_heads), uint32_t(rows), 1u}, 32u,
                           {a.p, 6u, true, nullptr, modes, sizes});
}

void q4_embed_gather(const void* tok_embd_dev, uint32_t tok_type, size_t row_bytes, uint64_t n_vocab,
                     const int32_t* d_tokens, float* out, int n_embd, int streams, int rows, float scale,
                     void* stream) {
    if (rows <= 0 || n_embd <= 0 || streams <= 0) return;
    const char* suf = gather_type_suffix(tok_type);
    if (!suf) throw std::invalid_argument("q4_embed_gather: unsupported GGUF type " + std::to_string(tok_type));
    const bool unquant = gather_type_is_unquant(tok_type);
    if (!unquant && (n_embd % 16 != 0))
        throw std::invalid_argument("q4_embed_gather: quantized n_embd must be a multiple of 16");

    PleMtpArgs a;
    a.p[0] = tok_embd_dev;
    a.p[1] = d_tokens;
    a.p[2] = out;
    a.u64[0] = static_cast<uint64_t>(row_bytes);
    a.u64[1] = n_vocab;
    a.n[0] = n_embd;
    a.n[1] = streams;
    a.f[0] = scale;

    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
    };
    const size_t sizes[3] = {
        size_t(n_vocab) * row_bytes,
        size_t(rows) * sizeof(int32_t),
        size_t(rows) * size_t(streams) * size_t(n_embd) * sizeof(float),
    };
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(rows) * (uint64_t(row_bytes) + 4ULL * uint64_t(streams) * uint64_t(n_embd));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 0});
    }
    const std::string kname = std::string("q4_embed_gather_") + suf;
    const uint32_t gx = unquant ? grid_div(size_t(n_embd), 256u) : grid_div(size_t(n_embd), 512u);
    const uint32_t threads = unquant ? 256u : 32u;
    metal_detail::dispatch("poly_qwen4_ple_mtp", ple_mtp_source(), kname.c_str(), a, stream,
                           {gx, uint32_t(rows), 1u}, threads,
                           {a.p, 3u, true, nullptr, modes, sizes});
}

void q4_mtp_pick(const float* logits, int nv, const int32_t* vocab_dev, int32_t* tok_next_out,
                 Likeliest* block_out, void* stream) {
    if (nv <= 0) return;
    PleMtpArgs a;
    a.p[0] = logits;
    a.p[1] = vocab_dev;
    a.p[2] = tok_next_out;
    a.p[3] = block_out;
    a.n[0] = nv;

    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {
        size_t(nv) * sizeof(float),
        vocab_dev ? size_t(nv) * sizeof(int32_t) : 0u,
        tok_next_out ? sizeof(int32_t) : 0u,
        block_out ? sizeof(Likeliest) : 0u,
    };
    const uint32_t threads = uint32_t(std::clamp((nv + 31) / 32 * 32, 32, 1024));
    metal_detail::dispatch("poly_qwen4_ple_mtp", ple_mtp_source(), "q4_mtp_pick", a, stream,
                           {1u, 1u, 1u}, threads,
                           {a.p, 4u, true, nullptr, modes, sizes});
}

void q4_df2_eval_accept(const Likeliest* d_picks, const int32_t* d_win_tok, int32_t* d_meta_out,
                        int32_t* d_acc_out, int t, int64_t pos0, int32_t epoch, int32_t mask_tok,
                        void* stream) {
    if (t <= 0) return;
    PleMtpArgs a;
    a.p[0] = d_picks;
    a.p[1] = d_win_tok;
    a.p[2] = d_meta_out;
    a.p[3] = d_acc_out;
    a.n[0] = t;
    a.n[1] = static_cast<int>(pos0);
    a.n[2] = epoch;
    a.n[3] = mask_tok;

    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
    };
    const size_t sizes[4] = {
        size_t(t) * sizeof(Likeliest),
        size_t(t) * sizeof(int32_t),
        32u * sizeof(int32_t),
        d_acc_out ? 2u * sizeof(int32_t) : 0u,
    };
    metal_detail::dispatch("poly_qwen4_ple_mtp", ple_mtp_source(), "q4_df2_eval_accept", a, stream,
                           {1u, 1u, 1u}, 32u,
                           {a.p, 4u, true, nullptr, modes, sizes});
}

}  // namespace strata::poly
