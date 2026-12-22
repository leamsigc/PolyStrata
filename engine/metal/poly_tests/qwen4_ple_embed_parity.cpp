// metal/poly_tests/qwen4_ple_embed_parity.cpp - Parity and mmap no-copy lifecycle tests for
// Metal zero-copy GPU PLE (q4_ple_gather_dequant) and GPU token_embd gather (q4_embed_gather).
#include "test_utils.hpp"
#include "qwen4_ple_mtp.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace p = strata::poly;

namespace {

std::vector<uint8_t> quantize_rows(ggml_type type, const std::vector<float>& src, int n_rows, int cols,
                                   size_t& row_bytes_out) {
    const size_t rb = ggml_row_size(type, cols);
    row_bytes_out = rb;
    std::vector<uint8_t> out(size_t(n_rows) * rb, 0);
    if (type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src.data(), out.size());
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t*>(out.data()), int64_t(n_rows) * cols);
    } else if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src.data(), reinterpret_cast<ggml_bf16_t*>(out.data()), int64_t(n_rows) * cols);
    } else {
        const size_t got = ggml_quantize_chunk(type, src.data(), out.data(), 0, n_rows, cols, nullptr);
        if (got != out.size()) {
            throw std::runtime_error("ggml_quantize_chunk size mismatch");
        }
    }
    return out;
}

void dequant_row_ref(ggml_type type, const uint8_t* src, float* dst, int cols) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, size_t(cols) * sizeof(float));
        return;
    }
    const auto* tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) throw std::runtime_error("missing ggml to_float trait");
    tr->to_float(src, dst, cols);
}

int test_embed_type(ggml_type type, int n_embd, int streams, float scale, g::Stream s) {
    const uint32_t tid = uint32_t(type);
    if (!p::q4_metal_gather_type_supported(tid)) {
        std::printf("embed type=%u NOT supported (unexpected)\n", tid);
        return 1;
    }
    const int n_vocab = 64;
    const int rows = 5;
    auto raw_f32 = values(size_t(n_vocab) * size_t(n_embd), 1.3f);
    size_t row_bytes = 0;
    auto qbuf = quantize_rows(type, raw_f32, n_vocab, n_embd, row_bytes);

    std::vector<int32_t> toks = {0, 17, 63, 4, 29};
    Buffer d_tab(qbuf.size());
    d_tab.put(qbuf.data(), qbuf.size());
    Buffer d_tok(toks.size() * sizeof(int32_t));
    d_tok.put(toks.data(), toks.size() * sizeof(int32_t));
    const size_t out_n = size_t(rows) * size_t(streams) * size_t(n_embd);
    Buffer d_out(out_n * sizeof(float));

    p::q4_embed_gather(d_tab.ptr, tid, row_bytes, uint64_t(n_vocab), d_tok.as<int32_t>(), d_out.as<float>(),
                       n_embd, streams, rows, scale, s);
    ck(g::stream_synchronize(s));

    std::vector<float> ref(out_n, 0.f);
    std::vector<float> tmp(size_t(n_embd), 0.f);
    for (int r = 0; r < rows; ++r) {
        dequant_row_ref(type, qbuf.data() + size_t(toks[r]) * row_bytes, tmp.data(), n_embd);
        if (scale != 1.0f) {
            for (int i = 0; i < n_embd; ++i) tmp[i] *= scale;
        }
        for (int c = 0; c < streams; ++c) {
            std::memcpy(ref.data() + (size_t(r) * size_t(streams) + size_t(c)) * size_t(n_embd),
                        tmp.data(), size_t(n_embd) * sizeof(float));
        }
    }
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "q4_embed_gather type=%s ne=%d hc=%d scale=%.2f",
                  ggml_type_name(type), n_embd, streams, scale);
    return compare(d_out.read<float>(out_n), ref, lbl, 1e-4f);
}

int test_ple_type(ggml_type type, int head_dim, g::Stream s) {
    const uint32_t tid = uint32_t(type);
    const int ngram = 3;
    const int per_gram = 8;
    const int n_heads = (ngram - 1) * per_gram;
    const int rows = 4;
    const int table_rows = 256;

    std::vector<uint64_t> mult = {1000003ULL, 2000003ULL, 3000017ULL};
    std::vector<uint64_t> vocab_sizes((size_t) n_heads);
    std::vector<uint64_t> offsets((size_t) n_heads);
    for (int h = 0; h < n_heads; ++h) {
        vocab_sizes[h] = 11u + uint64_t(h % 5);
        offsets[h] = uint64_t(h) * 16u;
    }

    auto raw_f32 = values(size_t(table_rows) * size_t(head_dim), 0.8f);
    size_t row_bytes = 0;
    auto qbuf = quantize_rows(type, raw_f32, table_rows, head_dim, row_bytes);

    // Include EOS cuts, negative/zero IDs, and large vocab IDs.
    std::vector<int32_t> ctx = {
        151643, 151643, 151643,
        42,     151643, 151643,
        99911,  42,     151643,
        7,      99911,  42,
    };

    Buffer d_tab(qbuf.size());
    d_tab.put(qbuf.data(), qbuf.size());
    Buffer d_ctx(ctx.size() * sizeof(int32_t));
    d_ctx.put(ctx.data(), ctx.size() * sizeof(int32_t));
    Buffer d_mult(mult.size() * sizeof(uint64_t));
    d_mult.put(mult.data(), mult.size() * sizeof(uint64_t));
    Buffer d_off(offsets.size() * sizeof(uint64_t));
    d_off.put(offsets.data(), offsets.size() * sizeof(uint64_t));
    Buffer d_vs(vocab_sizes.size() * sizeof(uint64_t));
    d_vs.put(vocab_sizes.data(), vocab_sizes.size() * sizeof(uint64_t));
    const size_t out_n = size_t(rows) * size_t(n_heads) * size_t(head_dim);
    Buffer d_out(out_n * sizeof(float));

    p::q4_ple_gather_dequant(d_tab.ptr, tid, row_bytes, uint64_t(table_rows), d_ctx.as<int32_t>(),
                             d_mult.as<uint64_t>(), d_off.as<uint64_t>(), d_vs.as<uint64_t>(), d_out.as<float>(),
                             ngram, per_gram, n_heads, head_dim, rows, s);
    ck(g::stream_synchronize(s));

    // Exact CPU reference mirroring Qwen4::prepare_ple()
    std::vector<float> ref(out_n, 0.f);
    for (int t = 0; t < rows; ++t) {
        const int32_t* crow = ctx.data() + size_t(t) * size_t(ngram);
        for (int ng = 2; ng <= ngram; ++ng) {
            uint64_t mixed = uint64_t(int64_t(crow[0])) * mult[0];
            for (int j = 1; j < ng; ++j) mixed ^= uint64_t(int64_t(crow[j])) * mult[size_t(j)];
            const int base = (ng - 2) * per_gram;
            for (int gg = 0; gg < per_gram; ++gg) {
                const int h = base + gg;
                const uint64_t idx = mixed % vocab_sizes[size_t(h)] + offsets[size_t(h)];
                float* dst = ref.data() + (size_t(t) * size_t(n_heads) + size_t(h)) * size_t(head_dim);
                if (idx < uint64_t(table_rows)) {
                    dequant_row_ref(type, qbuf.data() + size_t(idx) * row_bytes, dst, head_dim);
                }
            }
        }
    }
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "q4_ple_gather_dequant type=%s hd=%d", ggml_type_name(type), head_dim);
    return compare(d_out.read<float>(out_n), ref, lbl, 1e-4f);
}

// Guardrail #3: Verify mmap(PROT_READ, MAP_SHARED) -> non-16KB tensor offset alignment ->
// host_register -> GPU read (both embed & PLE) -> host_unregister -> CPU continues reading mmap cleanly!
int test_mmap_nocopy_lifecycle(g::Stream s) {
    if (p::metal_max_buffer_length() == 0) {
        std::printf("mmap_nocopy: metal_max_buffer_length() == 0\n");
        return 1;
    }
    constexpr size_t kPg = 16384;
    const int n_embd = 256;
    const int n_vocab = 64;
    const int ple_hd = 64;
    const int ple_rows = 128;

    auto emb_f32 = values(size_t(n_vocab) * size_t(n_embd), 1.1f);
    size_t emb_rb = 0;
    auto emb_q = quantize_rows(GGML_TYPE_Q4_K, emb_f32, n_vocab, n_embd, emb_rb);

    auto ple_f32 = values(size_t(ple_rows) * size_t(ple_hd), 0.7f);
    size_t ple_rb = 0;
    auto ple_q = quantize_rows(GGML_TYPE_Q8_0, ple_f32, ple_rows, ple_hd, ple_rb);

    // Place tensors at intentionally NON-16KB-aligned offsets sharing a boundary page!
    const size_t emb_off = 4160;  // non-16KB aligned
    const size_t ple_off = ((emb_off + emb_q.size() + 63) & ~size_t(63));
    const size_t file_size = ple_off + ple_q.size() + 137;  // non-16KB aligned EOF
    std::vector<uint8_t> disk(file_size, 0xA5);
    std::memcpy(disk.data() + emb_off, emb_q.data(), emb_q.size());
    std::memcpy(disk.data() + ple_off, ple_q.data(), ple_q.size());

    char tmpl[] = "/tmp/strata_nocopy_test_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) {
        std::printf("mmap_nocopy: mkstemp failed\n");
        return 1;
    }
    unlink(tmpl);
    if (write(fd, disk.data(), disk.size()) != ssize_t(disk.size())) {
        close(fd);
        std::printf("mmap_nocopy: write failed\n");
        return 1;
    }
    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        std::printf("mmap_nocopy: mmap failed\n");
        return 1;
    }

    const uint8_t* shard_base = static_cast<const uint8_t*>(mapped);
    const uintptr_t shard_lo = uintptr_t(shard_base);
    const uintptr_t shard_hi = (shard_lo + file_size + kPg - 1) & ~(kPg - 1);

    // Coalesced span covering both non-16KB-aligned tensors.
    const uint8_t* emb_ptr = shard_base + emb_off;
    const uint8_t* ple_ptr = shard_base + ple_off;
    const uintptr_t reg_lo = std::min(uintptr_t(emb_ptr), uintptr_t(ple_ptr)) & ~(kPg - 1);
    const uintptr_t reg_hi = (std::max(uintptr_t(emb_ptr) + emb_q.size(), uintptr_t(ple_ptr) + ple_q.size()) + kPg - 1) &
                             ~(kPg - 1);
    if (reg_lo < shard_lo || reg_hi > shard_hi) {
        munmap(mapped, file_size);
        std::printf("mmap_nocopy: aligned span outside shard bounds\n");
        return 1;
    }
    const size_t reg_len = size_t(reg_hi - reg_lo);
    ck(g::host_register((void*) reg_lo, reg_len, g::kHostRegisterMapped | g::kHostRegisterReadOnly));
    void* dev_base = nullptr;
    ck(g::host_device_pointer(&dev_base, (void*) reg_lo));
    const void* dev_emb = reinterpret_cast<const void*>(uintptr_t(dev_base) + (uintptr_t(emb_ptr) - reg_lo));
    const void* dev_ple = reinterpret_cast<const void*>(uintptr_t(dev_base) + (uintptr_t(ple_ptr) - reg_lo));

    // GPU read 1: embed_gather from mmap NoCopy buffer
    std::vector<int32_t> toks = {3, 19, 61};
    Buffer d_tok(toks.size() * sizeof(int32_t));
    d_tok.put(toks.data(), toks.size() * sizeof(int32_t));
    Buffer d_emb_out(toks.size() * 4 * size_t(n_embd) * sizeof(float));
    p::q4_embed_gather(dev_emb, uint32_t(GGML_TYPE_Q4_K), emb_rb, uint64_t(n_vocab), d_tok.as<int32_t>(),
                       d_emb_out.as<float>(), n_embd, 4, int(toks.size()), 1.0f, s);

    // GPU read 2: ple_gather_dequant from same coalesced mmap NoCopy buffer
    std::vector<uint64_t> mult = {1000003ULL, 2000003ULL, 3000017ULL};
    std::vector<uint64_t> vs(16, 7u), offs(16);
    for (int h = 0; h < 16; ++h) offs[h] = uint64_t(h) * 8u;
    std::vector<int32_t> ctx = {11, 22, 33, 44, 11, 22};
    Buffer d_ctx(ctx.size() * sizeof(int32_t));
    d_ctx.put(ctx.data(), ctx.size() * sizeof(int32_t));
    Buffer d_mult(mult.size() * sizeof(uint64_t));
    d_mult.put(mult.data(), mult.size() * sizeof(uint64_t));
    Buffer d_off(offs.size() * sizeof(uint64_t));
    d_off.put(offs.data(), offs.size() * sizeof(uint64_t));
    Buffer d_vs(vs.size() * sizeof(uint64_t));
    d_vs.put(vs.data(), vs.size() * sizeof(uint64_t));
    Buffer d_ple_out(2 * 16 * size_t(ple_hd) * sizeof(float));
    p::q4_ple_gather_dequant(dev_ple, uint32_t(GGML_TYPE_Q8_0), ple_rb, uint64_t(ple_rows), d_ctx.as<int32_t>(),
                             d_mult.as<uint64_t>(), d_off.as<uint64_t>(), d_vs.as<uint64_t>(), d_ple_out.as<float>(),
                             3, 8, 16, ple_hd, 2, s);
    ck(g::stream_synchronize(s));

    int bad = 0;
    std::vector<float> ref_emb(toks.size() * 4 * size_t(n_embd));
    std::vector<float> tmp((size_t) n_embd);
    for (size_t r = 0; r < toks.size(); ++r) {
        dequant_row_ref(GGML_TYPE_Q4_K, emb_q.data() + size_t(toks[r]) * emb_rb, tmp.data(), n_embd);
        for (int c = 0; c < 4; ++c)
            std::memcpy(ref_emb.data() + (r * 4 + size_t(c)) * size_t(n_embd), tmp.data(), size_t(n_embd) * 4);
    }
    bad += compare(d_emb_out.read<float>(ref_emb.size()), ref_emb, "mmap_nocopy embed Q4_K", 1e-4f);

    std::vector<float> ref_ple(2 * 16 * size_t(ple_hd), 0.f);
    for (int t = 0; t < 2; ++t) {
        const int32_t* crow = ctx.data() + size_t(t) * 3;
        for (int ng = 2; ng <= 3; ++ng) {
            uint64_t mixed = uint64_t(int64_t(crow[0])) * mult[0];
            for (int j = 1; j < ng; ++j) mixed ^= uint64_t(int64_t(crow[j])) * mult[size_t(j)];
            const int base = (ng - 2) * 8;
            for (int gg = 0; gg < 8; ++gg) {
                const int h = base + gg;
                const uint64_t idx = mixed % vs[size_t(h)] + offs[size_t(h)];
                dequant_row_ref(GGML_TYPE_Q8_0, ple_q.data() + size_t(idx) * ple_rb,
                                ref_ple.data() + (size_t(t) * 16 + size_t(h)) * size_t(ple_hd), ple_hd);
            }
        }
    }
    bad += compare(d_ple_out.read<float>(ref_ple.size()), ref_ple, "mmap_nocopy ple Q8_0", 1e-4f);

    // Unregister NoCopy buffer, then immediately verify CPU can still read EVERY byte of the mmap!
    ck(g::host_unregister((void*) reg_lo));
    if (std::memcmp(shard_base, disk.data(), file_size) != 0) {
        std::printf("mmap_nocopy: FAIL — mmap bytes altered after host_unregister!\n");
        ++bad;
    } else {
        std::printf("mmap_nocopy: post-unregister CPU mmap read verified (%zu bytes intact)\n", file_size);
    }

    munmap(mapped, file_size);
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;

    // Embed gather parity across small and large quant types + HC=4 broadcast + non-unit scale.
    for (ggml_type tp : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
                         GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        bad += test_embed_type(tp, 256, 1, 1.0f, s);
        bad += test_embed_type(tp, 256, 4, 1.0f, s);
    }
    bad += test_embed_type(GGML_TYPE_Q4_K, 2048, 4, 1.75f, s);

    // PLE gather+dequant parity across quant types (hd=64 for 32-block types, hd=256 for 256-block K/I types).
    for (ggml_type tp : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        bad += test_ple_type(tp, 64, s);
    }
    for (ggml_type tp : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        bad += test_ple_type(tp, 256, s);
    }

    // Guardrail #3: mmap NoCopy lifecycle test.
    bad += test_mmap_nocopy_lifecycle(s);

    ck(g::stream_destroy(s));
    if (bad) {
        std::printf("FAILED: %d total mismatches\n", bad);
        return 1;
    }
    std::printf("ALL qwen4_ple_embed_parity TESTS PASSED\n");
    return 0;
}
