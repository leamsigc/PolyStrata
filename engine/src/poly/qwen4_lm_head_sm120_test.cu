// src/poly/qwen4_lm_head_sm120_test.cu - 0-ULP exact argmax parity + benchmark for opt-in
// STRATA_POLY_LM_HEAD_SM120=1 4-bit bit-plane LM head (Q8_0, Q4_K, Q5_K, Q6_K) against native_mmvq + likeliest_rows.
//
// Usage:
//   poly_qwen4_lm_head_sm120_test          (parity + CUDA Graph replay; exit 0 pass, 77 skip on <sm_80 / no GPU)
//   poly_qwen4_lm_head_sm120_test --bench  (also runs 248,320 x 2,048 A/B microbenchmark for T=1,4,8,16)
#include "qwen4_lm_head_sm120.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

size_t row_bytes_for_type(int ggml_type, int n_in) {
    switch (ggml_type) {
        case 8:  return (size_t) (n_in / 32) * 34u;
        case 12: return (size_t) (n_in / 256) * 144u;
        case 13: return (size_t) (n_in / 256) * 176u;
        case 14: return (size_t) (n_in / 256) * 210u;
        default: return 0;
    }
}

const char* type_name(int ggml_type) {
    switch (ggml_type) {
        case 8:  return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        default: return "?";
    }
}

// Fill realistic random valid GGUF blocks for Q8_0 / Q4_K / Q5_K / Q6_K (all finite FP16 scales, realistic magnitudes).
void fill_random_weights(int ggml_type, int n_in, int n_out, std::vector<uint8_t>& out, std::mt19937& rng) {
    const size_t rb = row_bytes_for_type(ggml_type, n_in);
    out.assign((size_t) n_out * rb, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sbyte_d(-120, 120);
    std::uniform_int_distribution<int> sc_d(-32, 32);
    std::uniform_real_distribution<float> scale_d(0.0005f, 0.015f);

    if (ggml_type == 8) {
        const int nb32 = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb32; ++b) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) b * 34u;
                const uint16_t d = f32_to_f16_bits(scale_d(rng));
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) sbyte_d(rng);
            }
        }
    } else if (ggml_type == 12 || ggml_type == 13) {
        const int nsb = n_in / 256;
        const size_t bbytes = (ggml_type == 13) ? 176u : 144u;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) sb * bbytes;
                const uint16_t d = f32_to_f16_bits(scale_d(rng));
                const uint16_t m = f32_to_f16_bits(scale_d(rng));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &m, 2);
                for (size_t k = 4; k < bbytes; ++k) blk[k] = (uint8_t) byte_d(rng);
            }
        }
    } else if (ggml_type == 14) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) sb * 210u;
                for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte_d(rng);
                for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) sc_d(rng);
                const uint16_t d = f32_to_f16_bits(scale_d(rng) * 0.25f);
                std::memcpy(blk + 208, &d, 2);
            }
        }
    }
}

void run_parity_case(int ggml_type, int n_in, int n_out, cudaStream_t st, std::mt19937& rng, bool test_graph) {
    std::vector<uint8_t> h_w;
    fill_random_weights(ggml_type, n_in, n_out, h_w, rng);

    // Duplicate one winning-candidate row verbatim at a higher index to verify lowest-index tie-breaking too.
    const size_t rb = row_bytes_for_type(ggml_type, n_in);
    if (n_out > 73) {
        std::memcpy(h_w.data() + (size_t) 73 * rb, h_w.data() + (size_t) 17 * rb, rb);
    }

    void* d_w = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "malloc d_w");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "h2d d_w");

    const size_t est = q4_lm_head_sm120_estimate_bytes(ggml_type, n_in, n_out);
    Q4BitplaneHead* head = q4_lm_head_sm120_create(ggml_type, d_w, n_in, n_out);
    if (!head) {
        std::fprintf(stderr, "FAIL: q4_lm_head_sm120_create returned nullptr for %s %dx%d\n",
                     type_name(ggml_type), n_out, n_in);
        std::exit(1);
    }
    if (q4_lm_head_sm120_bytes(head) != est) {
        std::fprintf(stderr, "FAIL: estimate_bytes=%zu != actual=%zu for %s %dx%d\n",
                     est, q4_lm_head_sm120_bytes(head), type_name(ggml_type), n_out, n_in);
        std::exit(1);
    }

    constexpr int kMaxT = 16;
    const size_t xq_bytes = (size_t) kMaxT * strata::kernels::native_q8_1_bytes(n_in);
    float* d_x = nullptr;
    void* d_xq = nullptr;
    float* d_logits = nullptr;
    Likeliest* d_ref_picks = nullptr;
    Likeliest* d_bp_picks = nullptr;
    int32_t* d_bp_toks = nullptr;
    ck(cudaMalloc(&d_x, (size_t) kMaxT * (size_t) n_in * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc d_xq");
    ck(cudaMalloc(&d_logits, (size_t) kMaxT * (size_t) n_out * sizeof(float)), "malloc d_logits");
    ck(cudaMalloc(&d_ref_picks, kMaxT * sizeof(Likeliest)), "malloc d_ref_picks");
    ck(cudaMalloc(&d_bp_picks, kMaxT * sizeof(Likeliest)), "malloc d_bp_picks");
    ck(cudaMalloc(&d_bp_toks, kMaxT * sizeof(int32_t)), "malloc d_bp_toks");

    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::vector<float> h_x((size_t) kMaxT * (size_t) n_in);
    for (float& v : h_x) v = xdist(rng);
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_x");

    const int Ts[] = {1, 4, 8, 16};
    for (int T : Ts) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, T, st);
        strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, st);
        ck(cudaGetLastError(), "native_mmvq");
        likeliest_rows(d_logits, n_out, T, d_ref_picks, st);

        if (!q4_lm_head_sm120_argmax(head, d_xq, T, d_bp_toks, st) ||
            !q4_lm_head_sm120_pick_likeliest(head, d_xq, T, d_bp_picks, st)) {
            std::fprintf(stderr, "FAIL: bitplane launch failed for %s %dx%d T=%d\n",
                         type_name(ggml_type), n_out, n_in, T);
            std::exit(1);
        }

        std::vector<Likeliest> h_ref(T), h_bp(T);
        std::vector<int32_t> h_tok(T);
        std::vector<float> h_lg((size_t) T * (size_t) n_out);
        ck(cudaMemcpyAsync(h_ref.data(), d_ref_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "d2h ref");
        ck(cudaMemcpyAsync(h_bp.data(), d_bp_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "d2h bp");
        ck(cudaMemcpyAsync(h_tok.data(), d_bp_toks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, st), "d2h tok");
        ck(cudaMemcpyAsync(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h lg");
        ck(cudaStreamSynchronize(st), "sync parity");

        for (int t = 0; t < T; ++t) {
            if (h_tok[t] != h_bp[t].token || h_bp[t].prob != 1.0f) {
                std::fprintf(stderr, "FAIL: argmax vs pick_likeliest mismatch for %s %dx%d T=%d t=%d: tok=%d pick=%d prob=%.3f\n",
                             type_name(ggml_type), n_out, n_in, T, t, h_tok[t], h_bp[t].token, h_bp[t].prob);
                std::exit(1);
            }
            if (h_bp[t].token != h_ref[t].token) {
                const float l_ref = h_lg[(size_t) t * n_out + h_ref[t].token];
                const float l_bp = h_lg[(size_t) t * n_out + h_bp[t].token];
                std::fprintf(stderr, "FAIL: %s %dx%d T=%d t=%d ref=%d (%.7f) != bp=%d (%.7f), diff=%.3e\n",
                             type_name(ggml_type), n_out, n_in, T, t,
                             h_ref[t].token, l_ref, h_bp[t].token, l_bp, std::fabs(l_ref - l_bp));
                std::exit(1);
            }
        }
    }

    if (test_graph) {
        // Verify CUDA Graph capture + replay produces identical argmax as eager run (Engine::eval tail_picks_ path).
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        ck(cudaStreamSynchronize(st), "pre-graph sync");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
#if defined(STRATA_USE_HIP)
        ck(cudaStreamBeginCapture(st, hipStreamCaptureModeGlobal), "begin capture");
#else
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin capture");
#endif
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        if (!q4_lm_head_sm120_pick_likeliest(head, d_xq, 1, d_bp_picks, st)) {
            std::fprintf(stderr, "FAIL: bitplane graph capture returned false\n");
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate graph");
        ck(cudaGraphDestroy(g), "destroy graph");

        // Re-seed with fresh vector and replay captured graph
        for (int i = 0; i < n_in; ++i) h_x[i] = xdist(rng);
        ck(cudaMemcpyAsync(d_x, h_x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice, st), "graph h2d x");
        ck(cudaGraphLaunch(ge, st), "graph launch");
        Likeliest got{};
        ck(cudaMemcpyAsync(&got, d_bp_picks, sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "graph d2h");
        // Reference
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, 1, st);
        likeliest_rows(d_logits, n_out, 1, d_ref_picks, st);
        Likeliest ref{};
        ck(cudaMemcpyAsync(&ref, d_ref_picks, sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "graph ref d2h");
        ck(cudaStreamSynchronize(st), "graph sync");
        ck(cudaGraphExecDestroy(ge), "destroy graph exec");
        if (got.token != ref.token) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay mismatch for %s: got=%d ref=%d\n",
                         type_name(ggml_type), got.token, ref.token);
            std::exit(1);
        }
    }

    q4_lm_head_sm120_destroy(head);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_logits); cudaFree(d_ref_picks); cudaFree(d_bp_picks); cudaFree(d_bp_toks);
    std::printf("PASS bitplane_lm_head %s %dx%d (T=1,4,8,16%s, exact 0-ULP argmax)\n",
                type_name(ggml_type), n_out, n_in, test_graph ? " + CUDA Graph" : "");
}

void run_bench(int ggml_type, int n_in, int n_out, cudaStream_t st, std::mt19937& rng) {
    std::vector<uint8_t> h_w;
    fill_random_weights(ggml_type, n_in, n_out, h_w, rng);
    void* d_w = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "bench d_w");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "bench h2d w");

    Q4BitplaneHead* head = q4_lm_head_sm120_create(ggml_type, d_w, n_in, n_out);
    if (!head) {
        std::fprintf(stderr, "bench skip: could not create bitplane head for %s %dx%d\n",
                     type_name(ggml_type), n_out, n_in);
        cudaFree(d_w);
        return;
    }

    constexpr int kMaxT = 16;
    float* d_x = nullptr;
    void* d_xq = nullptr;
    float* d_logits = nullptr;
    Likeliest* d_picks = nullptr;
    ck(cudaMalloc(&d_x, (size_t) kMaxT * (size_t) n_in * sizeof(float)), "bench d_x");
    ck(cudaMalloc(&d_xq, (size_t) kMaxT * strata::kernels::native_q8_1_bytes(n_in)), "bench d_xq");
    ck(cudaMalloc(&d_logits, (size_t) kMaxT * (size_t) n_out * sizeof(float)), "bench d_logits");
    ck(cudaMalloc(&d_picks, kMaxT * sizeof(Likeliest)), "bench d_picks");

    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::vector<float> h_x((size_t) kMaxT * (size_t) n_in);
    for (float& v : h_x) v = xdist(rng);
    // Correlate each token's hidden state with a distinct winning row (realistic LLM top-1 margin ~15-20 sigma
    // above bulk vocab so Stage 1 pruning reflects real LM-head workloads instead of isotropic white noise).
    const size_t rb = row_bytes_for_type(ggml_type, n_in);
    for (int t = 0; t < kMaxT; ++t) {
        const int win = (int) (((uint32_t) (t * 15137 + 4219)) % (uint32_t) n_out);
        const uint8_t* rptr = h_w.data() + (size_t) win * rb;
        float* xt = h_x.data() + (size_t) t * (size_t) n_in;
        if (ggml_type == 8) {
            const int nb32 = n_in / 32;
            for (int b = 0; b < nb32; ++b) {
                const uint8_t* blk = rptr + (size_t) b * 34u;
                for (int j = 0; j < 32; ++j) {
                    const float w = (float) (int8_t) blk[2 + j] / 127.0f;
                    xt[b * 32 + j] = 0.5f * xt[b * 32 + j] + 1.2f * w;
                }
            }
        } else if (ggml_type == 14) {
            const int nsb = n_in / 256;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = rptr + (size_t) sb * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* qlh = ql + 64 * half;
                    const uint8_t* qhh = qh + 32 * half;
                    const int8_t* sch = sc + 8 * half;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                        const int base = sb * 256 + half * 128;
                        xt[base + l +  0] = 0.5f * xt[base + l +  0] + 1.2f * ((float) (sch[is + 0] * q1) / 1024.0f);
                        xt[base + l + 32] = 0.5f * xt[base + l + 32] + 1.2f * ((float) (sch[is + 2] * q2) / 1024.0f);
                        xt[base + l + 64] = 0.5f * xt[base + l + 64] + 1.2f * ((float) (sch[is + 4] * q3) / 1024.0f);
                        xt[base + l + 96] = 0.5f * xt[base + l + 96] + 1.2f * ((float) (sch[is + 6] * q4) / 1024.0f);
                    }
                }
            }
        } else if (ggml_type == 12 || ggml_type == 13) {
            const int nsb = n_in / 256;
            const size_t bbytes = (ggml_type == 13) ? 176u : 144u;
            const size_t qoff = (ggml_type == 13) ? 48u : 16u;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = rptr + (size_t) sb * bbytes;
                const uint8_t* qs = blk + qoff;
                for (int pair = 0; pair < 4; ++pair) {
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t b = qs[pair * 32 + j];
                        const float w0 = ((float) (b & 0xF) - 7.5f) / 7.5f;
                        const float w1 = ((float) (b >> 4) - 7.5f) / 7.5f;
                        const int base = sb * 256 + pair * 64;
                        xt[base + j]      = 0.5f * xt[base + j]      + 1.2f * w0;
                        xt[base + 32 + j] = 0.5f * xt[base + 32 + j] + 1.2f * w1;
                    }
                }
            }
        }
    }
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d x");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    std::printf("\nBENCH %s [%d x %d] (raw=%.1f MiB, bitplane=%.1f MiB):\n",
                type_name(ggml_type), n_out, n_in,
                h_w.size() / 1048576.0, q4_lm_head_sm120_bytes(head) / 1048576.0);
    const int Ts[] = {1, 4, 8, 16};
    for (int T : Ts) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, T, st);
        // Warmup + verify parity on the full 248K shape too!
        strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, st);
        likeliest_rows(d_logits, n_out, T, d_picks, st);
        std::vector<Likeliest> h_ref(T), h_bp(T);
        ck(cudaMemcpyAsync(h_ref.data(), d_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "bench ref");
        q4_lm_head_sm120_pick_likeliest(head, d_xq, T, d_picks, st);
        ck(cudaMemcpyAsync(h_bp.data(), d_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "bench bp");
        ck(cudaStreamSynchronize(st), "bench parity sync");
        for (int t = 0; t < T; ++t) {
            if (h_ref[t].token != h_bp[t].token) {
                std::fprintf(stderr, "FAIL bench parity %s %dx%d T=%d t=%d ref=%d bp=%d\n",
                             type_name(ggml_type), n_out, n_in, T, t, h_ref[t].token, h_bp[t].token);
                std::exit(1);
            }
        }

        constexpr int kWarm = 5, kIters = 25;
        for (int i = 0; i < kWarm; ++i) {
            strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, st);
            likeliest_rows(d_logits, n_out, T, d_picks, st);
        }
        ck(cudaEventRecord(ev0, st), "rec ref0");
        for (int i = 0; i < kIters; ++i) {
            strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, st);
            likeliest_rows(d_logits, n_out, T, d_picks, st);
        }
        ck(cudaEventRecord(ev1, st), "rec ref1");
        ck(cudaEventSynchronize(ev1), "sync ref");
        float ms_ref = 0.0f;
        ck(cudaEventElapsedTime(&ms_ref, ev0, ev1), "elapsed ref");

        for (int i = 0; i < kWarm; ++i) {
            q4_lm_head_sm120_pick_likeliest(head, d_xq, T, d_picks, st);
        }
        ck(cudaEventRecord(ev0, st), "rec bp0");
        for (int i = 0; i < kIters; ++i) {
            q4_lm_head_sm120_pick_likeliest(head, d_xq, T, d_picks, st);
        }
        ck(cudaEventRecord(ev1, st), "rec bp1");
        ck(cudaEventSynchronize(ev1), "sync bp");
        float ms_bp = 0.0f;
        ck(cudaEventElapsedTime(&ms_bp, ev0, ev1), "elapsed bp");

        const float avg_ref = ms_ref / kIters;
        const float avg_bp = ms_bp / kIters;
        std::printf("  T=%2d: native_mmvq+likeliest = %.3f ms, bitplane = %.3f ms, speedup = %.2fx (0-ULP exact)\n",
                    T, avg_ref, avg_bp, avg_ref / avg_bp);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    q4_lm_head_sm120_destroy(head);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_logits); cudaFree(d_picks);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    if (!q4_lm_head_sm120_supported()) {
        std::printf("SKIP poly_qwen4_lm_head_sm120_test: device < sm_80\n");
        return 77;
    }

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261207);

    const int types[] = {8, 12, 13, 14};
    for (int t : types) {
        run_parity_case(t, 2048, 4096, st, rng, /*test_graph=*/(t == 14 || t == 8));
        run_parity_case(t, 2048, 1003, st, rng, /*test_graph=*/false);   // non-multiple of 64 (n_tiles % 4 != 0)
    }

    if (do_bench) {
        run_bench(14, 2048, 248320, st, rng);   // Q6_K Qwen4-35B vocab
        run_bench(8,  2048, 248320, st, rng);   // Q8_0 Qwen4-35B vocab
        run_bench(12, 2048, 248320, st, rng);   // Q4_K Qwen4-35B vocab
    }

    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("ALL poly_qwen4_lm_head_sm120_test checks PASSED\n");
    return 0;
}
