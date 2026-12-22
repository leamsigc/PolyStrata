// src/poly/multi_seg_batch_test.cu - Exhaustive unit & CUDA Graph parity tests for W2-C Deliverable 1:
// Multi-Segment Single-Launch Concurrent Batch Windows (QsaSegSlot, ALL 4 KV formats: fp16, q8_0, q4_0, nvfp4)
// + fused multi-sequence GDN decode (q4_gdn_decode_fused_seqs).
//
// Verifies:
//  1) Bit-exact KV scatter store parity (`q4_kv_store_seg` vs per-slot `store_f16_at`/`store_q8_at`/
//     `store_q4_at`+`dequant_q4_to_q8`/`q4_kv_store_nvfp4_at`) for all 4 KV formats.
//  2) Bit-exact QSA indexer pool/score/top-k parity (`q4_idx_store_pool_seg`, `q4_qsa_score_seg`, `q4_qsa_topk_seg`)
//     across mixed dense + sparse heterogeneous slots (pos = 64, 512, 2048, 8192).
//  3) Multi-segment single-launch attention parity (`q4_seg_attend` <= 1e-5 max abs diff vs per-slot reference)
//     across ALL 4 KV formats, heterogeneous lengths (64, 512, 2048, 8192), n_slots = {1, 2, 4, 8, 16},
//     and mixed 1..4 tokens/slot windows, both unfused and with fused sigmoid gate + Q8_1 quantization.
//  4) CUDA Graph == eager non-graph BIT-EXACT parity (0 bytes diff) across all 4 KV formats, including
//     runtime `at_` advancement without re-capturing the graph (and Blackwell sm_120 >32 KiB SMEM warmup).
//  5) Fused multi-sequence GDN decode (`q4_gdn_decode_fused_seqs`) parity vs per-slot `q4_gdn_decode_fused`
//     including mixed 1- and 2-row segments with recurrent state snapshots.
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

#define CK(call)                                                                                           \
    do {                                                                                                   \
        cudaError_t _e = (call);                                                                           \
        if (_e != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
    void reset() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        count = 0;
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) {
            CK(cudaMalloc(&ptr, n * sizeof(T)));
            CK(cudaMemset(ptr, 0, n * sizeof(T)));
            CK(cudaStreamSynchronize(0));
            count = n;
        }
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) {
            CK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(0));
        }
    }
    std::vector<T> download(size_t n) const {
        std::vector<T> out(n);
        if (n > 0) CK(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

const char* kv_mode_name(int mode) {
    switch (mode) {
    case kQsaSegFp16:  return "fp16";
    case kQsaSegQ8_0:  return "q8_0";
    case kQsaSegNvfp4: return "nvfp4";
    case kQsaSegQ4_0:  return "q4_0";
    default:           return "unknown";
    }
}

struct SlotPools {
    DevBuf<uint16_t> k_f16, v_f16;
    DevBuf<int8_t>   k_q8, v_q8;
    DevBuf<uint16_t> k_sc, v_sc;
    DevBuf<block_q4_0> k_q4, v_q4;
    DevBuf<uint8_t>  k_nv4, v_nv4;
    DevBuf<float>    idx_pool;
    DevBuf<float>    idx_raw_ring;
};

struct RowSpec {
    int slot;
    long long pos;
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || std::isinf(a[i]) || std::isinf(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// Reference sigmoid matching gate_fast / q4_mul_sigmoid_q8_1 within 1e-6.
void host_apply_sigmoid_gate(std::vector<float>& out, const std::vector<float>& qg, int rows, int n_head, int hd) {
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const size_t ob = ((size_t) r * n_head + h) * hd;
            const size_t gb = ((size_t) r * n_head + h) * (2 * hd) + hd;
            for (int d = 0; d < hd; ++d) {
                const float g = qg[gb + d];
                out[ob + d] *= 1.0f / (1.0f + std::exp(-g));
            }
        }
    }
}

void run_kv_and_attn_case(cudaStream_t st, int kv_mode, int n_slots, const std::vector<long long>& slot_pos,
                          const std::vector<int>& slot_win, bool sparse_case, bool test_graph,
                          int n_head, int n_kv, int hd, int idx_heads, int idx_dim, int idx_block, int top_blocks,
                          bool use_tc = false) {
    const int kv_dim = n_kv * hd;
    const int nb_kv = kv_dim / 32;
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
    const float scale = 1.0f / std::sqrt((float) hd);

    std::vector<RowSpec> rows;
    long long max_len = 0;
    for (int s = 0; s < n_slots; ++s) {
        for (int w = 0; w < slot_win[(size_t) s]; ++w) {
            rows.push_back({s, slot_pos[(size_t) s] + w});
            max_len = std::max(max_len, slot_pos[(size_t) s] + w + 1);
        }
    }
    const int n_rows = (int) rows.size();
    const int cap_cells = (int) max_len + 8;
    const int max_blocks = (cap_cells + idx_block - 1) / idx_block;
    const int sel_cap = top_blocks * idx_block + idx_block;

    std::mt19937 rng(1337u + (unsigned) kv_mode * 100u + (unsigned) n_slots * 13u + (sparse_case ? 7u : 0u));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // Allocate two identical sets of per-slot KV pools: `ref_pools` (filled via stock per-slot kernels)
    // and `seg_pools` (filled via single-launch `q4_kv_store_seg`).
    std::vector<SlotPools> ref_pools((size_t) n_slots);
    std::vector<SlotPools> seg_pools((size_t) n_slots);
    std::vector<QsaSegSlot> h_seg_slots((size_t) n_slots);

    // Populate prefix history [0, slot_pos[s]) in BOTH ref_pools and seg_pools identically via stock store kernels.
    DevBuf<float> d_hist_k, d_hist_v;
    for (int s = 0; s < n_slots; ++s) {
        const int plen = (int) slot_pos[(size_t) s];
        const int s_cap = plen + slot_win[(size_t) s] + 8;
        auto init_one = [&](SlotPools& p) {
            if (kv_mode == kQsaSegFp16) {
                p.k_f16.alloc((size_t) s_cap * kv_dim);
                p.v_f16.alloc((size_t) s_cap * kv_dim);
            } else if (kv_mode == kQsaSegQ8_0) {
                p.k_q8.alloc((size_t) s_cap * kv_dim);
                p.v_q8.alloc((size_t) s_cap * kv_dim);
                p.k_sc.alloc((size_t) s_cap * nb_kv);
                p.v_sc.alloc((size_t) s_cap * nb_kv);
            } else if (kv_mode == kQsaSegQ4_0) {
                p.k_q4.alloc((size_t) s_cap * nb_kv);
                p.v_q4.alloc((size_t) s_cap * nb_kv);
                p.k_q8.alloc((size_t) s_cap * kv_dim);
                p.v_q8.alloc((size_t) s_cap * kv_dim);
                p.k_sc.alloc((size_t) s_cap * nb_kv);
                p.v_sc.alloc((size_t) s_cap * nb_kv);
            } else {
                p.k_nv4.alloc((size_t) s_cap * nv4_row_b);
                p.v_nv4.alloc((size_t) s_cap * nv4_row_b);
            }
            if (sparse_case) {
                const int s_blks = (s_cap + idx_block - 1) / idx_block;
                p.idx_pool.alloc((size_t) s_blks * idx_dim);
                p.idx_raw_ring.alloc((size_t) 32 * idx_dim);
            }
        };
        init_one(ref_pools[(size_t) s]);
        init_one(seg_pools[(size_t) s]);

        if (plen > 0) {
            std::vector<float> hk((size_t) plen * kv_dim), hv((size_t) plen * kv_dim);
            for (float& x : hk) x = dist(rng);
            for (float& x : hv) x = dist(rng);
            d_hist_k.upload(hk);
            d_hist_v.upload(hv);
            auto fill_hist = [&](SlotPools& p) {
                if (kv_mode == kQsaSegFp16) {
                    store_f16(d_hist_k.ptr, p.k_f16.ptr, kv_dim, 0, plen, st);
                    store_f16(d_hist_v.ptr, p.v_f16.ptr, kv_dim, 0, plen, st);
                } else if (kv_mode == kQsaSegQ8_0) {
                    store_q8(d_hist_k.ptr, p.k_q8.ptr, p.k_sc.ptr, kv_dim, 0, plen, st, 0);
                    store_q8(d_hist_v.ptr, p.v_q8.ptr, p.v_sc.ptr, kv_dim, 0, plen, st, 0);
                } else if (kv_mode == kQsaSegQ4_0) {
                    store_q4(d_hist_k.ptr, p.k_q4.ptr, kv_dim, 0, plen, st);
                    store_q4(d_hist_v.ptr, p.v_q4.ptr, kv_dim, 0, plen, st);
                    dequant_q4_to_q8(p.k_q4.ptr, p.k_q8.ptr, p.k_sc.ptr, kv_dim, plen, st);
                    dequant_q4_to_q8(p.v_q4.ptr, p.v_q8.ptr, p.v_sc.ptr, kv_dim, plen, st);
                } else {
                    q4_kv_store_nvfp4(d_hist_k.ptr, d_hist_v.ptr, p.k_nv4.ptr, p.v_nv4.ptr, n_kv, hd, 0, plen, st, 0);
                }
            };
            fill_hist(ref_pools[(size_t) s]);
            fill_hist(seg_pools[(size_t) s]);
            CK(cudaStreamSynchronize(st));
        }

        if (sparse_case) {
            const int s_blks = (plen + slot_win[(size_t) s] + idx_block - 1) / idx_block;
            std::vector<float> hpool((size_t) s_blks * idx_dim);
            for (float& x : hpool) x = dist(rng);
            ref_pools[(size_t) s].idx_pool.upload(hpool);
            seg_pools[(size_t) s].idx_pool.upload(hpool);
            std::vector<float> hring((size_t) 32 * idx_dim);
            for (float& x : hring) x = dist(rng);
            ref_pools[(size_t) s].idx_raw_ring.upload(hring);
            seg_pools[(size_t) s].idx_raw_ring.upload(hring);
        }

        QsaSegSlot& sl = h_seg_slots[(size_t) s];
        const SlotPools& sp = seg_pools[(size_t) s];
        if (kv_mode == kQsaSegFp16) {
            sl.k_primary = sp.k_f16.ptr;
            sl.v_primary = sp.v_f16.ptr;
        } else if (kv_mode == kQsaSegQ8_0) {
            sl.k_primary = sp.k_q8.ptr;
            sl.v_primary = sp.v_q8.ptr;
            sl.k_aux = sp.k_sc.ptr;
            sl.v_aux = sp.v_sc.ptr;
        } else if (kv_mode == kQsaSegQ4_0) {
            sl.k_primary = sp.k_q4.ptr;
            sl.v_primary = sp.v_q4.ptr;
            sl.k_aux = sp.k_sc.ptr;
            sl.v_aux = sp.v_sc.ptr;
            sl.k_q8_shadow = sp.k_q8.ptr;
            sl.v_q8_shadow = sp.v_q8.ptr;
        } else {
            sl.k_primary = sp.k_nv4.ptr;
            sl.v_primary = sp.v_nv4.ptr;
        }
        sl.idx_pool = sp.idx_pool.ptr;
        sl.idx_raw_ring = sp.idx_raw_ring.ptr;
    }

    DevBuf<QsaSegSlot> d_slots((size_t) n_slots);
    d_slots.upload(h_seg_slots);

    // Prepare batch query, new K, new V, QG gate, idx_q, idx_kraw, and device `at` pairs {pos, turn}.
    std::vector<float> h_q((size_t) n_rows * n_head * hd);
    std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
    std::vector<float> h_k((size_t) n_rows * kv_dim);
    std::vector<float> h_v((size_t) n_rows * kv_dim);
    std::vector<float> h_idx_q((size_t) n_rows * idx_heads * idx_dim);
    std::vector<float> h_idx_kraw((size_t) n_rows * idx_dim);
    std::vector<float> h_idx_knorm((size_t) idx_dim, 1.0f);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_qg) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_idx_q) x = dist(rng);
    for (float& x : h_idx_kraw) x = dist(rng);

    std::vector<long long> h_at((size_t) 2 * n_rows);
    QsaSegRowMap row_map{};
    for (int r = 0; r < n_rows; ++r) {
        row_map.slot[r] = (uint8_t) rows[(size_t) r].slot;
        h_at[(size_t) (2 * r)] = rows[(size_t) r].pos;
        h_at[(size_t) (2 * r + 1)] = rows[(size_t) r].pos;
    }

    DevBuf<float> d_q, d_qg, d_k, d_v, d_idx_q, d_idx_kraw, d_idx_knorm;
    d_q.upload(h_q);
    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_idx_q.upload(h_idx_q);
    d_idx_kraw.upload(h_idx_kraw);
    d_idx_knorm.upload(h_idx_knorm);
    DevBuf<long long> d_at;
    d_at.upload(h_at);

    const size_t part_floats = std::max<size_t>(
        (size_t) n_rows * (size_t) max_blocks,
        (size_t) std::max(n_rows, 16) * (size_t) n_head * (size_t) ((cap_cells + 63) / 64) * (size_t) (hd + 2));
    DevBuf<float> d_scratch(part_floats);
    DevBuf<float> d_out_ref((size_t) n_rows * n_head * hd);
    DevBuf<float> d_out_seg((size_t) n_rows * n_head * hd);
    DevBuf<float> d_out_seg_gated((size_t) n_rows * n_head * hd);
    const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
    DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_seg(q8_bytes);
    DevBuf<int32_t> d_sel_ids_ref((size_t) n_rows * sel_cap), d_sel_ids_seg((size_t) n_rows * sel_cap);
    DevBuf<int32_t> d_sel_cnt_ref((size_t) n_rows), d_sel_cnt_seg((size_t) n_rows);

    // 1. Run STOCK per-slot loop into `ref_pools` and `d_out_ref`.
    int row_i = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int m = slot_win[(size_t) s];
        const long long p0 = slot_pos[(size_t) s];
        const long long* ai = d_at.ptr + 2 * row_i;
        SlotPools& rp = ref_pools[(size_t) s];

        if (sparse_case) {
            q4_idx_store_pool(d_idx_kraw.ptr + (size_t) row_i * idx_dim, d_idx_knorm.ptr,
                              rp.idx_raw_ring.ptr, rp.idx_pool.ptr, idx_dim, idx_block, 64, 0.99f, 1,
                              0, 0, m, 1e-6f, st, ai, nullptr);
        }

        const float* ks = d_k.ptr + (size_t) row_i * kv_dim;
        const float* vs = d_v.ptr + (size_t) row_i * kv_dim;
        Kvq8 kq{}, vq{};
        if (kv_mode == kQsaSegFp16) {
            store_f16_at(ks, rp.k_f16.ptr, kv_dim, ai, m, 0, st);
            store_f16_at(vs, rp.v_f16.ptr, kv_dim, ai, m, 0, st);
        } else if (kv_mode == kQsaSegQ8_0) {
            store_q8_at(ks, rp.k_q8.ptr, rp.k_sc.ptr, kv_dim, ai, m, 0, st, 0);
            store_q8_at(vs, rp.v_q8.ptr, rp.v_sc.ptr, kv_dim, ai, m, 0, st, 0);
            kq = {rp.k_q8.ptr, rp.k_sc.ptr, 0};
            vq = {rp.v_q8.ptr, rp.v_sc.ptr, 0};
        } else if (kv_mode == kQsaSegQ4_0) {
            store_q4_at(ks, rp.k_q4.ptr, kv_dim, ai, m, 0, st);
            store_q4_at(vs, rp.v_q4.ptr, kv_dim, ai, m, 0, st);
            dequant_q4_to_q8(rp.k_q4.ptr, rp.k_q8.ptr, rp.k_sc.ptr, kv_dim, m, st, ai);
            dequant_q4_to_q8(rp.v_q4.ptr, rp.v_q8.ptr, rp.v_sc.ptr, kv_dim, m, st, ai);
            kq = {rp.k_q8.ptr, rp.k_sc.ptr, 0};
            vq = {rp.v_q8.ptr, rp.v_sc.ptr, 0};
        } else {
            q4_kv_store_nvfp4_at(ks, vs, rp.k_nv4.ptr, rp.v_nv4.ptr, n_kv, hd, ai, m, 0, st);
        }

        const float* qi = d_q.ptr + (size_t) row_i * n_head * hd;
        float* oi = d_out_ref.ptr + (size_t) row_i * n_head * hd;
        const int sized = (int) (p0 + m);
        if (sparse_case) {
            const int mb = std::max(1, (sized + idx_block - 1) / idx_block);
            q4_qsa_score(d_idx_q.ptr + (size_t) row_i * idx_heads * idx_dim, rp.idx_pool.ptr, d_scratch.ptr,
                         mb, mb, idx_heads, idx_dim, idx_block, p0, m, st, ai);
            q4_qsa_topk(d_scratch.ptr, mb, d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap,
                        d_sel_cnt_ref.ptr + row_i, top_blocks, idx_block, p0, m, st, ai);
            // Match ref precision to `use_tc`: exact FP32 (v3=0, nvfp4_tc=false) vs FP16 TC verify_attn (v3=1).
            q4_qsa_v3_override(use_tc ? 1 : 0);
            q4_qsa_attend_nvfp4_tc(use_tc);
            if (kv_mode == kQsaSegNvfp4) {
                q4_qsa_attend_nvfp4(qi, rp.k_nv4.ptr, rp.v_nv4.ptr,
                                    d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap, d_sel_cnt_ref.ptr + row_i,
                                    oi, d_scratch.ptr, part_floats, hd, n_head, n_kv, m, scale, 0, st);
            } else {
                q4_qsa_attend(qi, kv_mode == kQsaSegFp16 ? rp.k_f16.ptr : nullptr,
                              kv_mode == kQsaSegFp16 ? rp.v_f16.ptr : nullptr, kq, vq,
                              d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap, d_sel_cnt_ref.ptr + row_i,
                              oi, d_scratch.ptr, part_floats, hd, n_head, n_kv, m, scale, 0, st);
            }
            q4_qsa_v3_override(use_tc ? 1 : 2);
        } else if (kv_mode == kQsaSegNvfp4) {
            q4_attend_nvfp4(qi, rp.k_nv4.ptr, rp.v_nv4.ptr, p0, m, oi, d_scratch.ptr, part_floats,
                            hd, n_head, n_kv, scale, st, false, ai, sized, 0, nullptr);
        } else {
            attend(qi, kv_mode == kQsaSegFp16 ? rp.k_f16.ptr : nullptr,
                   kv_mode == kQsaSegFp16 ? rp.v_f16.ptr : nullptr, p0, m, d_scratch.ptr, m, oi,
                   hd, n_head, n_kv, scale, st, 0, 0, false, ai, sized, 0, kq, vq);
        }
        row_i += m;
    }
    q4_mul_sigmoid_q8_1(d_out_ref.ptr, d_qg.ptr, d_q8_ref.ptr, hd, n_head, n_rows, st);

    // 2. Run SINGLE-LAUNCH multi-segment path into `seg_pools` and `d_out_seg` / `d_out_seg_gated`.
    if (sparse_case) {
        q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                              idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
    }
    q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
    if (sparse_case) {
        q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                         max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
        q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                        top_blocks, idx_block, d_at.ptr, n_rows, st);
    }
    const int max_kv_cells = sparse_case ? sel_cap : (int) max_len;
    q4_qsa_v3_override(use_tc ? 1 : 2);
    const bool ok1 = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                   sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                   sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                   d_out_seg.ptr, d_scratch.ptr, part_floats,
                                   kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                   nullptr, nullptr);
    const bool ok2 = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                   sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                   sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                   d_out_seg_gated.ptr, d_scratch.ptr, part_floats,
                                   kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                   d_qg.ptr, d_q8_seg.ptr);
    CK(cudaStreamSynchronize(st));
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "FAIL: q4_seg_attend returned false for kv=%s n_slots=%d sparse=%d\n",
                     kv_mode_name(kv_mode), n_slots, (int) sparse_case);
        std::exit(1);
    }

    // Check BIT-EXACT KV store parity across every slot!
    for (int s = 0; s < n_slots; ++s) {
        const SlotPools& rp = ref_pools[(size_t) s];
        const SlotPools& sp = seg_pools[(size_t) s];
        auto check_eq = [&](const auto& a, const auto& b, const char* what) {
            if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) != 0) {
                size_t first_i = 0;
                for (; first_i < std::min(a.size(), b.size()); ++first_i) {
                    if (std::memcmp(&a[first_i], &b[first_i], sizeof(a[0])) != 0) break;
                }
                uint64_t va = 0, vb = 0;
                std::memcpy(&va, &a[first_i], std::min(sizeof(va), sizeof(a[0])));
                std::memcpy(&vb, &b[first_i], std::min(sizeof(vb), sizeof(b[0])));
                std::fprintf(stderr,
                             "FAIL: %s mismatch on kv=%s slot=%d n_slots=%d idx=%zu/%zu (ref=0x%llx seg=0x%llx)\n",
                             what, kv_mode_name(kv_mode), s, n_slots, first_i, a.size(),
                             (unsigned long long) va, (unsigned long long) vb);
                std::exit(1);
            }
        };
        if (kv_mode == kQsaSegFp16) {
            check_eq(rp.k_f16.download(rp.k_f16.count), sp.k_f16.download(sp.k_f16.count), "k_f16");
            check_eq(rp.v_f16.download(rp.v_f16.count), sp.v_f16.download(sp.v_f16.count), "v_f16");
        } else if (kv_mode == kQsaSegQ8_0) {
            check_eq(rp.k_q8.download(rp.k_q8.count), sp.k_q8.download(sp.k_q8.count), "k_q8");
            check_eq(rp.v_q8.download(rp.v_q8.count), sp.v_q8.download(sp.v_q8.count), "v_q8");
            check_eq(rp.k_sc.download(rp.k_sc.count), sp.k_sc.download(sp.k_sc.count), "k_sc");
            check_eq(rp.v_sc.download(rp.v_sc.count), sp.v_sc.download(sp.v_sc.count), "v_sc");
        } else if (kv_mode == kQsaSegQ4_0) {
            check_eq(rp.k_q4.download(rp.k_q4.count), sp.k_q4.download(sp.k_q4.count), "k_q4");
            check_eq(rp.v_q4.download(rp.v_q4.count), sp.v_q4.download(sp.v_q4.count), "v_q4");
            check_eq(rp.k_q8.download(rp.k_q8.count), sp.k_q8.download(sp.k_q8.count), "k_q8_shadow");
            check_eq(rp.v_q8.download(rp.v_q8.count), sp.v_q8.download(sp.v_q8.count), "v_q8_shadow");
            check_eq(rp.k_sc.download(rp.k_sc.count), sp.k_sc.download(sp.k_sc.count), "k_sc_shadow");
            check_eq(rp.v_sc.download(rp.v_sc.count), sp.v_sc.download(sp.v_sc.count), "v_sc_shadow");
        } else {
            check_eq(rp.k_nv4.download(rp.k_nv4.count), sp.k_nv4.download(sp.k_nv4.count), "k_nv4");
            check_eq(rp.v_nv4.download(rp.v_nv4.count), sp.v_nv4.download(sp.v_nv4.count), "v_nv4");
        }
        if (sparse_case) {
            check_eq(rp.idx_pool.download(rp.idx_pool.count), sp.idx_pool.download(sp.idx_pool.count), "idx_pool");
            check_eq(rp.idx_raw_ring.download(rp.idx_raw_ring.count), sp.idx_raw_ring.download(sp.idx_raw_ring.count),
                     "idx_raw_ring");
        }
    }

    if (sparse_case) {
        const auto cnt_ref = d_sel_cnt_ref.download((size_t) n_rows);
        const auto cnt_seg = d_sel_cnt_seg.download((size_t) n_rows);
        const auto ids_ref = d_sel_ids_ref.download((size_t) n_rows * sel_cap);
        const auto ids_seg = d_sel_ids_seg.download((size_t) n_rows * sel_cap);
        for (int r = 0; r < n_rows; ++r) {
            if (cnt_ref[(size_t) r] != cnt_seg[(size_t) r]) {
                std::fprintf(stderr, "FAIL: sel_count mismatch row %d: ref=%d seg=%d\n",
                             r, cnt_ref[(size_t) r], cnt_seg[(size_t) r]);
                std::exit(1);
            }
            for (int j = 0; j < cnt_ref[(size_t) r]; ++j) {
                if (ids_ref[(size_t) r * sel_cap + j] != ids_seg[(size_t) r * sel_cap + j]) {
                    std::fprintf(stderr, "FAIL: sel_ids mismatch row %d idx %d: ref=%d seg=%d\n",
                                 r, j, ids_ref[(size_t) r * sel_cap + j], ids_seg[(size_t) r * sel_cap + j]);
                    std::exit(1);
                }
            }
        }
    }

    // Check attention parity (<= 1e-5 max abs diff against stock per-slot reference).
    auto out_ref = d_out_ref.download((size_t) n_rows * n_head * hd);
    const auto out_seg = d_out_seg.download((size_t) n_rows * n_head * hd);
    const float diff_raw = max_abs_diff(out_ref, out_seg);
    host_apply_sigmoid_gate(out_ref, h_qg, n_rows, n_head, hd);
    const auto out_seg_g = d_out_seg_gated.download((size_t) n_rows * n_head * hd);
    const float diff_gated = max_abs_diff(out_ref, out_seg_g);
    if (diff_raw > 1e-5f || diff_gated > 1e-5f) {
        std::fprintf(stderr, "FAIL: kv=%s n_slots=%d n_rows=%d sparse=%d diff_raw=%.3e diff_gated=%.3e\n",
                     kv_mode_name(kv_mode), n_slots, n_rows, (int) sparse_case, diff_raw, diff_gated);
        std::exit(1);
    }

    // 3. CUDA Graph == eager non-graph BIT-EXACT parity (including runtime `at_` advancement without re-capture!).
    if (test_graph) {
        DevBuf<float> d_out_g((size_t) n_rows * n_head * hd);
        DevBuf<uint8_t> d_q8_g(q8_bytes);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;

        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (sparse_case) {
            q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                                  idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
        }
        q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
        if (sparse_case) {
            q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                             max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
            q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                            top_blocks, idx_block, d_at.ptr, n_rows, st);
        }
        const bool ok_g = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                        sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                        sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                        d_out_g.ptr, d_scratch.ptr, part_floats,
                                        kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                        d_qg.ptr, d_q8_g.ptr);
        CK(cudaStreamEndCapture(st, &graph));
        if (!ok_g) {
            std::fprintf(stderr, "FAIL: graph capture q4_seg_attend returned false\n");
            std::exit(1);
        }
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1: identical positions -> must match eager `d_out_seg_gated` and `d_q8_seg` BIT-FOR-BIT!
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og1 = d_out_g.download((size_t) n_rows * n_head * hd);
        const auto q8_e = d_q8_seg.download(q8_bytes);
        const auto q8_g = d_q8_g.download(q8_bytes);
        if (std::memcmp(out_seg_g.data(), og1.data(), og1.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_e.data(), q8_g.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay 1 != eager bit-exact on kv=%s sparse=%d\n",
                         kv_mode_name(kv_mode), (int) sparse_case);
            std::exit(1);
        }

        // Replay 2: advance `at_` by +1 (still within allocated pool & max_kv_cells) without re-capturing!
        for (int r = 0; r < n_rows; ++r) {
            h_at[(size_t) (2 * r)] += 1;
            h_at[(size_t) (2 * r + 1)] += 1;
        }
        d_at.upload(h_at);
        // Eager at +1
        if (sparse_case) {
            q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                                  idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
        }
        q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
        if (sparse_case) {
            q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                             max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
            q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                            top_blocks, idx_block, d_at.ptr, n_rows, st);
        }
        (void) q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                             sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                             sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                             d_out_seg_gated.ptr, d_scratch.ptr, part_floats,
                             kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                             d_qg.ptr, d_q8_seg.ptr);
        CK(cudaStreamSynchronize(st));
        const auto oe2 = d_out_seg_gated.download((size_t) n_rows * n_head * hd);
        const auto q8_e2 = d_q8_seg.download(q8_bytes);

        // Graph replay at +1 (no re-capture!)
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og2 = d_out_g.download((size_t) n_rows * n_head * hd);
        const auto q8_g2 = d_q8_g.download(q8_bytes);
        if (std::memcmp(oe2.data(), og2.data(), og2.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_e2.data(), q8_g2.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay 2 (+1 pos) != eager bit-exact on kv=%s sparse=%d\n",
                         kv_mode_name(kv_mode), (int) sparse_case);
            std::exit(1);
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    std::printf("  PASS kv=%-5s slots=%2d rows=%2d sparse=%d tc=%d graph=%d  max_diff=%.2e gated_diff=%.2e\n",
                kv_mode_name(kv_mode), n_slots, n_rows, (int) sparse_case, (int) use_tc, (int) test_graph,
                diff_raw, diff_gated);
    q4_qsa_attend_nvfp4_tc(true);
    q4_qsa_v3_override(-1);
}

void run_gdn_seqs_test(cudaStream_t st) {
    const int s_dim = 128, k_heads = 16, v_heads = 32;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int n_segs = 8;
    const int win[n_segs] = {1, 2, 1, 2, 2, 1, 2, 1};
    int total_rows = 0;
    for (int s = 0; s < n_segs; ++s) total_rows += win[s];

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_qg((size_t) total_rows * (conv_dim + d_inner));
    std::vector<float> h_ba((size_t) total_rows * 2 * v_heads);
    std::vector<float> h_cw((size_t) conv_dim * 4);
    std::vector<float> h_dt((size_t) v_heads), h_a((size_t) v_heads), h_on((size_t) s_dim);
    for (float& x : h_qg) x = dist(rng);
    for (float& x : h_ba) x = dist(rng);
    for (float& x : h_cw) x = dist(rng);
    for (float& x : h_dt) x = dist(rng);
    for (float& x : h_a) x = -std::fabs(dist(rng)) - 0.1f;
    for (float& x : h_on) x = 1.0f + dist(rng);

    DevBuf<float> d_qg, d_ba, d_cw, d_dt, d_a, d_on;
    d_qg.upload(h_qg); d_ba.upload(h_ba); d_cw.upload(h_cw);
    d_dt.upload(h_dt); d_a.upload(h_a); d_on.upload(h_on);

    const size_t past_n = (size_t) 3 * conv_dim;
    const size_t st_n = (size_t) v_heads * s_dim * s_dim;
    std::vector<DevBuf<float>> rp((size_t) n_segs), rs((size_t) n_segs), rsp((size_t) n_segs), rss((size_t) n_segs);
    std::vector<DevBuf<float>> sp((size_t) n_segs), ss((size_t) n_segs), ssp((size_t) n_segs), sss((size_t) n_segs);
    Q4GdnSegs segs{};
    segs.n_segs = n_segs;
    int off = 0;
    for (int s = 0; s < n_segs; ++s) {
        std::vector<float> hp(past_n), hs(st_n);
        for (float& x : hp) x = dist(rng);
        for (float& x : hs) x = dist(rng);
        rp[(size_t) s].upload(hp); sp[(size_t) s].upload(hp);
        rs[(size_t) s].upload(hs); ss[(size_t) s].upload(hs);
        rsp[(size_t) s].alloc(past_n); ssp[(size_t) s].alloc(past_n);
        rss[(size_t) s].alloc(st_n);   sss[(size_t) s].alloc(st_n);
        segs.first[s] = off;
        segs.rows[s] = win[s];
        segs.past[s] = sp[(size_t) s].ptr;
        segs.state[s] = ss[(size_t) s].ptr;
        segs.snap_past[s] = win[s] == 2 ? ssp[(size_t) s].ptr : nullptr;
        segs.snap_state[s] = win[s] == 2 ? sss[(size_t) s].ptr : nullptr;
        off += win[s];
    }

    DevBuf<float> d_qkv_tmp((size_t) total_rows * conv_dim);
    DevBuf<float> d_a_tmp((size_t) total_rows * v_heads);
    DevBuf<float> d_b_tmp((size_t) total_rows * v_heads);
    DevBuf<float> d_out_ref((size_t) total_rows * d_inner), d_out_seg((size_t) total_rows * d_inner);
    const size_t q8_b = (size_t) total_rows * (d_inner / 32) * 36;
    DevBuf<uint8_t> d_q8_ref(q8_b), d_q8_seg(q8_b);

    // Reference per-slot loop
    off = 0;
    for (int s = 0; s < n_segs; ++s) {
        const int m = win[s];
        q4_gdn_decode_fused(d_qg.ptr + (size_t) off * (conv_dim + d_inner),
                            d_ba.ptr + (size_t) off * 2 * v_heads,
                            d_cw.ptr, rp[(size_t) s].ptr, d_qkv_tmp.ptr, d_a_tmp.ptr, d_b_tmp.ptr,
                            d_dt.ptr, d_a.ptr, rs[(size_t) s].ptr, d_on.ptr,
                            d_out_ref.ptr + (size_t) off * d_inner,
                            d_q8_ref.ptr + (size_t) off * (d_inner / 32) * 36,
                            s_dim, v_heads, k_heads, m, 1e-6f, st,
                            m == 2 ? rsp[(size_t) s].ptr : nullptr,
                            m == 2 ? rss[(size_t) s].ptr : nullptr,
                            0, m == 2 ? 1u : 0u);
        off += m;
    }

    // Single-launch fused multi-seq GDN
    q4_gdn_decode_fused_seqs(d_qg.ptr, d_ba.ptr, d_cw.ptr, segs, d_qkv_tmp.ptr, d_a_tmp.ptr, d_b_tmp.ptr,
                             d_dt.ptr, d_a.ptr, d_on.ptr, d_out_seg.ptr, d_q8_seg.ptr,
                             s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
    CK(cudaStreamSynchronize(st));

    const auto oref = d_out_ref.download(d_out_ref.count);
    const auto oseg = d_out_seg.download(d_out_seg.count);
    const auto qref = d_q8_ref.download(q8_b);
    const auto qseg = d_q8_seg.download(q8_b);
    const float odiff = max_abs_diff(oref, oseg);
    if (odiff > 1e-6f || std::memcmp(qref.data(), qseg.data(), q8_b) != 0) {
        std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs mismatch odiff=%.3e\n", odiff);
        std::exit(1);
    }
    for (int s = 0; s < n_segs; ++s) {
        if (max_abs_diff(rp[(size_t) s].download(past_n), sp[(size_t) s].download(past_n)) > 1e-6f ||
            max_abs_diff(rs[(size_t) s].download(st_n), ss[(size_t) s].download(st_n)) > 1e-6f) {
            std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs state mismatch slot %d\n", s);
            std::exit(1);
        }
        if (win[s] == 2) {
            if (max_abs_diff(rsp[(size_t) s].download(past_n), ssp[(size_t) s].download(past_n)) > 1e-6f ||
                max_abs_diff(rss[(size_t) s].download(st_n), sss[(size_t) s].download(st_n)) > 1e-6f) {
                std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs snap mismatch slot %d\n", s);
                std::exit(1);
            }
        }
    }
    std::printf("  PASS q4_gdn_decode_fused_seqs (8 segs, 12 rows, mixed m=1/2 + snaps) max_diff=%.2e\n", odiff);
}

}  // namespace

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("multi_seg_batch_test on GPU %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    // Blackwell sm_120 SMEM rule: pre-warm BEFORE any CUDA Graph capture!
    q4_seg_attn_warmup(dev);
    q4_multi_seg_attn_override(1);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Real Qwen4-35B-A3B geometry: n_head=32, n_kv=4 (G=8), hd=256, idx_heads=4, idx_dim=128, idx_block=4, top_blocks=512.
    const int n_head = 32, n_kv = 4, hd = 256;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;

    // 1. All 4 KV formats across heterogeneous lengths {64, 512, 2048, 8192} + mixed 1..4 token windows + CUDA Graph.
    // Test FP32 attn_chunk_v2_seg path (<= 1e-5 parity vs exact FP32 stock reference) AND TC verify_attn_seg path!
    q4_qsa_v3_override(2);
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        // Dense single-slot & 4-slot heterogeneous (64, 512, 1024, 1920) with mixed 1..4 tokens/slot + Graph
        run_kv_and_attn_case(st, mode, 1, {64}, {1}, false, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 2, {64, 512}, {2, 3}, false, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 4, {64, 512, 1024, 1920}, {1, 2, 3, 4}, false, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);

        // Sparse/mixed heterogeneous {64, 512, 2048, 8192} (both short dense AND long QSA in ONE launch!) + Graph
        run_kv_and_attn_case(st, mode, 4, {64, 512, 2048, 8192}, {1, 2, 3, 4}, true, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);

        // 8-slot (--batch 8 --batch-mtp: 16 rows) and 16-slot (--batch 16: 16 rows) sparse heterogeneous
        run_kv_and_attn_case(st, mode, 8, {64, 256, 512, 1024, 2048, 3072, 4096, 8192},
                             {2, 2, 2, 2, 2, 2, 2, 2}, true, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 16,
                             {64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192},
                             {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                             true, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
    }

    // 1b. Tensor Core verify_attn_seg (STRATA_QSA_V3=1, G == 8) + CUDA Graph bit-exactness across all 4 KV formats.
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        run_kv_and_attn_case(st, mode, 4, {64, 512, 2048, 8192}, {1, 2, 3, 4}, true, true,
                             n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks, true);
    }

    // 2. Non-256 head_dim generic fallback parity (hd=128, all 4 KV formats).
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        run_kv_and_attn_case(st, mode, 4, {32, 96, 160, 320}, {1, 2, 1, 2}, true, false,
                             16, 2, 128, 2, 64, 4, 32);
    }

    // 3. Fused multi-sequence GDN decode parity.
    run_gdn_seqs_test(st);

    CK(cudaStreamDestroy(st));
    q4_multi_seg_attn_override(-1);
    std::printf("ALL multi_seg_batch_test CHECKS PASSED\n");
    return 0;
}
