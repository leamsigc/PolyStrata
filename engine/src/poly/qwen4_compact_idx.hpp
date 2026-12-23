// engine/src/poly/qwen4_compact_idx.hpp - Causal bit-exact FP32 compact QSA idx_pool serialization.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly::detail {

struct CompactIdxSliceSpan {
    size_t slice_bytes = 0;   ///< bytes per token row: (idx_dim / idx_block) * sizeof(float)
    size_t zero_bytes = 0;    ///< leading zero bytes in dst for rows t < idx_block - 1
    size_t dst_off = 0;       ///< byte offset into dst (save) or src (load)
    size_t pool_off = 0;      ///< flat byte offset into idx_pool (contiguous across block/slice)
    size_t copy_bytes = 0;    ///< contiguous bytes to transfer between idx_pool and dst/src
};

/// Causal bit-exact FP32 slice layout for QSA idx_pool across idx_block rows:
/// Token row t >= r - 1 stores slice ((t - (r - 1)) % r) of completed block ((t - (r - 1)) / r),
/// which lies at flat byte offset (t - (r - 1)) * slice_bytes in idx_pool.
/// Because block b completes at token b * r + (r - 1) <= t, every slice in [first, first + n)
/// depends strictly on already-completed blocks (safe under arbitrary non-multiple-of-r splits and
/// incremental multi-turn saves). The final completed block (pos / r - 1) is carried verbatim in
/// checkpoint extra_bytes() (1 block = idx_dim * 4 B per QSA slot) to reconstruct its trailing slices.
inline CompactIdxSliceSpan compact_idx_save_span(int64_t first, int64_t n, int idx_dim, int idx_block) noexcept {
    CompactIdxSliceSpan sp{};
    if (n <= 0 || idx_dim <= 0 || idx_block <= 1 || (idx_dim % idx_block) != 0) return sp;
    const size_t sb = (size_t) (idx_dim / idx_block) * sizeof(float);
    sp.slice_bytes = sb;
    const int64_t r = idx_block;
    const int64_t t_lo = std::max<int64_t>(first, r - 1);
    const int64_t t_hi = first + n;
    if (t_lo >= t_hi) {
        sp.zero_bytes = (size_t) n * sb;
        return sp;
    }
    sp.zero_bytes = (size_t) (t_lo - first) * sb;
    sp.dst_off = sp.zero_bytes;
    sp.pool_off = (size_t) (t_lo - (r - 1)) * sb;
    sp.copy_bytes = (size_t) (t_hi - t_lo) * sb;
    return sp;
}

inline CompactIdxSliceSpan compact_idx_load_span(int64_t from, int64_t first, int64_t n,
                                                 int idx_dim, int idx_block) noexcept {
    CompactIdxSliceSpan sp{};
    if (n <= 0 || idx_dim <= 0 || idx_block <= 1 || (idx_dim % idx_block) != 0) return sp;
    const size_t sb = (size_t) (idx_dim / idx_block) * sizeof(float);
    sp.slice_bytes = sb;
    const int64_t r = idx_block;
    const int64_t t_lo = std::max<int64_t>(first, r - 1);
    const int64_t t_hi = first + n;
    if (t_lo >= t_hi) return sp;
    sp.dst_off = (size_t) (t_lo - from) * sb;
    sp.pool_off = (size_t) (t_lo - (r - 1)) * sb;
    sp.copy_bytes = (size_t) (t_hi - t_lo) * sb;
    return sp;
}

}  // namespace strata::poly::detail
