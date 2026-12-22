// A doorbell job is one routed expert, not one token. Both the mailbox
// and the device products (notably Engine::d_) must hold all the picks.
#pragma once

#include <cstdint>

namespace strata::poly {

constexpr bool bell_jobs_fit(int rows, int used, int card_rows, int job_cap) {
    const auto jobs = 1LL * rows * used;
    return rows > 0 && used > 0 && jobs <= card_rows && jobs <= job_cap;
}

// A verify window shares its best rank for each expert. Unrelated sequences
// have independent deadlines even when two of them miss the same expert.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool defer_miss(const int32_t* experts, const int32_t* ranks, int count, int i, int from,
                          bool independent) {
    if (ranks[i] < from) return false;
    if (!independent)
        for (int j = 0; j < count; ++j)
            if (experts[j] == experts[i] && ranks[j] < from) return false;
    return true;
}

}  // namespace strata::poly
