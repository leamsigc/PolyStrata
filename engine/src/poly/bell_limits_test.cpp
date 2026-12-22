#include "bell_limits.hpp"

#include <cstdio>

using strata::poly::bell_jobs_fit;
using strata::poly::defer_miss;

// 13a: 4 picks/token, 32 device product rows, 128 mailbox entries.
// The 11-token prompt must still copy its router scores and input to the host.
static_assert(bell_jobs_fit(2, 4, 32, 128));
static_assert(bell_jobs_fit(7, 4, 32, 128));
static_assert(bell_jobs_fit(8, 4, 32, 128));
static_assert(!bell_jobs_fit(9, 4, 32, 128));
static_assert(!bell_jobs_fit(11, 4, 32, 128));
static_assert(bell_jobs_fit(11, 4, 44, 128));
static_assert(!bell_jobs_fit(11, 4, 64, 43));
static_assert(!bell_jobs_fit(17, 8, 256, 128));
static_assert(bell_jobs_fit(17, 8, 256, 256));

// The same cold expert is third in slot A and first in slot B.
constexpr int32_t experts[] = {4, 7, 4}, ranks[] = {2, 3, 0};
static_assert(defer_miss(experts, ranks, 3, 0, 2, true));
static_assert(!defer_miss(experts, ranks, 3, 2, 2, true));
static_assert(!defer_miss(experts, ranks, 3, 0, 2, false));
static_assert(defer_miss(experts, ranks, 3, 1, 2, false));
static_assert(!defer_miss(experts, ranks, 3, 1, 4, true));

int main() {
    std::puts("PASS bell capacity: 28/32 and 32/32 fit, 44/32 falls back despite a 128-job mailbox");
    std::puts("PASS independent rank-2 miss stays deferred when another slot ranks it first");
}
