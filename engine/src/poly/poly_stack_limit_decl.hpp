#pragma once

#include <cstddef>

namespace strata::poly {
#if defined(STRATA_POLY_HAS_STACK_LIMIT)
size_t poly_max_kernel_stack_bytes() noexcept;
#else
inline constexpr size_t poly_max_kernel_stack_bytes() noexcept { return 0; }
#endif
}  // namespace strata::poly
