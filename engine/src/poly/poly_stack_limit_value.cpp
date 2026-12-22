#include "poly_stack_limit_decl.hpp"
#include "poly_stack_limit.hpp"

namespace strata::poly {
size_t poly_max_kernel_stack_bytes() noexcept { return kPolyMaxKernelStackBytes; }
}  // namespace strata::poly
