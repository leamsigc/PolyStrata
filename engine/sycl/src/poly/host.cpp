// engine/sycl/src/poly/host.cpp - the host-side definitions strata-poly links from the CUDA kernel
// library that are not kernels.
#include "strata/kernels/pdl.hpp"

namespace strata::kernels {

// CUDA's programmatic dependent launch (src/kernels/cuda/verify_kernels.cu): set while a verify window is recorded.
// SYCL has no such launch; the flag stays false unless the host code sets it, and then changes nothing here.
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

}  // namespace strata::kernels
