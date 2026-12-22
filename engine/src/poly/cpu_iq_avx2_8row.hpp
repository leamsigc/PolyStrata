// src/poly/cpu_iq_avx2_8row.hpp - Poly-owned 8-token AVX2 / AVX-VNNI IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1).
//
// Ported cleanly from jesdga95/basalt (commit 205dd87a, iq_avx2_rows.inc) into engine/src/poly/ with 0-byte diff to
// upstream Strata core.  Each 256-value weight block is decoded ONCE (grid lookups + sign vector + scale vector) and
// applied across up to 8 tokens simultaneously, eliminating duplicate block decode on m in {5..8} tiles.
//
// Zero static constructors in AVX2/VNNI translation units (constexpr tables only) so non-AVX2 CPUs never SIGILL.
#pragma once

#include <cstdint>

namespace strata::poly {

/// True when STRATA_POLY_CPU_IQ8=1 (default false), or forced via cpu_iq8_override().
bool cpu_iq8_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_IQ8 (default OFF), 0 = force OFF, 1 = force ON.
void cpu_iq8_override(int mode) noexcept;

/// True when this CPU has AVX2+FMA+F16C (and this build compiled the x86-64 AVX2 8-row kernels) AND `type` is one of
/// IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18), IQ3_S (21), IQ4_XS (23).
bool cpu_iq8_supported(int type) noexcept;

/// Computes out[k] = dot(w_row, act_rows[k]) for k in [0, m) where `act_rows[k]` are Q8_K activation rows of length n
/// (n % 256 == 0).  Tiles by 8 tokens per pass so 5..8 tokens decode each weight block once.
/// Caller must verify cpu_iq8_supported(type) before calling.
void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_IQ8
namespace detail {
void cpu_iq8_dot_rows_avx2(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
void cpu_iq8_dot_rows_avxvnni(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#endif
}  // namespace detail
#endif

}  // namespace strata::poly
