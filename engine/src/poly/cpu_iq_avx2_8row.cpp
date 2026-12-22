// src/poly/cpu_iq_avx2_8row.cpp - AVX2+FMA+F16C 8-token IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1).
// Compiled with -mavx2 -mfma -mf16c (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#include "cpu_iq_avx2_8row.hpp"

#define STRATA_POLY_IQ8_VNNI 0
#define STRATA_POLY_IQ8_FN cpu_iq8_dot_rows_avx2
#include "cpu_iq_avx2_8row.inc"
