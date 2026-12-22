// src/poly/cpu_iq_avxvnni_8row.cpp - AVX-VNNI 8-token IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1).
// Compiled with -mavx2 -mfma -mf16c -mavxvnni (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVXVNNI__)
#define __AVXVNNI__ 1
#endif
#include "cpu_iq_avx2_8row.hpp"

#define STRATA_POLY_IQ8_VNNI 1
#define STRATA_POLY_IQ8_FN cpu_iq8_dot_rows_avxvnni
#include "cpu_iq_avx2_8row.inc"
