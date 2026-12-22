// src/poly/qwen4_lm_head_sm120.hpp - Opt-in Blackwell sm_120 (and sm_80+) 0-ULP 4-bit bit-plane LM head
// for strata-poly Qwen4 (ported from upstream Strata 0.1.77 commit 8c9f9c0cf into engine/src/poly/ with 0-byte
// diff to upstream core).
//
// Strictly opt-in via STRATA_POLY_LM_HEAD_SM120=1 (default OFF).
// Supports Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) output.weight matrices with n_in % 256 == 0 and T in 1..16.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct Q4BitplaneHead;

/// True when the active CUDA device supports the exact 4-bit bit-plane LM head (CUDA sm_80+, non-HIP).
bool q4_lm_head_sm120_supported();

/// True when STRATA_POLY_LM_HEAD_SM120=1 is set and the current CUDA device supports it (default OFF).
bool q4_lm_head_sm120_enabled();

/// Estimated VRAM bytes required for a bit-plane view of [n_out, n_in] of `ggml_type` (0 if unsupported).
size_t q4_lm_head_sm120_estimate_bytes(int ggml_type, int n_in, int n_out);

/// Build a lossless 4-bit nibble-packed bit-plane view from device Q8_0 / Q4_K / Q5_K / Q6_K weights [n_out, n_in].
/// Returns nullptr if unsupported, invalid geometry, or out of memory.
Q4BitplaneHead* q4_lm_head_sm120_create(int ggml_type, const void* d_weights, int n_in, int n_out);

/// Free all device buffers owned by `h`. Safe on nullptr.
void q4_lm_head_sm120_destroy(Q4BitplaneHead* h);

/// Total device VRAM bytes held by `h` (0 if nullptr).
size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead* h);

/// Exact greedy argmax over all `n_out` vocabulary rows for `T` tokens (`1 <= T <= 16`).
/// `x_q8_1` holds `T` contiguous rows of `n_in / 32` `block_q8_1` structs (from `native_quantize_q8_1`).
/// Writes exact winning token IDs to `out_tokens[0..T-1]` (lowest index wins exact ties).
bool q4_lm_head_sm120_argmax(Q4BitplaneHead* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream);

/// Same as q4_lm_head_sm120_argmax, writing `{token, 1.0f}` directly into `out_picks[0..T-1]` (Likeliest*)
/// for strata-poly's greedy `eval_picks()` / `window()` / `step_picks()` fast paths (CUDA Graph capturable).
bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead* h, const void* x_q8_1, int T, Likeliest* out_picks, void* stream);

}  // namespace strata::poly
