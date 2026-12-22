// engine/sycl/src/poly/q4_split_view.hpp - q4_split_2d()'s copy left out where its readers can take the source.
//
// A prompt's delta-net layer splits each row of its fused projection (qkv | z, rows of conv_dim + d_inner floats)
// into proj_ and z_ before conv4_silu() reads proj_ and gdn_out_sigmoid() reads z_, both only reading.  On SYCL,
// q4_split_2d() records where the two halves lie in its source instead of copying them (100 MB a 1,024-row batch),
// and those two readers take a row of the source in place of a row of proj_ or z_: the same floats, so the same
// bits.  The record holds until each half has been read once or the next split that is left out; a pointer outside the
// recorded ranges reads as before.  STRATA_SYCL_Q4_SPLIT_VIEW=0 copies again.
#pragma once

#include <cstddef>

namespace strata::poly {

// p with rows `pitch` floats apart: where those rows are (the source, or p), and their distance in *pitch_out.
// Reading half a of the record ends that half (`take`).
const float* q4_split_view(const float* p, size_t pitch, size_t* pitch_out, bool take = true);

}  // namespace strata::poly
