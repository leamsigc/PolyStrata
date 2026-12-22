#pragma once
#include "strata/gpu/metal.hpp"
#include <cstdint>
#include <type_traits>
#include <utility>

// Keep fallback and probe directly under namespace strata:: so that both
// `using namespace strata::gpu::metal;` and `using namespace strata::metal_bell_fallback;`
// share the exact same nearest enclosing namespace (`strata`) per C++ [namespace.udir].
namespace strata::metal_bell_fallback {
struct Missing {};
Missing bell_begin_pass(...);
Missing bell_record_signal(...);
Missing bell_record_wait(...);
Missing bell_wait_host(...);
Missing bell_signal_host(...);
Missing bell_unwind_host(...);
}  // namespace strata::metal_bell_fallback

namespace strata::metal_bell_probe {
using namespace strata::gpu::metal;
using namespace strata::metal_bell_fallback;

template <typename S>
inline decltype(auto) do_begin_pass(S s, uint64_t n) { return bell_begin_pass(s, n); }
template <typename S>
inline decltype(auto) do_record_signal(S s, uint64_t o) { return bell_record_signal(s, o); }
template <typename S>
inline decltype(auto) do_record_wait(S s, uint64_t o) { return bell_record_wait(s, o); }
template <typename S>
inline decltype(auto) do_wait_host(S s, uint64_t w, uint64_t t) { return bell_wait_host(s, w, t); }
template <typename S>
inline decltype(auto) do_signal_host(S s, uint64_t v) { return bell_signal_host(s, v); }
template <typename S>
inline decltype(auto) do_unwind_host(S s, uint64_t v) { return bell_unwind_host(s, v); }
}  // namespace strata::metal_bell_probe

namespace strata::poly::metal_bell {

template <typename S>
inline constexpr bool kHasNativeBell =
    !std::is_same_v<decltype(strata::metal_bell_probe::do_begin_pass(std::declval<S>(), uint64_t{})),
                    strata::metal_bell_fallback::Missing> &&
    !std::is_same_v<decltype(strata::metal_bell_probe::do_record_signal(std::declval<S>(), uint64_t{})),
                    strata::metal_bell_fallback::Missing> &&
    !std::is_same_v<decltype(strata::metal_bell_probe::do_record_wait(std::declval<S>(), uint64_t{})),
                    strata::metal_bell_fallback::Missing> &&
    !std::is_same_v<decltype(strata::metal_bell_probe::do_wait_host(std::declval<S>(), uint64_t{}, uint64_t{})),
                    strata::metal_bell_fallback::Missing> &&
    !std::is_same_v<decltype(strata::metal_bell_probe::do_signal_host(std::declval<S>(), uint64_t{})),
                    strata::metal_bell_fallback::Missing> &&
    !std::is_same_v<decltype(strata::metal_bell_probe::do_unwind_host(std::declval<S>(), uint64_t{})),
                    strata::metal_bell_fallback::Missing>;

template <typename S>
inline uint64_t begin_pass(S s, uint64_t n_slots) {
    if constexpr (kHasNativeBell<S>) {
        return strata::metal_bell_probe::do_begin_pass(s, n_slots);
    } else {
        (void) s;
        (void) n_slots;
        return 0;
    }
}

template <typename S>
inline strata::gpu::Error record_signal(S s, uint64_t rel_offset) {
    if constexpr (kHasNativeBell<S>) {
        return strata::metal_bell_probe::do_record_signal(s, rel_offset);
    } else {
        (void) s;
        (void) rel_offset;
        return strata::gpu::kErrorInvalidValue;
    }
}

template <typename S>
inline strata::gpu::Error record_wait(S s, uint64_t rel_offset) {
    if constexpr (kHasNativeBell<S>) {
        return strata::metal_bell_probe::do_record_wait(s, rel_offset);
    } else {
        (void) s;
        (void) rel_offset;
        return strata::gpu::kErrorInvalidValue;
    }
}

template <typename S>
inline bool wait_host(S s, uint64_t want, uint64_t timeout_ms) {
    if constexpr (kHasNativeBell<S>) {
        return strata::metal_bell_probe::do_wait_host(s, want, timeout_ms);
    } else {
        (void) s;
        (void) want;
        (void) timeout_ms;
        return false;
    }
}

template <typename S>
inline void signal_host(S s, uint64_t val) {
    if constexpr (kHasNativeBell<S>) {
        strata::metal_bell_probe::do_signal_host(s, val);
    } else {
        (void) s;
        (void) val;
    }
}

template <typename S>
inline void unwind_host(S s, uint64_t target_val) {
    if constexpr (kHasNativeBell<S>) {
        strata::metal_bell_probe::do_unwind_host(s, target_val);
    } else {
        (void) s;
        (void) target_val;
    }
}

}  // namespace strata::poly::metal_bell
