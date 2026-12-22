#pragma once
// src/poly/vram_physical.hpp - --vram-physical (#579): the card's own free VRAM, for sizing.
//
// Under Windows (WDDM) cudaMemGetInfo's free figure is what is left of the OS's budget for this process, not what the
// card has: on an RTX 4060 Laptop 8 GB with the display on the iGPU, DXGI usage + cudaMemGetInfo free added up to the
// 7,188 MiB budget in every reading, while nvidia-smi read 8,188 MiB total (#579).  NVML counts the whole card.  With
// --vram-physical the engine (engine.cpp, the only file that talks to NVML) installs a reader here at load, and every
// place that sizes VRAM from a free figure passes cudaMemGetInfo's through sizing_free_bytes().  Without the flag no
// reader is installed and sizing_free_bytes() returns its argument: the default path decides exactly as before.
//
// No platform headers: strata-poly's .cpp and .cu files and every build that compiles them (CUDA, HIP, Metal, SYCL)
// include it as it is.

#include <atomic>
#include <cstddef>

namespace strata::poly {

// The card's free VRAM for the current device; false when it cannot be read (the caller keeps CUDA's figure).
using VramFreeReader = bool (*)(size_t& free_b);

inline std::atomic<VramFreeReader>& vram_physical_reader() {
    static std::atomic<VramFreeReader> reader{nullptr};
    return reader;
}

inline bool vram_physical_on() { return vram_physical_reader().load(std::memory_order_relaxed) != nullptr; }

// Which free figure sizes the VRAM: the card's when --vram-physical is on and it was read, else CUDA's.
inline size_t pick_sizing_free(bool physical, bool read_ok, size_t card_free, size_t cuda_free) {
    return physical && read_ok ? card_free : cuda_free;
}

// `cuda_free` is cudaMemGetInfo's free figure for the current device, read by the caller.  Returned as it is unless
// --vram-physical installed a reader.
inline size_t sizing_free_bytes(size_t cuda_free) {
    const VramFreeReader read = vram_physical_reader().load(std::memory_order_relaxed);
    if (read == nullptr) return cuda_free;
    size_t card_free = 0;
    const bool ok = read(card_free);
    return pick_sizing_free(true, ok, card_free, cuda_free);
}

}  // namespace strata::poly
