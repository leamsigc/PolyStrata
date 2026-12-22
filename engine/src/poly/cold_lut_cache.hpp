// Immutable T-MAC weights. Only the header and completion record are read on a cache hit.
#pragma once

#include "strata/quant/tmac.hpp"
#include "strata/poly/cold_budget.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

struct ColdLutLayer {
    std::array<uint32_t, 3> types{};
    std::array<quant::TmacFormat, 3> formats{};
    std::array<size_t, 3> bytes{}; // gate, up, down. Packed tiles are multiples of 64 bytes.
    bool pack(const std::array<const uint8_t*, 3>& src, const std::array<size_t, 3>& row_bytes,
              int embd, int ff, uint8_t* dst) const;
    size_t packed() const { return bytes[0] + bytes[1] + bytes[2]; }
};

ColdLutLayer cold_lut_layer(std::array<uint32_t, 3> types, int embd, int ff, bool q2);

struct ColdLutLayout {
    int experts, embd, ff;
    bool q2;
    std::vector<ColdLutLayer> layers;
};

struct ColdLutMapping {
    ~ColdLutMapping();
    ColdLutMapping() = default;
    ColdLutMapping(const ColdLutMapping&) = delete;
    ColdLutMapping& operator=(const ColdLutMapping&) = delete;
    const uint8_t* data = nullptr;
    size_t size = 0;
    std::vector<size_t> offsets, strides;
    const uint8_t* expert(size_t layer, size_t e) const {
        return strides[layer] ? data + offsets[layer] + e * strides[layer] : nullptr;
    }
};

// Pack consecutive experts into scratch space, writing only their packed bytes, stride bytes apart.
// after_layer releases the source GGUF pages once all workers for that layer have finished.
using PackColdLut = std::function<bool(size_t layer, int first, int count, uint8_t* dst, size_t stride)>;
std::unique_ptr<ColdLutMapping> open_cold_lut_cache(
    const ColdLutLayout& layout, uint64_t fingerprint, const std::string& option,
    const std::string& primary, const PackColdLut& pack, const std::function<void(size_t)>& after_layer,
    std::filesystem::path& path, bool& built);

// Charge the heap alignment allocation once. Mapped weights only reserve a working-set budget.
inline size_t cold_lut_budget(int64_t mib) {
    return mib < 0 ? SIZE_MAX : saturating_mul_sz(size_t(mib), size_t(1) << 20);
}

inline std::vector<uint8_t> cold_lut_selection(const std::vector<ColdExpertCand>& hottest_first,
                                               size_t count, int experts, size_t budget, bool heap) {
    std::vector<uint8_t> selected(count, 0);
    if (heap) budget -= std::min(budget, kColdLutAlignBytes);
    for (const auto& c : hottest_first) {
        if (c.lut_bytes > budget) continue;
        selected[size_t(c.layer) * size_t(experts) + size_t(c.expert)] = 1;
        budget -= c.lut_bytes;
    }
    return selected;
}

// Only advised spans that a CPU dispatch has actually used count toward the pressure target.
// A later dispatch marks the expert resident again. The mapping and its pointers stay valid.
template<class IsLocked, class Drop>
size_t shrink_cold_lut(std::vector<uint8_t>& touched, const std::vector<uint8_t>& preferred,
                       size_t target, IsLocked locked, Drop drop) {
    size_t advised = 0;
    for (int pass = 0; pass < 2 && advised < target; ++pass) {
        for (size_t i = 0; i < touched.size() && advised < target; ++i) {
            if (!touched[i] || preferred[i] != pass || locked(i)) continue;
            advised += drop(i);
            touched[i] = 0;
        }
    }
    return advised;
}

} // namespace strata::poly
