#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::poly {

/// Default --conversation-cache-min-free-mib for unified-memory hosts (Apple Silicon Metal).
/// Non-unified and >= 32 GiB hosts keep the 2560 MiB default; smaller unified-memory hosts
/// scale proportionally to total_mib / 16 clamped to [512, 2560] MiB (e.g. 16 GiB -> 1024 MiB).
inline int64_t poly_default_conversation_min_free_mib(uint64_t total_ram_bytes, bool unified_memory) {
    if (!unified_memory || total_ram_bytes == 0) return 2560;
    const uint64_t total_mib = total_ram_bytes >> 20;
    if (total_mib >= 32768) return 2560;
    const int64_t scaled = static_cast<int64_t>(total_mib / 16);
    return std::clamp<int64_t>(scaled, 512, 2560);
}

}   // namespace strata::poly
