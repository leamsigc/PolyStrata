// Read only checkpoint positions from a persisted shared prefix. State and KV
// payloads are not trusted until the existing checksum-verified hydration.
#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

inline bool valid_disk_prefix_marks(const std::vector<int64_t>& marks, int64_t end) {
    if (end <= 0 || marks.empty() || marks.size() > 64 || marks.back() != end) return false;
    int64_t prev = 0;
    for (int64_t pos : marks) {
        if (pos <= prev || pos > end) return false;
        prev = pos;
    }
    return true;
}

// The caller has validated the file header and total size and read the tokens.
// Seek over each state rather than copying it into memory. The final state is
// followed by rows and a checksum, so EOF there is invalid too.
inline bool read_disk_prefix_marks(std::istream& in, uint64_t count, uint64_t tokens,
                                   uint64_t state_bytes, std::vector<int64_t>& out) {
    out.clear();
    if (count == 0 || count > 64 || tokens == 0 ||
        tokens > (uint64_t) (std::numeric_limits<int64_t>::max)() ||
        state_bytes > (uint64_t) (std::numeric_limits<std::streamoff>::max)()) return false;
    std::vector<int64_t> marks;
    marks.reserve((std::size_t) count);
    int64_t prev = 0;
    for (uint64_t k = 0; k < count; ++k) {
        int64_t pos = 0;
        if (!in.read(reinterpret_cast<char*>(&pos), sizeof pos) || pos <= prev ||
            pos > (int64_t) tokens || (pos == (int64_t) tokens) != (k + 1 == count)) return false;
        marks.push_back(pos);
        prev = pos;
        if (!in.seekg((std::streamoff) state_bytes, std::ios::cur)) return false;
    }
    if (in.peek() == std::char_traits<char>::eof()) return false;
    out = std::move(marks);
    return true;
}

} // namespace strata::poly
