// src/poly/vision_pictures.hpp - shared negative image-token ID patching, meta:/mix:/shm: picture loading,
// and PROBE_PREFIX / IMAGE_CACHE_MISS helpers for strata-poly.
#pragma once

#include "strata/core/vision_shm.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

inline uint64_t picture_fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

inline uint64_t image_hash_keyed(int n, int nx, uint64_t img_key, int seg_recs_count = 1, int rec_in_seg = 0) {
    const int32_t grid[2] = {n, nx};
    uint64_t h = picture_fnv1a(grid, sizeof grid);
    if (seg_recs_count == 1) {
        h = picture_fnv1a(&img_key, sizeof(uint64_t), h);
    } else {
        const uint64_t kp[2] = {img_key, (uint64_t) rec_in_seg};
        h = picture_fnv1a(kp, sizeof kp, h);
    }
    return h;
}

inline uint64_t image_hash_rows(int n, int nx, const float* rows, int n_embd) {
    const int32_t grid[2] = {n, nx};
    uint64_t h = picture_fnv1a(grid, sizeof grid);
    return picture_fnv1a(rows, (size_t) n * (size_t) n_embd * sizeof(float), h);
}

inline void patch_image_run(std::vector<int32_t>& ids, size_t at, int n, uint64_t h) {
    for (int j = 0; j < n; ++j)
        ids[at + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
}

struct ImageMeta {
    int n = 0;
    int nx = 0;
    uint64_t key = 0;
};

inline bool parse_positive_int_strict(const std::string& s, int max_val, int& out) {
    if (s.empty() || !std::isdigit((unsigned char) s[0])) return false;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v < 1 || v > max_val) return false;
    out = (int) v;
    return true;
}

inline bool parse_hex_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s.size() > 16) return false;
    uint64_t v = 0;
    for (unsigned char c : s) {
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = (uint64_t) (c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint64_t) (10 + c - 'a');
        else if (c >= 'A' && c <= 'F') d = (uint64_t) (10 + c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

// Parses `<n>:<nx>:<key16>[,...]` for PROBE_PREFIX.
inline bool parse_img_meta(const char* v, std::vector<ImageMeta>& out) {
    out.clear();
    if (!v || !*v) return false;
    const std::string spec(v);
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string seg = comma == std::string::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
        if (seg.empty()) return false;
        const size_t c1 = seg.find(':');
        if (c1 == std::string::npos) return false;
        const size_t c2 = seg.find(':', c1 + 1);
        if (c2 == std::string::npos || seg.find(':', c2 + 1) != std::string::npos) return false;
        ImageMeta m;
        if (!parse_positive_int_strict(seg.substr(0, c1), 1 << 20, m.n)) return false;
        if (!parse_positive_int_strict(seg.substr(c1 + 1, c2 - c1 - 1), m.n, m.nx)) return false;
        if (m.n % m.nx != 0) return false;
        if (!parse_hex_u64_strict(seg.substr(c2 + 1), m.key)) return false;
        out.push_back(m);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

// Decodes percent-encoded file paths (`%XX`) inside `mix:file:<encoded_path>` segments.
inline bool percent_decode_path(const std::string& in, std::string& out) {
    out.clear();
    if (in.empty()) return false;
    out.reserve(in.size());
    auto hex = [](unsigned char c) -> int {
        if (c >= '0' && c <= '9') return (int) (c - '0');
        if (c >= 'a' && c <= 'f') return (int) (10 + c - 'a');
        if (c >= 'A' && c <= 'F') return (int) (10 + c - 'A');
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%') {
            if (i + 2 >= in.size()) return false;
            const int hi = hex((unsigned char) in[i + 1]);
            const int lo = hex((unsigned char) in[i + 2]);
            if (hi < 0 || lo < 0) return false;
            const unsigned char b = (unsigned char) ((hi << 4) | lo);
            if (b == 0) return false;
            out.push_back((char) b);
            i += 2;
        } else {
            out.push_back(in[i]);
        }
    }
    return !out.empty();
}

// Replaces each `pad` run in `ids` with negative IDs matching take_pictures() bit-for-bit.
inline std::string patch_image_runs_from_meta(std::vector<int32_t>& ids, int32_t pad,
                                              const std::vector<ImageMeta>& metas) {
    size_t i = 0;
    for (size_t k = 0; k < metas.size(); ++k) {
        const ImageMeta& m = metas[k];
        if (m.n < 1 || m.nx < 1 || m.n % m.nx != 0)
            return "bad image metadata for picture " + std::to_string(k + 1);
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < m.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(m.n) +
                       " rows and the prompt fewer places for it";
        const uint64_t h = image_hash_keyed(m.n, m.nx, m.key, 1, 0);
        patch_image_run(ids, i, m.n, h);
        i += (size_t) m.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than img_meta";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
template<class ImageT>
struct PicturesT {
    std::vector<float> rows;
    std::vector<strata::vision_shm::ShmView> views;
    std::vector<ImageT> at;

    void release_views() {
        at.clear();
        views.clear();
    }
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Supports:
//   - `shm:` comma-separated `<shm_name>:<nbytes>` and/or `meta:<n>:<nx>` segments;
//   - `mix:` comma-separated `meta:<n>:<nx>`, `file:<encoded_path>`, `shm:<shm_name>:<nbytes>`, or `<shm_name>:<nbytes>` segments;
//   - plain file path with one or more SVE1 records.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
template<class ImageT>
std::string take_pictures_impl(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids,
                               PicturesT<ImageT>& out, const std::vector<uint64_t>& img_keys = {}) {
    struct Record {
        int n = 0;
        int nx = 0;
        size_t off = 0;
        const float* ptr = nullptr;
        size_t seg_idx = 0;
        int rec_in_seg = 0;
        bool is_file = false;
        bool is_meta = false;
    };
    std::vector<Record> records;
    std::vector<int> seg_recs;
    out = PicturesT<ImageT>{};

    const auto read_sve_file = [&](const std::string& fpath, size_t seg_idx, int& rec_cnt_out) -> std::string {
        std::FILE* f = std::fopen(fpath.c_str(), "rb");
        if (!f) return "cannot open " + fpath;
        std::string err;
        int rec_cnt = 0;
        for (;;) {
            int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
            const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
            if (got == 0) break;
            if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
                (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
                err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
                break;
            }
            const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
            out.rows.resize(off + count);
            if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
                err = "short embeddings file";
                break;
            }
            records.push_back({hdr[1], hdr[2], off, nullptr, seg_idx, rec_cnt, true, false});
            ++rec_cnt;
        }
        std::fclose(f);
        if (!err.empty()) return err;
        rec_cnt_out = rec_cnt;
        return {};
    };

    const bool is_shm = path.rfind("shm:", 0) == 0;
    const bool is_mix = path.rfind("mix:", 0) == 0;
    const bool is_seg_spec = is_shm || is_mix;
    if (is_seg_spec) {
        const std::string spec = path.substr(4);
        if (spec.empty()) return is_mix ? "empty mix picture spec" : "empty shm picture spec";
        size_t pos = 0;
        while (pos <= spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string seg = comma == std::string::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
            if (seg.empty()) return "empty picture segment";
            const size_t seg_idx = seg_recs.size();
            if (seg.rfind("meta:", 0) == 0) {
                const std::string rest = seg.substr(5);
                const size_t col = rest.find(':');
                if (col == std::string::npos || rest.find(':', col + 1) != std::string::npos)
                    return "bad meta picture segment: " + seg;
                int n = 0, nx = 0;
                if (!parse_positive_int_strict(rest.substr(0, col), 1 << 20, n) ||
                    !parse_positive_int_strict(rest.substr(col + 1), n, nx) || (n % nx) != 0)
                    return "bad meta picture segment: " + seg;
                records.push_back({n, nx, 0, nullptr, seg_idx, 0, false, true});
                seg_recs.push_back(1);
            } else if (is_mix && seg.rfind("file:", 0) == 0) {
                std::string fpath;
                if (!percent_decode_path(seg.substr(5), fpath))
                    return "bad file picture segment: " + seg;
                int rec_cnt = 0;
                std::string ferr = read_sve_file(fpath, seg_idx, rec_cnt);
                if (!ferr.empty()) return ferr;
                if (rec_cnt == 0) return "empty embeddings file " + fpath;
                seg_recs.push_back(rec_cnt);
            } else {
                const std::string shm_seg = (is_mix && seg.rfind("shm:", 0) == 0) ? seg.substr(4) : seg;
                const size_t col = shm_seg.rfind(':');
                if (col == std::string::npos || col == 0 || col + 1 >= shm_seg.size())
                    return "bad shm picture segment: " + seg;
                const std::string name = shm_seg.substr(0, col);
                const std::string bstr = shm_seg.substr(col + 1);
                char* end = nullptr;
                const unsigned long long nbytes_ull = std::strtoull(bstr.c_str(), &end, 10);
                if (end == bstr.c_str() || *end != '\0' || nbytes_ull < 20 || nbytes_ull > (1ULL << 31))
                    return "bad shm picture byte count: " + seg;
                const size_t nbytes = (size_t) nbytes_ull;
                strata::vision_shm::ShmView view;
                std::string verr;
                if (!strata::vision_shm::ShmView::open(name, nbytes, view, verr)) return verr;
                const uint8_t* base = (const uint8_t*) view.ptr;
                int rec_cnt = 0;
                size_t off = 0;
                while (off < nbytes) {
                    if (nbytes - off < 20) return "truncated SVE1 header in shm " + name;
                    int32_t hdr[5];
                    std::memcpy(hdr, base + off, sizeof hdr);
                    if (hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
                        (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
                        return "bad embeddings shm (expected strata-vision records of width " +
                               std::to_string(n_embd) + ")";
                    }
                    const size_t fbytes = (size_t) hdr[1] * (size_t) n_embd * sizeof(float);
                    if (nbytes - off - 20 < fbytes) return "short embeddings shm " + name;
                    records.push_back({hdr[1], hdr[2], 0, (const float*) (base + off + 20), seg_idx, rec_cnt, false,
                                       false});
                    ++rec_cnt;
                    off += 20 + fbytes;
                }
                if (rec_cnt == 0) return "empty embeddings shm " + name;
                seg_recs.push_back(rec_cnt);
                out.views.push_back(std::move(view));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        int rec_cnt = 0;
        std::string ferr = read_sve_file(path, 0, rec_cnt);
        if (!ferr.empty()) return ferr;
    }

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = r.is_meta ? nullptr : (r.is_file ? (out.rows.data() + r.off) : r.ptr);
        uint64_t h = 0;
        if (is_seg_spec && img_keys.size() == seg_recs.size() && !seg_recs.empty()) {
            h = image_hash_keyed(r.n, r.nx, img_keys[r.seg_idx], seg_recs[r.seg_idx], r.rec_in_seg);
        } else if (!is_seg_spec && img_keys.size() == records.size() && !records.empty()) {
            h = image_hash_keyed(r.n, r.nx, img_keys[k], 1, 0);
        } else {
            if (!rows) return "meta picture segment requires matching img_keys";
            h = image_hash_rows(r.n, r.nx, rows, n_embd);
        }
        patch_image_run(ids, i, r.n, h);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// Returns the index of the first metadata-only image (`rows == nullptr`) whose span extends past `resume`,
// or -1 if every uncached image has valid embeddings.
template<class ImageT>
int64_t find_first_missing_uncached_image(const std::vector<ImageT>& images, int64_t resume) {
    for (size_t k = 0; k < images.size(); ++k) {
        if (images[k].rows == nullptr && images[k].at + images[k].n > resume) return (int64_t) k;
    }
    return -1;
}

// Filters image metadata strictly to spans completely covered by `[0, prefix_len)`, stripping row pointers.
template<class ImageT>
std::vector<ImageT> clip_images_to_prefix(const std::vector<ImageT>& images, int64_t prefix_len) {
    std::vector<ImageT> out;
    out.reserve(images.size());
    for (const auto& im : images) {
        if (im.at + im.n <= prefix_len) out.push_back({im.at, im.n, im.nx, nullptr});
    }
    return out;
}

// Parses `PROBE_PREFIX [image_pad=<pad>] [img_meta=<n>:<nx>:<key16>[,...]] (<id,id,...> | bin=<N>)`.
// When binary tokens were read (`bin_ids` non-empty), `Lines::read()` strips `" bin=<N>"`, so a text-only
// binary probe arrives as bare `"PROBE_PREFIX"`.
template<class ParseIdsFn>
std::string parse_probe_prefix_impl(const std::string& line, int32_t& pad, std::vector<ImageMeta>& metas,
                                    std::vector<int32_t>& ids, const std::vector<int32_t>* bin_ids,
                                    ParseIdsFn&& parse_ids_fn) {
    pad = -1;
    metas.clear();
    ids.clear();
    const bool has_bin = (bin_ids != nullptr && !bin_ids->empty());
    if (line == "PROBE_PREFIX") {
        if (!has_bin) return "expected PROBE_PREFIX arguments";
        ids = *bin_ids;
        return {};
    }
    if (line.rfind("PROBE_PREFIX ", 0) != 0) return "expected PROBE_PREFIX arguments";
    const char* p = line.c_str() + 13;
    bool saw_meta = false;
    for (;;) {
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = start;
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "image_pad") {
            if (*v == '\0' || !std::isdigit((unsigned char) *v)) return "bad image_pad";
            char* end = nullptr;
            const long long pv = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || pv < 0 || pv > INT32_MAX) return "bad image_pad";
            pad = (int32_t) pv;
        } else if (key == "img_meta") {
            saw_meta = true;
            if (!parse_img_meta(v, metas)) return "bad img_meta";
        } else {
            return "unknown option " + key;
        }
    }
    if (saw_meta && pad < 0) return "img_meta requires image_pad";
    if (has_bin) {
        while (*p == ' ') ++p;
        if (*p != '\0') return "unexpected trailing tokens after binary frame";
        ids = *bin_ids;
        return {};
    }
    if (!parse_ids_fn(p, ids)) return "bad token ids";
    return {};
}

}   // namespace strata::poly
