// src/poly/vision_pictures_test.cpp - host-only unit tests for vision_pictures.hpp:
// bit-identical negative image IDs between take_pictures() and PROBE_PREFIX,
// mix:/shm:/meta:/file: segment parsing, percent-decoding, and race-safety checks.
#include "vision_pictures.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct TestImage {
    int64_t at = 0;
    int n = 0, nx = 0;
    const float* rows = nullptr;
};

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void write_sve1(const std::filesystem::path& path, int n, int nx, int n_embd, float base_val) {
    const int ny = n / nx;
    const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
    std::vector<float> data((size_t) n * (size_t) n_embd);
    for (size_t i = 0; i < data.size(); ++i) data[i] = base_val + (float) i * 0.25f;
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    check(f != nullptr, "open sve1 for write");
    if (!f) return;
    check(std::fwrite(hdr, sizeof(int32_t), 5, f) == 5, "write sve1 hdr");
    check(std::fwrite(data.data(), sizeof(float), data.size(), f) == data.size(), "write sve1 data");
    std::fclose(f);
}

void write_sve1_two(const std::filesystem::path& path, int n1, int nx1, float b1, int n2, int nx2, float b2,
                    int n_embd) {
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    check(f != nullptr, "open sve1_two for write");
    if (!f) return;
    for (int r = 0; r < 2; ++r) {
        const int n = r == 0 ? n1 : n2;
        const int nx = r == 0 ? nx1 : nx2;
        const float bv = r == 0 ? b1 : b2;
        const int32_t hdr[5] = {0x31455653, n, nx, n / nx, n_embd};
        std::vector<float> data((size_t) n * (size_t) n_embd);
        for (size_t i = 0; i < data.size(); ++i) data[i] = bv + (float) i * 0.25f;
        check(std::fwrite(hdr, sizeof(int32_t), 5, f) == 5, "write sve1_two hdr");
        check(std::fwrite(data.data(), sizeof(float), data.size(), f) == data.size(), "write sve1_two data");
    }
    std::fclose(f);
}

}   // namespace

int main() {
    using namespace strata::poly;

    // 1. parse_img_meta valid & invalid inputs
    {
        std::vector<ImageMeta> metas;
        check(parse_img_meta("4:2:0123456789abcdef,6:3:fedcba9876543210", metas), "parse_img_meta valid two");
        check(metas.size() == 2, "parse_img_meta count");
        check(metas[0].n == 4 && metas[0].nx == 2 && metas[0].key == 0x0123456789abcdefULL, "meta[0]");
        check(metas[1].n == 6 && metas[1].nx == 3 && metas[1].key == 0xfedcba9876543210ULL, "meta[1]");

        check(!parse_img_meta("", metas), "reject empty");
        check(!parse_img_meta("4:3:abcd", metas), "reject non-divisible n/nx");
        check(!parse_img_meta("4:2:zzzz", metas), "reject non-hex key");
        check(!parse_img_meta("4:2:0123456789abcdef0", metas), "reject >16 hex key");
        check(!parse_img_meta("4:2:abcd,", metas), "reject trailing comma");
        check(!parse_img_meta("0:1:abcd", metas), "reject zero n");
        check(!parse_img_meta("4:2:abcd:extra", metas), "reject extra colon");
    }

    // 2. percent_decode_path
    {
        std::string out;
        check(percent_decode_path("/tmp/a%20b%2Cc%3Ad.sve", out) && out == "/tmp/a b,c:d.sve",
              "percent_decode_path normal");
        check(percent_decode_path("C%3A%5Cdir%5Cx.sve", out) && out == "C:\\dir\\x.sve",
              "percent_decode_path windows");
        check(!percent_decode_path("/tmp/%2", out), "reject truncated %");
        check(!percent_decode_path("/tmp/%GG", out), "reject non-hex %");
        check(!percent_decode_path("/tmp/%00x", out), "reject NUL byte");
        check(!percent_decode_path("", out), "reject empty path");
    }

    // 3. Bit-identical negative IDs across plain file, mix:meta+file, shm:meta, and PROBE_PREFIX
    namespace fs = std::filesystem;
    const fs::path tmpdir = fs::temp_directory_path() / "poly_vision_pictures_test";
    std::error_code ec;
    fs::create_directories(tmpdir, ec);
    const fs::path f1 = tmpdir / "img1.sve";
    const fs::path f2 = tmpdir / "img2.sve";
    const fs::path fboth = tmpdir / "both.sve";
    const int n_embd = 8;
    write_sve1(f1, 4, 2, n_embd, 1.0f);
    write_sve1(f2, 6, 3, n_embd, 100.0f);
    write_sve1_two(fboth, 4, 2, 1.0f, 6, 3, 100.0f, n_embd);

    const int32_t pad = 99;
    const std::vector<int32_t> base_ids = {1, 2, pad, pad, pad, pad, 3, 4, pad, pad, pad, pad, pad, pad, 5};
    const std::vector<uint64_t> keys = {0x1122334455667788ULL, 0x99aabbccddeeff00ULL};

    std::vector<int32_t> ids_plain = base_ids;
    PicturesT<TestImage> pics_plain;
    check(take_pictures_impl(fboth.string(), pad, n_embd, ids_plain, pics_plain, keys).empty(),
          "take_pictures plain file");
    check(pics_plain.at.size() == 2, "plain has 2 images");
    check(pics_plain.at[0].at == 2 && pics_plain.at[0].n == 4 && pics_plain.at[0].rows != nullptr, "plain img 0");
    check(pics_plain.at[1].at == 8 && pics_plain.at[1].n == 6 && pics_plain.at[1].rows != nullptr, "plain img 1");

    std::vector<int32_t> ids_probe = base_ids;
    std::vector<ImageMeta> pmetas = {{4, 2, keys[0]}, {6, 3, keys[1]}};
    check(patch_image_runs_from_meta(ids_probe, pad, pmetas).empty(), "patch_image_runs_from_meta");
    check(ids_probe == ids_plain, "PROBE_PREFIX IDs bit-identical to plain file take_pictures");

    std::vector<int32_t> ids_mix = base_ids;
    PicturesT<TestImage> pics_mix;
    const std::string mix_spec = "mix:meta:4:2,file:" + f2.string();
    check(take_pictures_impl(mix_spec, pad, n_embd, ids_mix, pics_mix, keys).empty(), "take_pictures mix:meta+file");
    check(ids_mix == ids_plain, "mix:meta+file IDs bit-identical to plain file");
    check(pics_mix.at.size() == 2, "mix has 2 images");
    check(pics_mix.at[0].at == 2 && pics_mix.at[0].n == 4 && pics_mix.at[0].nx == 2 && pics_mix.at[0].rows == nullptr,
          "mix img 0 is metadata-only");
    check(pics_mix.at[1].at == 8 && pics_mix.at[1].n == 6 && pics_mix.at[1].nx == 3 && pics_mix.at[1].rows != nullptr,
          "mix img 1 has loaded rows");
    check(std::fabs(pics_mix.at[1].rows[0] - 100.0f) < 1e-6f &&
              std::fabs(pics_mix.at[1].rows[1] - 100.25f) < 1e-6f,
          "mix img 1 float values match");

    // 4. Multiple file: segments in mix: (verifies pointer stability across out.rows reallocation)
    {
        std::vector<int32_t> ids_2f = base_ids;
        PicturesT<TestImage> pics_2f;
        const std::string spec_2f = "mix:file:" + f1.string() + ",file:" + f2.string();
        check(take_pictures_impl(spec_2f, pad, n_embd, ids_2f, pics_2f, keys).empty(), "mix two files");
        check(ids_2f == ids_plain, "mix two files IDs match");
        check(pics_2f.at[0].rows != nullptr && std::fabs(pics_2f.at[0].rows[0] - 1.0f) < 1e-6f, "file 0 rows valid");
        check(pics_2f.at[1].rows != nullptr && std::fabs(pics_2f.at[1].rows[0] - 100.0f) < 1e-6f, "file 1 rows valid");
    }

    // 5. shm:meta:n:nx pure metadata spec (e.g. Solo continuation)
    {
        std::vector<int32_t> ids_shm_meta = base_ids;
        PicturesT<TestImage> pics_sm;
        check(take_pictures_impl("shm:meta:4:2,meta:6:3", pad, n_embd, ids_shm_meta, pics_sm, keys).empty(),
              "shm:meta pure metadata");
        check(ids_shm_meta == ids_plain, "shm:meta IDs bit-identical");
        check(pics_sm.at[0].rows == nullptr && pics_sm.at[1].rows == nullptr, "both metadata-only");
    }

    // 6. meta: without matching img_keys must error cleanly (never deref null)
    {
        std::vector<int32_t> ids_nokey = base_ids;
        PicturesT<TestImage> pics_nk;
        const std::string err = take_pictures_impl("mix:meta:4:2,meta:6:3", pad, n_embd, ids_nokey, pics_nk, {});
        check(!err.empty(), "meta without img_keys returns error");
    }

    // 7. find_first_missing_uncached_image boundary tests
    {
        // img 0: [2, 6) rows==nullptr; img 1: [8, 14) rows!=nullptr
        check(find_first_missing_uncached_image(pics_mix.at, 6) == -1, "resume == im0.end covers meta img 0");
        check(find_first_missing_uncached_image(pics_mix.at, 10) == -1, "resume > im0.end covers meta img 0");
        check(find_first_missing_uncached_image(pics_mix.at, 5) == 0, "resume < im0.end flags meta img 0");
        check(find_first_missing_uncached_image(pics_mix.at, 0) == 0, "resume == 0 flags meta img 0");

        std::vector<TestImage> two_meta = {{2, 4, 2, nullptr}, {8, 6, 3, nullptr}};
        check(find_first_missing_uncached_image(two_meta, 6) == 1, "flags second meta img when first covered");
        check(find_first_missing_uncached_image(two_meta, 14) == -1, "passes when all meta imgs covered");
    }

    // 8. clip_images_to_prefix: cancelled BGENI before its image leaves zero ghost images
    {
        const float dummy = 1.0f;
        const std::vector<TestImage> req_imgs = {{100, 64, 8, &dummy}, {200, 16, 4, &dummy}};
        // Cancelled at token 50 (before first image at [100, 164)):
        const auto clipped_before = clip_images_to_prefix(req_imgs, 50);
        check(clipped_before.empty(), "cancelled BGENI before image clips to 0 images");
        // Subsequent text-only request resuming at 50 must NEVER hit IMAGE_CACHE_MISS:
        check(find_first_missing_uncached_image(clipped_before, 50) == -1,
              "clipped empty images do not trigger IMAGE_CACHE_MISS on text request");
        // Cancelled mid-image at token 120 (image ends at 164): still excluded!
        const auto clipped_mid = clip_images_to_prefix(req_imgs, 120);
        check(clipped_mid.empty(), "partially covered image excluded by clip_images_to_prefix");
        // Covered first image at token 164 (second at [200, 216) excluded), rows stripped to nullptr:
        const auto clipped_one = clip_images_to_prefix(req_imgs, 164);
        check(clipped_one.size() == 1 && clipped_one[0].at == 100 && clipped_one[0].n == 64 &&
                  clipped_one[0].nx == 8 && clipped_one[0].rows == nullptr,
              "fully covered first image preserved metadata-only, second excluded");
    }

    // 9. parse_probe_prefix_impl: bare "PROBE_PREFIX" with binary token frame (bin=<N> stripped by Lines::read)
    {
        auto simple_parse_ids = [](const char* s, std::vector<int32_t>& out) -> bool {
            out.clear();
            while (*s == ' ') ++s;
            while (*s != '\0') {
                char* end = nullptr;
                long long v = std::strtoll(s, &end, 10);
                if (end == s || v < 0) return false;
                out.push_back((int32_t) v);
                s = end;
                while (*s == ' ') ++s;
                if (*s == ',') ++s;
                else if (*s != '\0') return false;
            }
            return !out.empty();
        };
        int32_t out_pad = -1;
        std::vector<ImageMeta> out_metas;
        std::vector<int32_t> out_ids;
        const std::vector<int32_t> bin = {10, 20, 30, 40};

        // Bare "PROBE_PREFIX" with non-empty bin_ids succeeds (text-only binary probe)
        check(parse_probe_prefix_impl("PROBE_PREFIX", out_pad, out_metas, out_ids, &bin, simple_parse_ids).empty(),
              "bare PROBE_PREFIX with bin_ids succeeds");
        check(out_pad == -1 && out_metas.empty() && out_ids == bin, "bare PROBE_PREFIX bin_ids copied");

        // Bare "PROBE_PREFIX" without bin_ids fails cleanly
        check(!parse_probe_prefix_impl("PROBE_PREFIX", out_pad, out_metas, out_ids, nullptr, simple_parse_ids).empty(),
              "bare PROBE_PREFIX without bin_ids rejected");

        // Options + bin_ids succeeds
        check(parse_probe_prefix_impl("PROBE_PREFIX image_pad=99 img_meta=4:2:0123456789abcdef", out_pad, out_metas,
                                      out_ids, &bin, simple_parse_ids)
                  .empty(),
              "PROBE_PREFIX options + bin_ids succeeds");
        check(out_pad == 99 && out_metas.size() == 1 && out_ids == bin, "PROBE_PREFIX options + bin_ids parsed");

        // ASCII ids succeeds
        check(parse_probe_prefix_impl("PROBE_PREFIX 1,2,3", out_pad, out_metas, out_ids, nullptr, simple_parse_ids)
                  .empty(),
              "PROBE_PREFIX ASCII text-only succeeds");
        check(out_ids.size() == 3 && out_ids[0] == 1 && out_ids[2] == 3, "PROBE_PREFIX ASCII ids parsed");
    }

    fs::remove_all(tmpdir, ec);
    if (g_fails > 0) {
        std::fprintf(stderr, "vision_pictures_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("vision_pictures_test: OK\n");
    return 0;
}
