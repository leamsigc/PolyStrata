// tools/vision/own/test_metal_kernels.mm - Metal 3.1 compile gate, numerical parity tests,
// synthetic E2E VitGpu vs VitRef check, and synthetic Qwen-ViT timing benchmark (--bench).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_geometry.h"
#include "vit_gpu.h"
#include "vit_metal_src.h"
#include "vit_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

namespace {

struct GemmArgs { uint32_t rows, in, out, ldx, ldw, ldy; uint64_t sx, sw, sy; };
struct ViTFlashArgs { int32_t N, D, H, HD; };

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

uint16_t f32_to_f16(float f) {
    const __fp16 h = (__fp16) f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}

struct Rng {
    uint32_t s = 12345u;
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float) ((s >> 8) & 0xffffu) / 32768.0f - 1.0f;
    }
};

id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    if (!lib) return nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!f) return nil;
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:f error:&err];
}

void test_gemm_case(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                    const char* label, bool wn, bool out_half,
                    int M, int K, int N, int LDX, int LDW, int LDY, int B, uint32_t seed) {
    CHECK(pipe != nil);
    if (!pipe) return;
    const size_t sx = (size_t) M * LDX;
    const size_t sw = (size_t) (wn ? K : N) * LDW;
    const size_t sy = (size_t) M * LDY;
    id<MTLBuffer> bx = [dev newBufferWithLength:std::max<size_t>(sx * B * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:std::max<size_t>(sw * B * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::max<size_t>(sy * B * (out_half ? 2 : 4), 16) options:MTLResourceStorageModeShared];
    Rng rng{seed};
    uint16_t* px = (uint16_t*) [bx contents];
    uint16_t* pw = (uint16_t*) [bw contents];
    for (size_t i = 0; i < sx * B; ++i) px[i] = f32_to_f16(rng.next() * 0.5f);
    for (size_t i = 0; i < sw * B; ++i) pw[i] = f32_to_f16(rng.next() * 0.5f);
    std::memset([by contents], 0, sy * B * (out_half ? 2 : 4));

    const GemmArgs a{(uint32_t) M, (uint32_t) K, (uint32_t) N, (uint32_t) LDX, (uint32_t) LDW, (uint32_t) LDY, sx, sw, sy};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof a atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    double worst = 0.0;
    int bad = 0;
    for (int z = 0; z < B; ++z) {
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = f16_to_f32(px[(size_t) z * sx + (size_t) r * LDX + k]);
                    const double wv = wn ? f16_to_f32(pw[(size_t) z * sw + (size_t) k * LDW + c])
                                         : f16_to_f32(pw[(size_t) z * sw + (size_t) c * LDW + k]);
                    ref += xv * wv;
                }
                const size_t idx = (size_t) z * sy + (size_t) r * LDY + c;
                double got = 0.0;
                if (out_half) {
                    ref = f16_to_f32(f32_to_f16((float) ref));
                    got = f16_to_f32(((const uint16_t*) [by contents])[idx]);
                } else {
                    got = ((const float*) [by contents])[idx];
                }
                const double diff = std::fabs(got - ref);
                worst = std::max(worst, diff);
                const double tol = out_half ? (1e-2 + 2e-3 * std::fabs(ref)) : (1e-3 + 1e-4 * std::fabs(ref));
                if (!std::isfinite(got) || diff > tol) ++bad;
            }
        }
    }
    std::printf("%s (M=%d K=%d N=%d B=%d ldx=%d ldw=%d ldy=%d): %d mismatches, max err %.6g\n",
                label, M, K, N, B, LDX, LDW, LDY, bad, worst);
    if (bad) ++g_fail;
}

void test_flash_case(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                     int N, int H, int HD, bool scaled, uint32_t seed) {
    CHECK(pipe != nil);
    if (!pipe) return;
    const int D = H * HD;
    const size_t n16 = (size_t) N * D;
    id<MTLBuffer> bq = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:std::max<size_t>(n16 * 2, 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:std::max<size_t>(n16 * 4, 16) options:MTLResourceStorageModeShared];
    Rng rng{seed};
    const float sc = scaled ? (1.0f / std::sqrt((float) HD)) : 0.6f;
    uint16_t* pq = (uint16_t*) [bq contents];
    uint16_t* pk = (uint16_t*) [bk contents];
    uint16_t* pv = (uint16_t*) [bv contents];
    for (size_t i = 0; i < n16; ++i) {
        pq[i] = f32_to_f16(rng.next() * sc);
        pk[i] = f32_to_f16(rng.next());
        pv[i] = f32_to_f16(rng.next());
    }
    std::memset([bo contents], 0, n16 * 4);

    const ViTFlashArgs fa{N, D, H, HD};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&fa length:sizeof fa atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    const float* got_ptr = (const float*) [bo contents];
    double worst = 0.0;
    int bad = 0;
    // Check all rows for N <= 257; for N = 1024 sample 64 spread rows (including boundaries 0, 31, 32, N-1) so CPU ref stays fast.
    std::vector<int> check_rows;
    if (N <= 260) {
        check_rows.resize(N);
        for (int i = 0; i < N; ++i) check_rows[i] = i;
    } else {
        for (int i = 0; i < 36; ++i) check_rows.push_back(i);
        for (int i = N - 20; i < N; ++i) check_rows.push_back(i);
        for (int i = 64; i < N - 20; i += 63) check_rows.push_back(i);
    }
    std::vector<double> scores(N);
    for (int h = 0; h < H; ++h) {
        for (int i : check_rows) {
            double mx = -1e30;
            for (int j = 0; j < N; ++j) {
                double s = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += (double) f16_to_f32(pq[(size_t) i * D + h * HD + d]) *
                         (double) f16_to_f32(pk[(size_t) j * D + h * HD + d]);
                }
                scores[j] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int j = 0; j < N; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int j = 0; j < N; ++j) acc += scores[j] * (double) f16_to_f32(pv[(size_t) j * D + h * HD + d]);
                const double ref = acc / sum;
                const double got = got_ptr[(size_t) i * D + h * HD + d];
                const double diff = std::fabs(got - ref);
                worst = std::max(worst, diff);
                if (!std::isfinite(got) || diff > 2e-3 + 2e-3 * std::fabs(ref)) ++bad;
            }
        }
    }
    std::printf("vk_flash_attn_mma (N=%d H=%d HD=%d%s): %d mismatches, max err %.6g\n",
                N, H, HD, scaled ? "" : " unscaled", bad, worst);
    if (bad) ++g_fail;
}

// Tiny GGUF writer to exercise VitGpu::load + VitGpu::encode end-to-end against VitRef.
struct GgufWriter {
    std::vector<unsigned char> b;
    template <class T> void put(T v) { const unsigned char* p = (const unsigned char*) &v; b.insert(b.end(), p, p + sizeof v); }
    void str(const std::string& s) { put<uint64_t>(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const void* p, size_t n) { b.insert(b.end(), (const unsigned char*) p, (const unsigned char*) p + n); }
    void pad32() { while (b.size() % 32) b.push_back(0); }
};

void test_vit_gpu_e2e() {
    // Tiny Qwen3VL tower: 2 layers, D=144 (H=2, HD=72), F=256, patch=16, merge=2, pos_grid=4, out=128
    const int L = 2, D = 144, H = 2, HD = 72, F = 256, P = 16, G = 4, OUT = 128, M_IN = 4 * D, M_HID = 256;
    const int K0 = 3 * P * P;
    struct TSpec { std::string name; std::vector<int64_t> ne; uint32_t type; std::vector<float> vals; };
    Rng rng{77777u};
    auto vec_f = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.next() * sc;
        return v;
    };
    auto ones_f = [&](size_t n) {
        std::vector<float> v(n, 1.0f);
        for (size_t i = 0; i < n; ++i) v[i] += rng.next() * 0.05f;
        return v;
    };
    std::vector<TSpec> ts;
    auto add_f32 = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_F32, std::move(v)}); };
    auto add_f16 = [&](const std::string& n, std::vector<int64_t> ne, std::vector<float> v) { ts.push_back({n, ne, GT_F16, std::move(v)}); };
    add_f32("v.patch_embd.weight", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.weight.1", {P, P, 3, D}, vec_f((size_t) K0 * D, 0.05f));
    add_f32("v.patch_embd.bias", {D}, vec_f(D, 0.05f));
    add_f32("v.position_embd.weight", {D, G * G}, vec_f((size_t) G * G * D, 0.05f));
    add_f32("v.post_ln.weight", {D}, ones_f(D));
    add_f32("v.post_ln.bias", {D}, vec_f(D, 0.02f));
    add_f16("mm.0.weight", {M_IN, M_HID}, vec_f((size_t) M_IN * M_HID, 0.04f));
    add_f32("mm.0.bias", {M_HID}, vec_f(M_HID, 0.02f));
    add_f16("mm.2.weight", {M_HID, OUT}, vec_f((size_t) M_HID * OUT, 0.04f));
    add_f32("mm.2.bias", {OUT}, vec_f(OUT, 0.02f));
    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add_f32(p + "ln1.weight", {D}, ones_f(D));
        add_f32(p + "ln1.bias", {D}, vec_f(D, 0.02f));
        add_f32(p + "ln2.weight", {D}, ones_f(D));
        add_f32(p + "ln2.bias", {D}, vec_f(D, 0.02f));
        add_f16(p + "attn_qkv.weight", {D, 3 * D}, vec_f((size_t) 3 * D * D, 0.05f));
        add_f32(p + "attn_qkv.bias", {3 * D}, vec_f(3 * D, 0.02f));
        add_f16(p + "attn_out.weight", {D, D}, vec_f((size_t) D * D, 0.05f));
        add_f32(p + "attn_out.bias", {D}, vec_f(D, 0.02f));
        add_f16(p + "ffn_up.weight", {D, F}, vec_f((size_t) F * D, 0.05f));
        add_f32(p + "ffn_up.bias", {F}, vec_f(F, 0.02f));
        add_f16(p + "ffn_down.weight", {F, D}, vec_f((size_t) D * F, 0.05f));
        add_f32(p + "ffn_down.bias", {D}, vec_f(D, 0.02f));
    }

    GgufWriter w;
    w.raw("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(14);
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.put<uint32_t>(8); w.str(v); };
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.put<uint32_t>(4); w.put<uint32_t>(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.put<uint32_t>(6); w.put<float>(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.put<uint32_t>(7); w.put<uint8_t>(v ? 1 : 0); };
    kv_str("general.architecture", "clip");
    kv_bool("clip.has_vision_encoder", true);
    kv_bool("clip.use_gelu", true);
    kv_str("clip.projector_type", "qwen3vl_merger");
    kv_u32("clip.vision.block_count", L);
    kv_u32("clip.vision.embedding_length", D);
    kv_u32("clip.vision.attention.head_count", H);
    kv_u32("clip.vision.feed_forward_length", F);
    kv_u32("clip.vision.patch_size", P);
    kv_u32("clip.vision.spatial_merge_size", 2);
    kv_u32("clip.vision.image_size", P * G);
    kv_u32("clip.vision.projection_dim", OUT);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_f32("clip.vision.rope_freq_base", 10000.0f);

    uint64_t off = 0;
    for (const auto& t : ts) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) w.put<uint64_t>((uint64_t) d);
        w.put<uint32_t>(t.type);
        w.put<uint64_t>(off);
        const uint64_t nb = t.vals.size() * (t.type == GT_F32 ? 4ULL : 2ULL);
        off += (nb + 31ULL) / 32ULL * 32ULL;
    }
    w.pad32();
    for (const auto& t : ts) {
        if (t.type == GT_F32) {
            w.raw(t.vals.data(), t.vals.size() * 4);
        } else {
            for (float v : t.vals) w.put<uint16_t>(f32_to_f16(v));
        }
        w.pad32();
    }

    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                             "/strata_vit_metal_e2e_" + std::to_string((long) getpid()) + ".gguf";
    FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    if (fp) { std::fwrite(w.b.data(), 1, w.b.size(), fp); std::fclose(fp); }

    Gguf gg;
    VitGeometry geo;
    std::string err;
    CHECK(gg.open(path, err));
    CHECK(vit_geometry_from_gguf(gg, geo, err));
    if (g_fail) { std::remove(path.c_str()); return; }

    PreparedImage img;
    img.w = 128;  // 8x8 patches = 64 patches (non-trivial multi-tile attention)
    img.h = 128;
    img.chw.resize((size_t) 3 * img.w * img.h);
    for (size_t i = 0; i < img.chw.size(); ++i) img.chw[i] = rng.next() * 0.5f;

    VitRef ref;
    VitGpu gpu;
    CHECK(ref.load(gg, geo, err));
    CHECK(gpu.load(gg, geo, 0, 64, err));
    std::vector<float> ref_rows, gpu_rows;
    int rnx = 0, rny = 0, gnx = 0, gny = 0;
    CHECK(ref.encode(img, 2, ref_rows, rnx, rny, err));
    CHECK(gpu.encode(img, gpu_rows, gnx, gny, err));
    CHECK(rnx == gnx && rny == gny && ref_rows.size() == gpu_rows.size());
    if (ref_rows.size() == gpu_rows.size() && !ref_rows.empty()) {
        const double cos = cosine(ref_rows.data(), gpu_rows.data(), ref_rows.size());
        double max_d = 0.0;
        for (size_t i = 0; i < ref_rows.size(); ++i) max_d = std::max(max_d, (double) std::fabs(ref_rows[i] - gpu_rows[i]));
        std::printf("VitGpu synthetic E2E (64 patches, HD=72, NO_MPP=%s): cosine=%.8f max_diff=%.6g\n",
                    std::getenv("STRATA_VIT_NO_MPP") ? "1" : "unset", cos, max_d);
        CHECK(cos > 0.9999 && max_d < 1e-2);
    }
    std::remove(path.c_str());
}

void run_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib31) {
    // Qwen3.6/3.8 1024-token vision equivalent: N=4096, D=1152, H=16, HD=72, F=4304, 27 layers.
    const int N = 4096, D = 1152, H = 16, HD = 72, F = 4304, LAYERS = 27;
    const size_t n_nd = (size_t) N * D;
    const size_t n_nf = (size_t) N * F;

    id<MTLBuffer> bq = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:n_nd * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ba = [dev newBufferWithLength:n_nd * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bf = [dev newBufferWithLength:n_nf * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::max((size_t) N * 3 * D, n_nf) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_qkv = [dev newBufferWithLength:(size_t) 3 * D * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_o   = [dev newBufferWithLength:(size_t) D * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_up  = [dev newBufferWithLength:(size_t) F * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_dn  = [dev newBufferWithLength:(size_t) D * F * 2 options:MTLResourceStorageModeShared];

    auto fill_h = [](id<MTLBuffer> b, float sc, uint32_t seed) {
        Rng rng{seed};
        uint16_t* p = (uint16_t*) [b contents];
        const size_t n = [b length] / 2;
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16(rng.next() * sc);
    };
    fill_h(bq, 1.0f / std::sqrt((float) HD), 11u);
    fill_h(bk, 0.5f, 22u);
    fill_h(bv, 0.5f, 33u);
    fill_h(ba, 0.5f, 44u);
    fill_h(bf, 0.5f, 55u);
    fill_h(w_qkv, 0.1f, 66u);
    fill_h(w_o, 0.1f, 77u);
    fill_h(w_up, 0.1f, 88u);
    fill_h(w_dn, 0.1f, 99u);

    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const ViTFlashArgs fa{N, D, H, HD};

    auto time_fa = [&](id<MTLComputePipelineState> pipe, MTLSize grid, NSUInteger th, int layers) -> double {
        if (!pipe) return -1.0;
        // 1-layer warmup
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bo offset:0 atIndex:3];
            [enc setBytes:&fa length:sizeof fa atIndex:15];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&fa length:sizeof fa atIndex:15];
        for (int il = 0; il < layers; ++il) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    };

    auto time_gemms = [&](id<MTLComputePipelineState> pipe, int tm, int layers) -> double {
        if (!pipe) return -1.0;
        auto encode_layer = [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pipe];
            auto disp = [&](id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t K, uint32_t O) {
                const GemmArgs a{M, K, O, K, K, O, 0, 0, 0};
                [enc setBuffer:X offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof a atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake((O + 63) / 64, (M + tm - 1) / tm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            disp(ba, w_qkv, by, N, D, 3 * D);
            disp(ba, w_o, by, N, D, D);
            disp(ba, w_up, by, N, D, F);
            disp(bf, w_dn, by, N, F, D);
        };
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_layer(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int il = 0; il < layers; ++il) encode_layer(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return now_ms() - t0;
    };

    id<MTLComputePipelineState> p_fa_scalar = make_pipe(dev, lib31, "vk_flash_attn");
    id<MTLComputePipelineState> p_fa_mma80 = make_pipe(dev, lib31, "vk_flash_attn_mma_80");
    id<MTLComputePipelineState> p_fa_mma = make_pipe(dev, lib31, "vk_flash_attn_mma");
    id<MTLComputePipelineState> p_gemm_f16 = make_pipe(dev, lib31, "vk_gemm_f16");

    std::printf("=== Synthetic ViT Benchmark on %s (N=%d D=%d H=%d HD=%d F=%d, %d layers) ===\n",
                [[dev name] UTF8String], N, D, H, HD, F, LAYERS);

    const double ms_fa_scalar_3 = time_fa(p_fa_scalar, MTLSizeMake((N + 7) / 8, H, 1), 256, 3);
    const double ms_fa_scalar_27 = (ms_fa_scalar_3 > 0) ? (ms_fa_scalar_3 * 9.0) : -1.0;
    const double ms_fa_mma80_27 = time_fa(p_fa_mma80, MTLSizeMake((N + 31) / 32, H, 1), 128, LAYERS);
    const double ms_fa_mma_27 = time_fa(p_fa_mma, MTLSizeMake((N + 31) / 32, H, 1), 128, LAYERS);
    const double ms_gemm_27 = time_gemms(p_gemm_f16, 64, LAYERS);

    std::printf("vk_flash_attn (scalar):        3 layers = %.1f ms -> 27 layers est = %.1f ms\n", ms_fa_scalar_3, ms_fa_scalar_27);
    if (ms_fa_mma80_27 >= 0.0) {
        std::printf("vk_flash_attn_mma_80 (M3 MMA): 27 layers = %.1f ms (%.2fx vs scalar FA)\n",
                    ms_fa_mma80_27, ms_fa_scalar_27 / std::max(ms_fa_mma80_27, 1e-6));
    }
    if (ms_fa_mma_27 >= 0.0) {
        std::printf("vk_flash_attn_mma (M3 MMA):    27 layers = %.1f ms (%.2fx vs scalar FA)\n",
                    ms_fa_mma_27, ms_fa_scalar_27 / std::max(ms_fa_mma_27, 1e-6));
    }
    std::printf("vk_gemm_f16 (4 matmuls):       27 layers = %.1f ms\n", ms_gemm_27);
    const double best_fa = (ms_fa_mma80_27 >= 0.0) ? ms_fa_mma80_27 : ms_fa_mma_27;
    if (best_fa >= 0.0) {
        std::printf("Metal 3 MMA total (FA+GEMM, 27 layers): %.1f ms (vs scalar FA + GEMM = %.1f ms)\n",
                    best_fa + ms_gemm_27, ms_fa_scalar_27 + ms_gemm_27);
    }

    // Optional Metal 4 MPP reference if supported and not suppressed
    if (std::getenv("STRATA_VIT_NO_MPP") == nullptr) {
        bool metal4 = false;
        if (@available(macOS 26.0, *)) metal4 = [dev supportsFamily:MTLGPUFamilyMetal4];
        if (metal4) {
            MTLCompileOptions* o = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeSafe;
            NSError* err = nil;
            id<MTLLibrary> lib_mpp = [dev newLibraryWithSource:[NSString stringWithUTF8String:kVitMetalMppSrc] options:o error:&err];
            if (lib_mpp) {
                id<MTLComputePipelineState> p_vm_fa = make_pipe(dev, lib_mpp, "vm_flash_attn_128");
                id<MTLComputePipelineState> p_vm_gemm = make_pipe(dev, lib_mpp, "vm_gemm_f16_128");
                const double ms_mpp_fa = time_fa(p_vm_fa, MTLSizeMake((N + 15) / 16, H, 1), 64, LAYERS);
                const double ms_mpp_gemm = time_gemms(p_vm_gemm, 128, LAYERS);
                std::printf("Metal 4 MPP reference:      FA 27L = %.1f ms, GEMM 27L = %.1f ms, total = %.1f ms\n",
                            ms_mpp_fa, ms_mpp_gemm, ms_mpp_fa + ms_mpp_gemm);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool bench = false;
        bool bench_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) bench = true;
            if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; bench_only = true; }
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (!dev) return 1;
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // 1. Explicit Metal 3.1 compile gate on vit_metal.metal
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib31 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kVitMetalSrc] options:o error:&err];
        if (!lib31) {
            std::fprintf(stderr, "FAIL vit_metal.metal MSL 3.1 compile: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }
        std::printf("vit_metal.metal MSL 3.1 compile gate: OK (%s)\n", [[dev name] UTF8String]);

        if (!bench_only) {
            id<MTLComputePipelineState> p_f16 = make_pipe(dev, lib31, "vk_gemm_f16");
            id<MTLComputePipelineState> p_s   = make_pipe(dev, lib31, "vk_gemm_s");
            id<MTLComputePipelineState> p_pv  = make_pipe(dev, lib31, "vk_gemm_pv");
            id<MTLComputePipelineState> p_fa   = make_pipe(dev, lib31, "vk_flash_attn_mma");
            id<MTLComputePipelineState> p_fa80 = make_pipe(dev, lib31, "vk_flash_attn_mma_80");

            // 2. vk_gemm_f16, vk_gemm_s, vk_gemm_pv parity (aligned, odd, batched, unaligned strides)
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 aligned",   false, false, 128, 128, 128, 128, 128, 128, 1, 101u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 odd",       false, false,  70, 100,  90, 104, 104,  96, 2, 102u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 unaligned", false, false,  37,  53,  67,  55,  57,  71, 2, 103u);
            test_gemm_case(dev, q, p_f16, "vk_gemm_f16 tiny",      false, false,   1,  17,   3,  17,  17,   3, 1, 104u);

            test_gemm_case(dev, q, p_s,   "vk_gemm_s odd",         false, true,   70,  72,  90, 144, 144,  96, 2, 201u);
            test_gemm_case(dev, q, p_s,   "vk_gemm_s unaligned",   false, true,   33,  68,  77,  70,  70,  79, 2, 202u);

            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv aligned",    true,  false, 128, 128, 128, 128, 128, 128, 1, 301u);
            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv odd",        true,  false,  70, 100,  72, 104, 144, 144, 2, 302u);
            test_gemm_case(dev, q, p_pv,  "vk_gemm_pv unaligned",  true,  false,  33,  77,  68,  79,  70,  70, 2, 303u);

            // 3. vk_flash_attn_mma parity (aligned & odd N, HD = 64, 68, 72, 80, 96, 128, scaled & unscaled)
            test_flash_case(dev, q, p_fa,    1, 2,  64, true,  401u);
            test_flash_case(dev, q, p_fa,    7, 2,  72, true,  402u);
            test_flash_case(dev, q, p_fa,   32, 2,  64, true,  403u);
            test_flash_case(dev, q, p_fa,   70, 2,  64, true,  404u);
            test_flash_case(dev, q, p_fa,   70, 2,  68, true,  405u);
            test_flash_case(dev, q, p_fa,   70, 2,  72, true,  406u);
            test_flash_case(dev, q, p_fa,   70, 2,  80, true,  407u);
            test_flash_case(dev, q, p_fa,   70, 2, 128, true,  408u);
            test_flash_case(dev, q, p_fa,  257, 4,  72, true,  409u);
            test_flash_case(dev, q, p_fa,  257, 2,  80, true,  410u);
            test_flash_case(dev, q, p_fa,  257, 2, 128, true,  411u);
            test_flash_case(dev, q, p_fa, 1024, 2,  72, true,  412u);
            test_flash_case(dev, q, p_fa, 1024, 2, 128, true,  413u);
            test_flash_case(dev, q, p_fa,  100, 2,  72, false, 414u);
            test_flash_case(dev, q, p_fa80,  7, 2,  72, true,  415u);
            test_flash_case(dev, q, p_fa80, 70, 2,  64, true,  416u);
            test_flash_case(dev, q, p_fa80, 70, 2,  68, true,  417u);
            test_flash_case(dev, q, p_fa80, 70, 2,  72, true,  418u);
            test_flash_case(dev, q, p_fa80, 70, 2,  80, true,  419u);
            test_flash_case(dev, q, p_fa80, 257, 4, 72, true,  420u);
            test_flash_case(dev, q, p_fa80, 1024, 2, 72, true, 421u);

            // 4. Synthetic end-to-end VitGpu vs VitRef check
            test_vit_gpu_e2e();
        }

        if (bench) {
            run_bench(dev, q, lib31);
        }

        std::printf(g_fail ? "strata-vision-own-metal-test: %d FAILED\n" : "strata-vision-own-metal-test: ok\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
