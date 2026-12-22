// src/poly/nanbeige_dflash2_test.cpp - unit and end-to-end tests for non-multiple-of-4 GQA (gqa=6) +
// ring_window_fallback in DFlash2Drafter and Nanbeige4.3 DFlash2 speculative decoding integration.
//
// Builds synthetic safetensors + GGUF v3 fixtures in a temporary directory and deletes them on exit; no model
// downloads needed.  Exit 0: all checks passed; 77: no GPU device available.
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "nanbeige.hpp"
#include "regression_fixture.hpp"
#include "runtime.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace strata::poly;
using test::ScopedEnv;
using test::TempDir;
namespace fs = std::filesystem;

int g_checks = 0;
int g_failed = 0;

void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        frac = (frac | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((frac + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((frac + 0x1000u) >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign;
        } else {
            float v = std::ldexp((float) frac, -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &u, 4);
    return out;
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src) {
    if (src.size() % 32 != 0) throw std::logic_error("quantize_q8_0: size must be a multiple of 32");
    const size_t nb = src.size() / 32;
    std::vector<uint8_t> raw(nb * 34, 0);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const float d = amax / 127.0f;
        const uint16_t d16 = f32_to_f16(d);
        const float df = f16_to_f32(d16);
        const float id = df != 0.f ? 1.0f / df : 0.f;
        uint8_t* dst = raw.data() + b * 34;
        std::memcpy(dst, &d16, 2);
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lround(src[b * 32 + j] * id);
            q = std::clamp(q, -127, 127);
            dst[2 + j] = (uint8_t) (int8_t) q;
        }
    }
    return raw;
}

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0));
    }
};

struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

void write_safetensors(const fs::path& path, const std::vector<StTensor>& list) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& t = list[i];
        const uint64_t bytes = (uint64_t) t.bf16.size() * 2u;
        if (i) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
    const uint64_t hlen = (uint64_t) hs.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write safetensors: " + path.string());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), (std::streamsize) hs.size());
    for (const auto& t : list) {
        f.write(reinterpret_cast<const char*>(t.bf16.data()), (std::streamsize) (t.bf16.size() * 2u));
    }
    f.flush();
    if (!f) throw std::runtime_error("failed writing safetensors: " + path.string());
}

class LocalGgufWriter {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;

    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b;
        put_u32(b, v);
        kv_.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b;
        put_f32(b, v);
        kv_.push_back({k, 6u, std::move(b)});
    }
    void add_bool(const std::string& k, bool v) { kv_.push_back({k, 7u, {uint8_t(v ? 1 : 0)}}); }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<uint8_t>& raw) {
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, raw});
    }

    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_start = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_start, 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty()) {
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            }
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing GGUF: " + path.string());
    }

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;

    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

// ============================================================================
// Pure CPU FP64 Reference for DFlash2 (arbitrary GQA, sliding window, NeoX RoPE)
// ============================================================================

struct Df2CpuRef {
    int N = 512;
    int L = 2;
    int NH = 12;
    int NKV = 2;
    int HD = 128;
    int I = 1024;
    int V = 64;
    int B = 8;
    int win = 2048;
    int ks = 2;
    int grp = 16;
    int rank = 256;
    int topk = 16;
    int mask_id = 63;
    bool is_causal = false;
    bool use_swa = false;
    double theta = 120000000.0;
    double eps = 1e-5;
    std::vector<int> taps{0, 2};

    std::unordered_map<std::string, std::vector<double>> w;
    std::vector<double> embed;  // [V][N]
    std::vector<double> head;   // [V][N]

    static void rms(const double* x, const double* g, double* y, int rows, int d, double eps) {
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int i = 0; i < d; ++i) ss += x[(size_t) r * d + i] * x[(size_t) r * d + i];
            const double sc = 1.0 / std::sqrt(ss / (double) d + eps);
            for (int i = 0; i < d; ++i) y[(size_t) r * d + i] = x[(size_t) r * d + i] * sc * g[i];
        }
    }

    static void matmul(const double* x, const std::vector<double>& W, double* y, int rows, int n_in, int n_out) {
        for (int r = 0; r < rows; ++r) {
            const double* xr = x + (size_t) r * n_in;
            for (int o = 0; o < n_out; ++o) {
                const double* wr = W.data() + (size_t) o * n_in;
                double s = 0.0;
                for (int k = 0; k < n_in; ++k) s += wr[k] * xr[k];
                y[(size_t) r * n_out + o] = s;
            }
        }
    }

    void rope_neox_inplace(double* x, int rows, int heads, const std::vector<int>& pos) const {
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                double* v = x + ((size_t) r * heads + h) * HD;
                for (int i = 0; i < HD / 2; ++i) {
                    const double inv = std::pow(theta, -(double) (2 * i) / (double) HD);
                    const double ang = (double) pos[(size_t) r] * inv;
                    const double c = std::cos(ang);
                    const double s = std::sin(ang);
                    const double a = v[i];
                    const double b = v[i + HD / 2];
                    v[i] = a * c - b * s;
                    v[i + HD / 2] = b * c + a * s;
                }
            }
        }
    }

    void conv(const double* x, const double* dyn, int dyn_stride, const double* base, int side, const double* resid,
              double* out, int rows) const {
        const int groups = N / grp;
        const int dyn_off = side * ks * groups;
        const double* bside = base + (size_t) side * ks * N;
        for (int b = 0; b < rows; ++b) {
            for (int c = 0; c < N; ++c) {
                double acc = resid ? resid[(size_t) b * N + c] : 0.0;
                for (int o = 0; o < ks; ++o) {
                    if (b - o < 0) continue;
                    const double k = bside[(size_t) o * N + c] + dyn[(size_t) b * dyn_stride + dyn_off + o * groups + c / grp];
                    acc += k * x[(size_t) (b - o) * N + c];
                }
                out[(size_t) b * N + c] = acc;
            }
        }
    }

    // Runs block forward at anchor position `s`, given context taps for positions `[ctx_pos0, ctx_pos0 + n_ctx)`
    // where `ctx_pos0 + n_ctx == s`.
    void run_at(const std::vector<float>& ctx_taps_f32, int ctx_pos0, int n_ctx, int s, int anchor, int eff_win,
                std::vector<double>& fn_out, std::vector<int32_t>& drafts_out) const {
        const int tap_n = (int) taps.size() * N;
        const int HQ = NH * HD;
        const int KV = NKV * HD;
        const int dyn_stride = 2 * ks * (N / grp);
        const int gqa = NH / NKV;

        const int lo = (eff_win > 0 && s - (eff_win - 1) > 0) ? (s - (eff_win - 1)) : 0;
        const int c_start = std::max(0, lo - ctx_pos0);
        const int c_len = n_ctx - c_start;

        std::vector<double> ctx_taps((size_t) c_len * tap_n);
        for (int r = 0; r < c_len; ++r) {
            for (int i = 0; i < tap_n; ++i) {
                ctx_taps[(size_t) r * tap_n + i] = (double) ctx_taps_f32[(size_t) (c_start + r) * tap_n + i];
            }
        }
        std::vector<double> fcy((size_t) c_len * N), hctx((size_t) c_len * N);
        if (c_len > 0) {
            matmul(ctx_taps.data(), w.at("fc.weight"), fcy.data(), c_len, tap_n, N);
            rms(fcy.data(), w.at("hidden_norm.weight").data(), hctx.data(), c_len, N, eps);
        }
        std::vector<int> cpos((size_t) c_len);
        for (int r = 0; r < c_len; ++r) cpos[(size_t) r] = ctx_pos0 + c_start + r;

        std::vector<std::vector<double>> Kc((size_t) L), Vc((size_t) L);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".self_attn.";
            Kc[(size_t) l].resize((size_t) c_len * KV);
            Vc[(size_t) l].resize((size_t) c_len * KV);
            if (c_len > 0) {
                matmul(hctx.data(), w.at(p + "k_proj.weight"), Kc[(size_t) l].data(), c_len, N, KV);
                matmul(hctx.data(), w.at(p + "v_proj.weight"), Vc[(size_t) l].data(), c_len, N, KV);
                rms(Kc[(size_t) l].data(), w.at(p + "k_norm.weight").data(), Kc[(size_t) l].data(), c_len * NKV, HD, eps);
                rope_neox_inplace(Kc[(size_t) l].data(), c_len, NKV, cpos);
            }
        }

        std::vector<double> h((size_t) B * N);
        std::copy(embed.begin() + (size_t) anchor * N, embed.begin() + (size_t) (anchor + 1) * N, h.begin());
        for (int b = 1; b < B; ++b) {
            std::copy(embed.begin() + (size_t) mask_id * N, embed.begin() + (size_t) (mask_id + 1) * N,
                      h.begin() + (size_t) b * N);
        }
        std::vector<int> bpos((size_t) B);
        for (int b = 0; b < B; ++b) bpos[(size_t) b] = s + b;

        const int nkeys = c_len + B;
        std::vector<double> xn((size_t) B * N), xc((size_t) B * N), dyn((size_t) B * dyn_stride);
        std::vector<double> q((size_t) B * HQ), k((size_t) B * KV), v((size_t) B * KV), ao((size_t) B * HQ), o((size_t) B * N);
        std::vector<double> gate((size_t) B * I), up((size_t) B * I), swi((size_t) B * I), mlp((size_t) B * N);

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            rms(h.data(), w.at(p + "input_layernorm.weight").data(), xn.data(), B, N, eps);
            matmul(xn.data(), w.at(p + "attention_conv.kernel_projection.weight"), dyn.data(), B, N, dyn_stride);
            conv(xn.data(), dyn.data(), dyn_stride, w.at(p + "attention_conv.base_kernel").data(), 0, nullptr, xc.data(), B);
            matmul(xc.data(), w.at(p + "self_attn.q_proj.weight"), q.data(), B, N, HQ);
            matmul(xc.data(), w.at(p + "self_attn.k_proj.weight"), k.data(), B, N, KV);
            matmul(xc.data(), w.at(p + "self_attn.v_proj.weight"), v.data(), B, N, KV);
            rms(q.data(), w.at(p + "self_attn.q_norm.weight").data(), q.data(), B * NH, HD, eps);
            rms(k.data(), w.at(p + "self_attn.k_norm.weight").data(), k.data(), B * NKV, HD, eps);
            rope_neox_inplace(q.data(), B, NH, bpos);
            rope_neox_inplace(k.data(), B, NKV, bpos);

            const double scale = 1.0 / std::sqrt((double) HD);
            for (int r = 0; r < B; ++r) {
                for (int qh = 0; qh < NH; ++qh) {
                    const int kvh = qh / gqa;
                    const double* qr = q.data() + ((size_t) r * NH + qh) * HD;
                    std::vector<double> sc((size_t) nkeys, -1e300);
                    double mx = -1e300;
                    for (int ki = 0; ki < nkeys; ++ki) {
                        bool ok = true;
                        const double* kr = nullptr;
                        if (ki < c_len) {
                            const int kp = cpos[(size_t) ki];
                            if (eff_win > 0 && kp <= s + r - eff_win) ok = false;
                            kr = Kc[(size_t) l].data() + ((size_t) ki * NKV + kvh) * HD;
                        } else {
                            if (is_causal && (ki - c_len) > r) ok = false;
                            kr = k.data() + ((size_t) (ki - c_len) * NKV + kvh) * HD;
                        }
                        if (!ok) continue;
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += qr[d] * kr[d];
                        sc[(size_t) ki] = dot * scale;
                        mx = std::max(mx, sc[(size_t) ki]);
                    }
                    double sum = 0.0;
                    std::vector<double> probs((size_t) nkeys, 0.0);
                    for (int ki = 0; ki < nkeys; ++ki) {
                        if (sc[(size_t) ki] > -1e200) {
                            probs[(size_t) ki] = std::exp(sc[(size_t) ki] - mx);
                            sum += probs[(size_t) ki];
                        }
                    }
                    double* out_h = ao.data() + ((size_t) r * NH + qh) * HD;
                    std::fill(out_h, out_h + HD, 0.0);
                    for (int ki = 0; ki < nkeys; ++ki) {
                        if (probs[(size_t) ki] == 0.0) continue;
                        const double pv = probs[(size_t) ki] / sum;
                        const double* vr = (ki < c_len) ? (Vc[(size_t) l].data() + ((size_t) ki * NKV + kvh) * HD)
                                                        : (v.data() + ((size_t) (ki - c_len) * NKV + kvh) * HD);
                        for (int d = 0; d < HD; ++d) out_h[d] += pv * vr[d];
                    }
                }
            }

            matmul(ao.data(), w.at(p + "self_attn.o_proj.weight"), o.data(), B, HQ, N);
            std::vector<double> h_next((size_t) B * N);
            conv(o.data(), dyn.data(), dyn_stride, w.at(p + "attention_conv.base_kernel").data(), 1, h.data(),
                 h_next.data(), B);
            h = std::move(h_next);

            rms(h.data(), w.at(p + "post_attention_layernorm.weight").data(), xn.data(), B, N, eps);
            matmul(xn.data(), w.at(p + "mlp_conv.kernel_projection.weight"), dyn.data(), B, N, dyn_stride);
            conv(xn.data(), dyn.data(), dyn_stride, w.at(p + "mlp_conv.base_kernel").data(), 0, nullptr, xc.data(), B);
            matmul(xc.data(), w.at(p + "mlp.gate_proj.weight"), gate.data(), B, N, I);
            matmul(xc.data(), w.at(p + "mlp.up_proj.weight"), up.data(), B, N, I);
            for (size_t i = 0; i < (size_t) B * I; ++i) {
                swi[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
            }
            matmul(swi.data(), w.at(p + "mlp.down_proj.weight"), mlp.data(), B, I, N);
            h_next.resize((size_t) B * N);
            conv(mlp.data(), dyn.data(), dyn_stride, w.at(p + "mlp_conv.base_kernel").data(), 1, h.data(),
                 h_next.data(), B);
            h = std::move(h_next);
        }

        fn_out.resize((size_t) B * N);
        rms(h.data(), w.at("norm.weight").data(), fn_out.data(), B, N, eps);

        // Candidate selector on rows 1..B-1
        const int nd = B - 1;
        std::vector<double> hsel((size_t) nd * rank);
        matmul(fn_out.data() + N, w.at("candidate_selector.hidden_projection.weight"), hsel.data(), nd, N, rank);
        std::vector<double> logits((size_t) nd * V);
        matmul(fn_out.data() + N, head, logits.data(), nd, N, V);

        const auto& pred_cb = w.at("candidate_selector.predecessor_codebook");
        const auto& succ_cb = w.at("candidate_selector.successor_codebook");
        drafts_out.resize((size_t) nd);
        int prev = anchor;
        for (int i = 0; i < nd; ++i) {
            std::vector<int> idx((size_t) V);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) {
                const double la = logits[(size_t) i * V + a];
                const double lb = logits[(size_t) i * V + b];
                return la > lb || (la == lb && a < b);
            });
            int best_tok = idx[0];
            double best_sc = -1e300;
            for (int j = 0; j < topk; ++j) {
                const int t = idx[(size_t) j];
                double acc = 0.0;
                for (int k = 0; k < rank; ++k) {
                    acc += pred_cb[(size_t) prev * rank + k] * hsel[(size_t) i * rank + k] *
                           succ_cb[(size_t) t * rank + k];
                }
                const double sc = logits[(size_t) i * V + t] + acc;
                if (sc > best_sc || (sc == best_sc && t < best_tok)) {
                    best_sc = sc;
                    best_tok = t;
                }
            }
            drafts_out[(size_t) i] = best_tok;
            prev = best_tok;
        }
    }
};

void build_synthetic_df2(const fs::path& dir, Df2CpuRef& ref, uint64_t seed, bool emit_is_causal = true) {
    fs::create_directories(dir);
    Rng rng(seed);
    std::vector<StTensor> tensors;

    auto make_w = [&](const std::string& name, std::vector<int64_t> shape, float lo, float hi) {
        int64_t nel = 1;
        for (int64_t d : shape) nel *= d;
        std::vector<uint16_t> bf((size_t) nel);
        std::vector<double> f64((size_t) nel);
        for (int64_t i = 0; i < nel; ++i) {
            const uint16_t b = f32_to_bf16(rng.uniform(lo, hi));
            bf[(size_t) i] = b;
            f64[(size_t) i] = (double) bf16_to_f32(b);
        }
        ref.w[name] = std::move(f64);
        tensors.push_back({name, std::move(shape), std::move(bf)});
    };

    const int N = ref.N;
    const int I = ref.I;
    const int HQ = ref.NH * ref.HD;
    const int KV = ref.NKV * ref.HD;
    const int TAP_N = (int) ref.taps.size() * N;
    const int DYN_R = 2 * ref.ks * (N / ref.grp);

    make_w("fc.weight", {N, TAP_N}, -0.05f, 0.05f);
    make_w("hidden_norm.weight", {N}, 0.8f, 1.2f);
    make_w("norm.weight", {N}, 0.8f, 1.2f);
    make_w("candidate_selector.hidden_projection.weight", {ref.rank, N}, -0.05f, 0.05f);
    make_w("candidate_selector.predecessor_codebook", {ref.V, ref.rank}, -0.15f, 0.15f);
    make_w("candidate_selector.successor_codebook", {ref.V, ref.rank}, -0.15f, 0.15f);

    for (int l = 0; l < ref.L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        make_w(p + "input_layernorm.weight", {N}, 0.8f, 1.2f);
        make_w(p + "post_attention_layernorm.weight", {N}, 0.8f, 1.2f);
        make_w(p + "self_attn.q_norm.weight", {ref.HD}, 0.8f, 1.2f);
        make_w(p + "self_attn.k_norm.weight", {ref.HD}, 0.8f, 1.2f);
        make_w(p + "attention_conv.base_kernel", {4, N}, -0.25f, 0.25f);
        make_w(p + "mlp_conv.base_kernel", {4, N}, -0.25f, 0.25f);
        make_w(p + "attention_conv.kernel_projection.weight", {DYN_R, N}, -0.04f, 0.04f);
        make_w(p + "mlp_conv.kernel_projection.weight", {DYN_R, N}, -0.04f, 0.04f);
        make_w(p + "self_attn.q_proj.weight", {HQ, N}, -0.05f, 0.05f);
        make_w(p + "self_attn.k_proj.weight", {KV, N}, -0.05f, 0.05f);
        make_w(p + "self_attn.v_proj.weight", {KV, N}, -0.05f, 0.05f);
        make_w(p + "self_attn.o_proj.weight", {N, HQ}, -0.05f, 0.05f);
        make_w(p + "mlp.gate_proj.weight", {I, N}, -0.05f, 0.05f);
        make_w(p + "mlp.up_proj.weight", {I, N}, -0.05f, 0.05f);
        make_w(p + "mlp.down_proj.weight", {N, I}, -0.05f, 0.05f);
    }

    write_safetensors(dir / "model.safetensors", tensors);

    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
        << "  \"model_type\": \"qwen3\",\n"
        << "  \"hidden_size\": " << ref.N << ",\n"
        << "  \"num_hidden_layers\": " << ref.L << ",\n"
        << "  \"num_attention_heads\": " << ref.NH << ",\n"
        << "  \"num_key_value_heads\": " << ref.NKV << ",\n"
        << "  \"head_dim\": " << ref.HD << ",\n"
        << "  \"intermediate_size\": " << ref.I << ",\n"
        << "  \"vocab_size\": " << ref.V << ",\n"
        << "  \"block_size\": " << ref.B << ",\n"
        << "  \"use_sliding_window\": " << (ref.use_swa ? "true" : "false") << ",\n"
        << "  \"sliding_window\": " << (ref.use_swa ? std::to_string(ref.win) : std::string("null")) << ",\n";
    if (emit_is_causal) {
        cfg << "  \"is_causal\": " << (ref.is_causal ? "true" : "false") << ",\n";
    }
    cfg << "  \"rope_theta\": " << (long long) std::llround(ref.theta) << ",\n"
        << "  \"rms_norm_eps\": " << ref.eps << ",\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": " << ref.B << ",\n"
        << "    \"mask_token_id\": " << ref.mask_id << ",\n"
        << "    \"conv_kernel_size\": " << ref.ks << ",\n"
        << "    \"conv_group_size\": " << ref.grp << ",\n"
        << "    \"selector_rank\": " << ref.rank << ",\n"
        << "    \"selector_top_k\": " << ref.topk << ",\n"
        << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < ref.taps.size(); ++i) cfg << (i ? ", " : "") << ref.taps[i];
    cfg << "]\n"
        << "  }\n"
        << "}\n";
    std::ofstream cf(dir / "config.json", std::ios::binary | std::ios::trunc);
    cf << cfg.str();
    cf.flush();
    if (!cf) throw std::runtime_error("failed writing config.json");

    ref.embed.resize((size_t) ref.V * N);
    ref.head.resize((size_t) ref.V * N);
    for (size_t i = 0; i < ref.embed.size(); ++i) ref.embed[i] = (double) rng.uniform(-0.3f, 0.3f);
    for (size_t i = 0; i < ref.head.size(); ++i) ref.head[i] = (double) rng.uniform(-0.25f, 0.25f);
}

void build_synthetic_nanbeige(const fs::path& gguf_path, int n_phys, int n_loops, int n_embd, int n_head, int n_kv,
                              int head_dim, int n_ff, int n_vocab, uint64_t seed) {
    Rng rng(seed);
    LocalGgufWriter w;
    w.add_str("general.architecture", "nanbeige");
    w.add_u32("nanbeige.context_length", 4096);
    w.add_u32("nanbeige.embedding_length", (uint32_t) n_embd);
    w.add_u32("nanbeige.block_count", (uint32_t) n_phys);
    w.add_u32("nanbeige.num_loops", (uint32_t) n_loops);
    w.add_bool("nanbeige.skip_loop_final_norm", false);
    w.add_u32("nanbeige.feed_forward_length", (uint32_t) n_ff);
    w.add_u32("nanbeige.attention.head_count", (uint32_t) n_head);
    w.add_u32("nanbeige.attention.head_count_kv", (uint32_t) n_kv);
    w.add_u32("nanbeige.attention.key_length", (uint32_t) head_dim);
    w.add_u32("nanbeige.attention.value_length", (uint32_t) head_dim);
    w.add_f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_u32("nanbeige.rope.dimension_count", (uint32_t) head_dim);
    w.add_f32("nanbeige.rope.freq_base", 120000000.0f);

    auto rand_vec = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(lo, hi);
        return v;
    };

    const int q_dim = n_head * head_dim;
    const int kv_dim = n_kv * head_dim;
    w.add_q8_0_tensor("token_embd.weight", {(uint64_t) n_embd, (uint64_t) n_vocab},
                      quantize_q8_0(rand_vec((size_t) n_vocab * n_embd, -0.3f, 0.3f)));
    w.add_f32_tensor("output_norm.weight", {(uint64_t) n_embd}, rand_vec((size_t) n_embd, 0.85f, 1.15f));
    w.add_q8_0_tensor("output.weight", {(uint64_t) n_embd, (uint64_t) n_vocab},
                      quantize_q8_0(rand_vec((size_t) n_vocab * n_embd, -0.25f, 0.25f)));

    for (int il = 0; il < n_phys; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        w.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) n_embd}, rand_vec((size_t) n_embd, 0.85f, 1.15f));
        w.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) n_embd}, rand_vec((size_t) n_embd, 0.85f, 1.15f));
        w.add_q8_0_tensor(p + "attn_q.weight", {(uint64_t) n_embd, (uint64_t) q_dim},
                          quantize_q8_0(rand_vec((size_t) q_dim * n_embd, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "attn_k.weight", {(uint64_t) n_embd, (uint64_t) kv_dim},
                          quantize_q8_0(rand_vec((size_t) kv_dim * n_embd, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "attn_v.weight", {(uint64_t) n_embd, (uint64_t) kv_dim},
                          quantize_q8_0(rand_vec((size_t) kv_dim * n_embd, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "attn_output.weight", {(uint64_t) q_dim, (uint64_t) n_embd},
                          quantize_q8_0(rand_vec((size_t) n_embd * q_dim, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "ffn_gate.weight", {(uint64_t) n_embd, (uint64_t) n_ff},
                          quantize_q8_0(rand_vec((size_t) n_ff * n_embd, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "ffn_up.weight", {(uint64_t) n_embd, (uint64_t) n_ff},
                          quantize_q8_0(rand_vec((size_t) n_ff * n_embd, -0.06f, 0.06f)));
        w.add_q8_0_tensor(p + "ffn_down.weight", {(uint64_t) n_ff, (uint64_t) n_embd},
                          quantize_q8_0(rand_vec((size_t) n_embd * n_ff, -0.06f, 0.06f)));
    }
    w.write(gguf_path);
}

void compare_hidden(const std::vector<float>& got, const std::vector<double>& ref, float& max_abs, double& cos_sim) {
    max_abs = 0.0f;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = (double) got[i];
        const double r = ref[i];
        max_abs = std::max(max_abs, (float) std::fabs(g - r));
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
}

void test_gqa6_drafter_and_ring_fallback(const fs::path& root) {
    Df2CpuRef ref;
    ref.N = 512;
    ref.L = 2;
    ref.NH = 12;
    ref.NKV = 2;   // GQA = 6 (non-multiple of 4 -> q_tiles = 2)
    ref.HD = 128;
    ref.I = 1024;
    ref.V = 64;
    ref.B = 8;
    ref.use_swa = false;
    ref.is_causal = false;
    ref.theta = 120000000.0;
    ref.eps = 1e-5;
    ref.taps = {0, 2};

    const fs::path df2_dir = root / "df2_gqa6";
    build_synthetic_df2(df2_dir, ref, 0x20260401ull);

    std::vector<float> embed_f32(ref.embed.size());
    std::vector<float> head_f32(ref.head.size());
    for (size_t i = 0; i < ref.embed.size(); ++i) embed_f32[i] = (float) ref.embed[i];
    for (size_t i = 0; i < ref.head.size(); ++i) head_f32[i] = (float) ref.head[i];

    float* d_head = nullptr;
    if (cudaMalloc((void**) &d_head, head_f32.size() * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("cudaMalloc d_head failed");
    }
    struct DevGuard {
        void* p = nullptr;
        ~DevGuard() {
            if (p) cudaFree(p);
        }
    } head_guard{d_head};
    if (cudaMemcpy(d_head, head_f32.data(), head_f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy d_head failed");
    }

    auto bind_drafter = [&](DFlash2Drafter& d, std::string& err) {
        const bool ok_e = d.bind_host_embed(
            [&](int32_t tok, float* out) {
                const int t = (tok >= 0 && tok < ref.V) ? tok : 0;
                std::memcpy(out, embed_f32.data() + (size_t) t * ref.N, (size_t) ref.N * sizeof(float));
            },
            err);
        if (!ok_e) return false;
        return d.bind_head(d_head, 0u /* F32 */, ref.V, {}, err, 1.0f);
    };

    const int tap_n = (int) ref.taps.size() * ref.N;
    const int n_ctx_init = 10;
    const int n_new = 3;
    const int total_ctx = n_ctx_init + n_new;
    const int anchor = 7;

    Rng rng(0x55aa1234ull);
    std::vector<float> h_taps((size_t) total_ctx * tap_n);
    for (float& x : h_taps) x = rng.uniform(-0.4f, 0.4f);

    float* d_taps = nullptr;
    if (cudaMalloc((void**) &d_taps, h_taps.size() * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("cudaMalloc d_taps failed");
    }
    DevGuard taps_guard{d_taps};
    if (cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy d_taps failed");
    }

    std::vector<double> ref_fn;
    std::vector<int32_t> ref_drafts;
    ref.run_at(h_taps, 0, total_ctx, total_ctx, anchor, DFlash2Drafter::kRing - 16, ref_fn, ref_drafts);

    // 1a. Verify GQA=6 parity against CPU FP64 reference across BF16, Q8_0, and Q4_0 (+cb_q4).
    const DFlash2Drafter::WeightQuant quants[3] = {
        DFlash2Drafter::WeightQuant::kBF16,
        DFlash2Drafter::WeightQuant::kQ8_0,
        DFlash2Drafter::WeightQuant::kQ4_0,
    };
    const char* qnames[3] = {"BF16", "Q8_0", "Q4_0"};
    const double min_cos[3] = {0.99995, 0.9990, 0.9600};

    for (int qi = 0; qi < 3; ++qi) {
        DFlash2Drafter d;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = quants[qi];
        opts.codebook_q4 = (quants[qi] == DFlash2Drafter::WeightQuant::kQ4_0);
        opts.ring_window_fallback = true;
        opts.target_n_layer = 4;
        opts.target_n_embd = ref.N;
        opts.target_n_vocab = ref.V;
        std::string err;
        const bool ok_load = d.load(df2_dir.string(), 0, err, opts);
        if (!ok_load) std::fprintf(stderr, "load(%s) err: %s\n", qnames[qi], err.c_str());
        expect(ok_load, (std::string("GQA=6 load(") + qnames[qi] + ", ring_window_fallback=true)").c_str());
        if (!ok_load) continue;

        expect(d.config().use_sliding_window && d.config().sliding_window == DFlash2Drafter::kRing - 16,
               "ring_window_fallback clamps use_sliding_window=false -> sliding_window=2048");
        expect(bind_drafter(d, err), "GQA=6 bind embed+head");
        expect(d.prepare(d.landing(), err), "GQA=6 prepare graphs");
        expect(d.context(d_taps, n_ctx_init, 0, err), "GQA=6 context()");

        if (cudaMemcpy(d.landing(), h_taps.data() + (size_t) n_ctx_init * tap_n,
                       (size_t) n_new * tap_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy landing failed");
        }
        int32_t got_drafts[DFlash2Drafter::kMaxDrafts] = {};
        float got_probs[DFlash2Drafter::kMaxDrafts] = {};
        const bool ok_draft = d.draft(d.landing(), n_new, n_ctx_init, anchor, got_drafts, got_probs, err);
        if (!ok_draft) std::fprintf(stderr, "draft(%s) err: %s\n", qnames[qi], err.c_str());
        expect(ok_draft, (std::string("GQA=6 draft(") + qnames[qi] + ")").c_str());

        std::vector<float> got_fn;
        expect(d.debug_final_hidden(got_fn, err), "GQA=6 debug_final_hidden");
        bool all_finite = true;
        for (float v : got_fn) {
            if (!std::isfinite(v)) {
                all_finite = false;
                break;
            }
        }
        float max_abs = 0.0f;
        double cos_sim = 0.0;
        compare_hidden(got_fn, ref_fn, max_abs, cos_sim);
        std::printf("  GQA=6 %s parity: max_abs=%.6f cos_sim=%.7f\n", qnames[qi], max_abs, cos_sim);
        expect(all_finite && cos_sim >= min_cos[qi], (std::string("GQA=6 hidden parity ") + qnames[qi]).c_str());
        if (quants[qi] == DFlash2Drafter::WeightQuant::kBF16) {
            expect(max_abs < 5e-3f, "GQA=6 BF16 max_abs < 5e-3 vs CPU FP64 reference");
            bool drafts_match = true;
            for (int i = 0; i < ref.B - 1; ++i) {
                if (got_drafts[i] != ref_drafts[(size_t) i]) drafts_match = false;
            }
            expect(drafts_match, "GQA=6 BF16 drafted token IDs match CPU FP64 reference");
        }
    }

    // 1b. Verify ring overflow rejection when ring_window_fallback=false, and exact wrapped math past pos > kRing
    // when ring_window_fallback=true.
    {
        DFlash2Drafter d_strict;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        opts.ring_window_fallback = false;
        std::string err;
        expect(d_strict.load(df2_dir.string(), 0, err, opts), "load(ring_window_fallback=false)");
        expect(!d_strict.config().use_sliding_window, "use_sliding_window remains false when fallback disabled");
        expect(bind_drafter(d_strict, err), "bind strict drafter");
        std::string oob_err;
        expect(!d_strict.context(d_taps, 4, DFlash2Drafter::kRing, oob_err) && !oob_err.empty(),
               "context() past kRing fails cleanly when ring_window_fallback=false");
        int32_t tmp_d[DFlash2Drafter::kMaxDrafts] = {};
        float tmp_p[DFlash2Drafter::kMaxDrafts] = {};
        oob_err.clear();
        expect(!d_strict.draft(nullptr, 0, DFlash2Drafter::kRing + 6, anchor, tmp_d, tmp_p, oob_err) && !oob_err.empty(),
               "draft() past kRing fails cleanly when ring_window_fallback=false");
    }

    {
        // Feed 2104 context tokens (> kRing = 2064) with ring_window_fallback=true and check wrapped sliding-window
        // parity against CPU FP64 reference!
        const int long_n = 2100;
        const int tail_new = 4;
        const int total_long = long_n + tail_new;  // 2104 > 2064
        std::vector<float> long_taps((size_t) total_long * tap_n);
        Rng lrng(0x99887766ull);
        for (float& x : long_taps) x = lrng.uniform(-0.35f, 0.35f);

        const int chunk = 256;
        float* d_chunk = nullptr;
        if (cudaMalloc((void**) &d_chunk, (size_t) chunk * tap_n * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc d_chunk failed");
        }
        DevGuard chunk_guard{d_chunk};

        DFlash2Drafter d_wrap;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        opts.ring_window_fallback = true;
        std::string err;
        expect(d_wrap.load(df2_dir.string(), 0, err, opts), "load BF16 for long-context ring wrap");
        expect(bind_drafter(d_wrap, err), "bind long-context drafter");

        bool ctx_ok = true;
        for (int off = 0; off < long_n; off += chunk) {
            const int m = std::min(chunk, long_n - off);
            if (cudaMemcpy(d_chunk, long_taps.data() + (size_t) off * tap_n,
                           (size_t) m * tap_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("cudaMemcpy d_chunk failed");
            }
            if (!d_wrap.context(d_chunk, m, off, err)) {
                std::fprintf(stderr, "long context(%d, %d) err: %s\n", off, m, err.c_str());
                ctx_ok = false;
                break;
            }
        }
        expect(ctx_ok, "context() ingests 2100 tokens (> kRing=2064) with ring_window_fallback=true");

        if (cudaMemcpy(d_wrap.landing(), long_taps.data() + (size_t) long_n * tap_n,
                       (size_t) tail_new * tap_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy tail landing failed");
        }
        int32_t got_d[DFlash2Drafter::kMaxDrafts] = {};
        float got_p[DFlash2Drafter::kMaxDrafts] = {};
        const bool ok_long_draft = d_wrap.draft(d_wrap.landing(), tail_new, long_n, anchor, got_d, got_p, err);
        if (!ok_long_draft) std::fprintf(stderr, "long draft err: %s\n", err.c_str());
        expect(ok_long_draft, "draft() at pos=2104 (> kRing=2064) succeeds with ring_window_fallback=true");

        std::vector<float> got_fn;
        expect(d_wrap.debug_final_hidden(got_fn, err), "long-context debug_final_hidden");
        std::vector<double> ref_long_fn;
        std::vector<int32_t> ref_long_d;
        ref.run_at(long_taps, 0, total_long, total_long, anchor, DFlash2Drafter::kRing - 16, ref_long_fn, ref_long_d);
        float max_abs = 0.0f;
        double cos_sim = 0.0;
        compare_hidden(got_fn, ref_long_fn, max_abs, cos_sim);
        std::printf("  long-context pos=%d wrap parity: max_abs=%.6f cos_sim=%.7f\n", total_long, max_abs, cos_sim);
        expect(cos_sim > 0.99995 && max_abs < 5e-3f,
               "long-context wrapped ring (>2064) matches 2048-token sliding window CPU FP64 reference");
    }

    // 1c. Config omitting "is_causal" (matching official Nanbeige4.3-3B-Dflash2/config.json) defaults to non-causal
    // (is_causal == false) across all backends and matches CPU FP64 non-causal reference.
    {
        const fs::path omit_dir = root / "df2_gqa6_omit_is_causal";
        Df2CpuRef omit_ref = ref;
        omit_ref.w.clear();
        omit_ref.is_causal = false;
        build_synthetic_df2(omit_dir, omit_ref, 0x20260401ull, /*emit_is_causal=*/false);

        DFlash2Drafter d_omit;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        opts.ring_window_fallback = true;
        std::string err;
        expect(d_omit.load(omit_dir.string(), 0, err, opts), "load config omitting is_causal");
        expect(!d_omit.is_causal() && !d_omit.config().is_causal,
               "omitted is_causal defaults to false (non-causal bidirectional draft block)");
        expect(bind_drafter(d_omit, err), "bind omitted-is_causal drafter");
        expect(d_omit.context(d_taps, n_ctx_init, 0, err), "omitted-is_causal context()");
        if (cudaMemcpy(d_omit.landing(), h_taps.data() + (size_t) n_ctx_init * tap_n,
                       (size_t) n_new * tap_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy omit landing failed");
        }
        int32_t got_d[DFlash2Drafter::kMaxDrafts] = {};
        float got_p[DFlash2Drafter::kMaxDrafts] = {};
        expect(d_omit.draft(d_omit.landing(), n_new, n_ctx_init, anchor, got_d, got_p, err),
               "omitted-is_causal draft()");
        std::vector<float> got_fn;
        expect(d_omit.debug_final_hidden(got_fn, err), "omitted-is_causal debug_final_hidden");
        std::vector<double> omit_fn;
        std::vector<int32_t> omit_drafts;
        omit_ref.run_at(h_taps, 0, total_ctx, total_ctx, anchor, DFlash2Drafter::kRing - 16, omit_fn, omit_drafts);
        float max_abs = 0.0f;
        double cos_sim = 0.0;
        compare_hidden(got_fn, omit_fn, max_abs, cos_sim);
        expect(cos_sim > 0.99995 && max_abs < 5e-3f,
               "omitted is_causal matches CPU FP64 non-causal reference");
    }
}

std::vector<int32_t> decode_baseline_greedy(Engine& eng, int32_t first_tok, int steps) {
    std::vector<int32_t> out;
    out.reserve((size_t) steps);
    int32_t cur = first_tok;
    for (int i = 0; i < steps; ++i) {
        out.push_back(cur);
        if (i + 1 >= steps) break;
        eng.eval(&cur, 1, true);
        cur = most_likely(eng.logits(), eng.n_vocab());
    }
    return out;
}

std::vector<int32_t> decode_speculative_greedy(Engine& eng, int32_t first_tok, int steps, int& total_drafted,
                                               int& total_rounds) {
    std::vector<int32_t> out;
    out.reserve((size_t) steps);
    int32_t cur = first_tok;
    total_drafted = 0;
    total_rounds = 0;
    while ((int) out.size() < steps) {
        const int rem = steps - (int) out.size();
        if (rem == 1) {
            out.push_back(cur);
            break;
        }
        float p0 = 0.0f;
        const int32_t d0 = eng.draft(cur, 0, &p0);
        const int avail = std::min(eng.block_drafts(), std::min(eng.max_window() - 1, rem - 1));
        int32_t w[8] = {};
        w[0] = cur;
        if (avail >= 1) {
            w[1] = d0;
            for (int j = 1; j < avail; ++j) w[j + 1] = eng.block_token(j);
        }
        const int win_t = 1 + avail;
        total_drafted += avail;
        ++total_rounds;

        eng.window(w, win_t);
        out.push_back(w[0]);
        int kept = 1;
        int32_t next_tok = most_likely(eng.logits_of(0), eng.n_vocab());
        while ((int) out.size() < steps && kept < win_t && next_tok == w[kept]) {
            out.push_back(next_tok);
            next_tok = most_likely(eng.logits_of(kept), eng.n_vocab());
            ++kept;
        }
        eng.keep(kept);
        cur = next_tok;
    }
    return out;
}

void test_nanbeige_dflash2_e2e(const fs::path& root) {
    const int n_phys = 2;
    const int n_loops = 2;
    const int n_embd = 512;
    const int n_head = 8;
    const int n_kv = 2;
    const int head_dim = 64;
    const int n_ff = 1024;
    const int n_vocab = 64;

    const fs::path gguf_path = root / "tiny_nanbeige_df2.gguf";
    build_synthetic_nanbeige(gguf_path, n_phys, n_loops, n_embd, n_head, n_kv, head_dim, n_ff, n_vocab, 0x77112233ull);

    Df2CpuRef df2_spec;
    df2_spec.N = n_embd;
    df2_spec.L = 2;
    df2_spec.NH = 12;
    df2_spec.NKV = 2;  // GQA = 6
    df2_spec.HD = 128;
    df2_spec.I = 1024;
    df2_spec.V = n_vocab;
    df2_spec.B = 8;
    df2_spec.use_swa = false;
    df2_spec.is_causal = false;
    df2_spec.theta = 120000000.0;
    df2_spec.eps = 1e-5;
    df2_spec.taps = {0, 2};   // across 4 logical layers (loop 0 layer 0, loop 1 layer 0)

    const fs::path df2_dir = root / "nanbeige_df2_drafter";
    build_synthetic_df2(df2_dir, df2_spec, 0x33445566ull);

    Options base_opt;
    base_opt.model = gguf_path.string();
    base_opt.max_context = 512;
    base_opt.prompt_batch = 64;
    base_opt.window = 1;
    base_opt.draft = false;
    auto base = Engine::open(base_opt);
    expect(!base->drafts() && !base->guesses_at_once() && !base->has_own_blocks(),
           "Nanbeige without --dflash2 keeps drafting disabled (0-overhead default)");

    Options df2_opt;
    df2_opt.model = gguf_path.string();
    df2_opt.draft_model = df2_dir.string();
    df2_opt.max_context = 512;
    df2_opt.prompt_batch = 64;
    df2_opt.window = 8;
    df2_opt.draft = true;
    auto spec = Engine::open(df2_opt);
    expect(spec->drafts() && spec->guesses_at_once() && spec->has_own_blocks(),
           "Nanbeige with --dflash2 enables drafts/guesses_at_once/has_own_blocks");
    expect(spec->draft_block_cap() == 8 && !spec->can_burst_window(),
           "Nanbeige with --dflash2 reports draft_block_cap==8 and disables burst_window");

    // 2a. Short prompt (n=6 <= kLandingRows -> landing tap path) + 12 greedy decode steps.
    {
        const std::vector<int32_t> prompt = {1, 5, 11, 23, 7, 19};
        base->reset();
        spec->reset();
        expect(spec->df2_needs_seed(), "df2_needs_seed() true right after reset()");

        base->eval(prompt.data(), (int) prompt.size(), true);
        spec->eval(prompt.data(), (int) prompt.size(), true);
        expect(!spec->df2_needs_seed(), "df2_needs_seed() false immediately after short prefill eval()");

        const int32_t t0_base = most_likely(base->logits(), base->n_vocab());
        const int32_t t0_spec = most_likely(spec->logits(), spec->n_vocab());
        expect(t0_base == t0_spec, "short prompt initial greedy token matches baseline");

        const auto ref_toks = decode_baseline_greedy(*base, t0_base, 12);
        int drafted = 0, rounds = 0;
        const auto got_toks = decode_speculative_greedy(*spec, t0_spec, 12, drafted, rounds);
        expect(drafted > 0 && rounds > 0, "short prompt speculative loop drafted tokens via DFlash2");
        expect(got_toks == ref_toks, "short prompt 12-step DFlash2 greedy decode matches baseline 100% losslessly");
    }

    // 2b. Long prefill (n=24 > kLandingRows -> ring prefill tap path) + 12 greedy decode steps.
    {
        std::vector<int32_t> long_prompt(24);
        for (int i = 0; i < 24; ++i) long_prompt[(size_t) i] = (i * 7 + 3) % (n_vocab - 1);
        base->reset();
        spec->reset();
        base->eval(long_prompt.data(), (int) long_prompt.size(), true);
        spec->eval(long_prompt.data(), (int) long_prompt.size(), true);
        expect(!spec->df2_needs_seed(), "df2_needs_seed() false immediately after long prefill (n=24 > kLandingRows)");

        const int32_t t0_base = most_likely(base->logits(), base->n_vocab());
        const int32_t t0_spec = most_likely(spec->logits(), spec->n_vocab());
        expect(t0_base == t0_spec, "long prefill initial greedy token matches baseline");

        const auto ref_toks = decode_baseline_greedy(*base, t0_base, 12);
        int drafted = 0, rounds = 0;
        const auto got_toks = decode_speculative_greedy(*spec, t0_spec, 12, drafted, rounds);
        expect(got_toks == ref_toks, "long prefill 12-step DFlash2 greedy decode matches baseline 100% losslessly");
    }

    // 2c. Room switch (reset + different prompt) -> 100% lossless match, zero stale-context bleed.
    {
        const std::vector<int32_t> room2_prompt = {42, 13, 2, 55, 17, 31, 9, 60, 4, 28};
        base->reset();
        spec->reset();
        expect(spec->df2_needs_seed(), "room switch reset() invalidates df2_");

        base->eval(room2_prompt.data(), (int) room2_prompt.size(), true);
        spec->eval(room2_prompt.data(), (int) room2_prompt.size(), true);
        const int32_t t0_base = most_likely(base->logits(), base->n_vocab());
        const int32_t t0_spec = most_likely(spec->logits(), spec->n_vocab());
        const auto ref_toks = decode_baseline_greedy(*base, t0_base, 12);
        int drafted = 0, rounds = 0;
        const auto got_toks = decode_speculative_greedy(*spec, t0_spec, 12, drafted, rounds);
        expect(got_toks == ref_toks, "room switch (reset + new prompt) 12-step decode matches baseline 100%");
    }

    // 2d. Prefix snapshot save_state()/load_state() with intermediate room pollution -> 100% lossless match.
    {
        const std::vector<int32_t> prefix_prompt = {3, 14, 15, 9, 26, 53, 5, 8};
        const int plen = (int) prefix_prompt.size();
        base->reset();
        spec->reset();
        base->eval(prefix_prompt.data(), plen, true);
        spec->eval(prefix_prompt.data(), plen, true);
        const int32_t t0 = most_likely(spec->logits(), spec->n_vocab());
        expect(t0 == most_likely(base->logits(), base->n_vocab()), "prefix snapshot t0 matches baseline");

        std::vector<uint8_t> saved_rows((size_t) plen * spec->row_bytes());
        std::vector<uint8_t> saved_state(spec->state_bytes());
        spec->save_rows(0, plen, saved_rows.data());
        spec->save_state(saved_state.data());

        const auto ref_toks = decode_baseline_greedy(*base, t0, 12);

        // Pollute spec with a completely different conversation & speculative decode rounds.
        spec->reset();
        std::vector<int32_t> other_prompt(20);
        for (int i = 0; i < 20; ++i) other_prompt[(size_t) i] = (i * 11 + 5) % (n_vocab - 1);
        spec->eval(other_prompt.data(), (int) other_prompt.size(), true);
        int p_drafted = 0, p_rounds = 0;
        (void) decode_speculative_greedy(*spec, most_likely(spec->logits(), spec->n_vocab()), 4, p_drafted, p_rounds);

        // Restore prefix snapshot (direct draft without seed).
        spec->reset();
        spec->load_rows(saved_rows.data(), 0, plen, 0, plen);
        spec->load_state(saved_state.data(), plen);
        expect(spec->df2_needs_seed(), "load_state() invalidates DFlash2 ring (df2_needs_seed() == true)");

        int r_drafted = 0, r_rounds = 0;
        const auto restored_toks = decode_speculative_greedy(*spec, t0, 12, r_drafted, r_rounds);
        expect(restored_toks == ref_toks,
               "prefix snapshot restore (direct draft) 12-step decode matches baseline 100%");

        // Restore prefix snapshot again, this time seeding with 1-token eval() (exact serve flow).
        spec->reset();
        spec->load_rows(saved_rows.data(), 0, plen, 0, plen);
        spec->load_state(saved_state.data(), plen);
        expect(spec->df2_needs_seed(), "second load_state() invalidates DFlash2 ring");
        spec->eval(&t0, 1, true);
        expect(!spec->df2_needs_seed(), "1-token seed eval() re-warms DFlash2 after load_state()");
        const int32_t t1 = most_likely(spec->logits(), spec->n_vocab());
        std::vector<int32_t> seeded_toks = {t0};
        auto tail = decode_speculative_greedy(*spec, t1, 11, r_drafted, r_rounds);
        seeded_toks.insert(seeded_toks.end(), tail.begin(), tail.end());
        expect(seeded_toks == ref_toks,
               "prefix snapshot restore (1-token seed + DFlash2) 12-step decode matches baseline 100%");
    }

    // 2e. Multi-sequence (--batch 1): copy_seq() and step() invalidate df2_ cleanly.
    {
        Options batch_opt = df2_opt;
        batch_opt.batch = 1;
        auto batch_eng = Engine::open(batch_opt);
        expect(batch_eng->drafts() && batch_eng->has_own_blocks(), "Nanbeige DFlash2 loads cleanly with --batch 1");

        const std::vector<int32_t> prompt = {6, 12, 18, 24, 30, 36};
        base->reset();
        base->eval(prompt.data(), (int) prompt.size(), true);

        batch_eng->bind(0);
        batch_eng->reset();
        batch_eng->eval(prompt.data(), (int) prompt.size(), true);
        expect(!batch_eng->df2_needs_seed(), "batch seq 0 warm after prefill");

        batch_eng->copy_seq(0, 1);
        expect(batch_eng->df2_needs_seed(), "copy_seq(0, 1) invalidates df2_ owner cleanly");

        const int32_t s_tok = most_likely(base->logits(), base->n_vocab());
        base->eval(&s_tok, 1, true);
        batch_eng->bind(0);
        batch_eng->eval(&s_tok, 1, true);
        expect(!batch_eng->df2_needs_seed(), "batch seq 0 re-warmed after eval");

        const int32_t s0_next = most_likely(base->logits(), base->n_vocab());
        const int seqs[2] = {0, 1};
        const int32_t step_toks[2] = {s0_next, 5};
        batch_eng->step(seqs, step_toks, 2);
        expect(batch_eng->df2_needs_seed(), "step() touching df2_owner_seq_ invalidates df2_");

        base->eval(&s0_next, 1, true);
        const int32_t after_step_base = most_likely(base->logits(), base->n_vocab());
        const int32_t after_step_batch = most_likely(batch_eng->logits_of(0), batch_eng->n_vocab());
        expect(after_step_base == after_step_batch, "batch step() logits match baseline");

        const auto ref_toks = decode_baseline_greedy(*base, after_step_base, 8);
        int bd = 0, br = 0;
        batch_eng->bind(0);
        const auto got_toks = decode_speculative_greedy(*batch_eng, after_step_batch, 8, bd, br);
        expect(got_toks == ref_toks, "post-step() DFlash2 decode on seq 0 matches baseline 100%");
    }

    // 2f. STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE=1 + --dflash2 cleanly disables probe with zero conflict.
    {
        ScopedEnv probe_env("STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE", "1");
        auto probe_eng = Engine::open(df2_opt);
        auto* nb = dynamic_cast<Nanbeige*>(probe_eng.get());
        expect(nb != nullptr && probe_eng->drafts(), "Nanbeige DFlash2 loads cleanly when early-exit probe env is set");
        const std::vector<int32_t> p = {2, 4, 6, 8};
        probe_eng->eval(p.data(), (int) p.size(), true);
        int d = 0, r = 0;
        const int32_t t0 = most_likely(probe_eng->logits(), probe_eng->n_vocab());
        (void) decode_speculative_greedy(*probe_eng, t0, 4, d, r);
        const auto counts = nb ? nb->early_exit_probe_counts() : std::pair<int64_t, int64_t>{-1, -1};
        expect(counts.first == 0 && counts.second == 0,
               "early-exit probe stays disabled when DFlash2 drafter is active");
    }

    // Helper: run draft() and capture drafted tokens, probs, and drafter final hidden vector.
    struct DraftSnapshot {
        std::vector<int32_t> toks;
        std::vector<float> probs;
        std::vector<float> hidden;
    };
    auto capture_draft = [&](Engine& eng, int32_t anchor_tok) -> DraftSnapshot {
        DraftSnapshot s;
        float p0 = 0.0f;
        const int32_t d0 = eng.draft(anchor_tok, 0, &p0);
        const int nd = eng.block_drafts();
        s.toks.resize((size_t) nd);
        s.probs.resize((size_t) nd);
        if (nd > 0) {
            s.toks[0] = d0;
            s.probs[0] = p0;
            for (int j = 1; j < nd; ++j) {
                s.toks[(size_t) j] = eng.block_token(j);
                s.probs[(size_t) j] = eng.block_prob(j);
            }
        }
        auto* nb = dynamic_cast<Nanbeige*>(&eng);
        std::string herr;
        if (!nb || !nb->dflash2_drafter() || !nb->dflash2_drafter()->debug_final_hidden(s.hidden, herr)) {
            throw std::runtime_error("capture_draft debug_final_hidden failed: " + herr);
        }
        return s;
    };
    auto hidden_max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };

    // 2g. 1-token read() + graph replay regression (both BEFORE and AFTER 1-token eval() graph capture).
    // Without excluding in_read_ from Nanbeige::can_record(), 1-token read() either poisons L.heads[1] (missing
    // tap_copy_rows forever) or replays a !in_read_ graph into landing() instead of the prompt ring (silently
    // dropping token 0's tap).
    {
        ScopedEnv bf16_env("STRATA_POLY_DF2_QUANT", "bf16");
        Options eager_opt = df2_opt;
        eager_opt.graphs = false;
        Options graph_opt = df2_opt;
        graph_opt.graphs = true;
        auto eager_eng = Engine::open(eager_opt);
        auto graph_eng = Engine::open(graph_opt);

        const int32_t p2a[2] = {11, 29};
        const int32_t next_a = 17;
        const int32_t anchor_a = 5;

        // Case A: 1-token read() BEFORE any 1-token eval() has recorded L.heads[1].
        eager_eng->reset();
        graph_eng->reset();
        eager_eng->read(&p2a[0], 1);
        eager_eng->end_read();
        eager_eng->eval(&p2a[1], 1, true);
        eager_eng->eval(&next_a, 1, true);
        const auto ref_a = capture_draft(*eager_eng, anchor_a);

        graph_eng->read(&p2a[0], 1);
        graph_eng->end_read();
        graph_eng->eval(&p2a[1], 1, true);
        graph_eng->eval(&next_a, 1, true);
        const auto got_a = capture_draft(*graph_eng, anchor_a);
        const float diff_a = hidden_max_diff(got_a.hidden, ref_a.hidden);
        expect(got_a.toks == ref_a.toks && diff_a < 1e-3f,
               "1-token read() before 1-token eval() does not poison graph or drop drafter taps");

        // Case B: 1-token read() AFTER L.heads[1] has already been recorded by eval(..., 1).
        const int32_t p2b[2] = {41, 7};
        const int32_t anchor_b = 22;
        eager_eng->reset();
        graph_eng->reset();
        eager_eng->read(&p2b[0], 1);
        eager_eng->end_read();
        eager_eng->eval(&p2b[1], 1, true);
        const auto ref_b = capture_draft(*eager_eng, anchor_b);

        graph_eng->read(&p2b[0], 1);
        graph_eng->end_read();
        graph_eng->eval(&p2b[1], 1, true);
        const auto got_b = capture_draft(*graph_eng, anchor_b);
        const float diff_b = hidden_max_diff(got_b.hidden, ref_b.hidden);
        expect(got_b.toks == ref_b.toks && diff_b < 1e-3f,
               "1-token read() after recorded 1-token eval() graph preserves token-0 prompt tap");
    }

    // 2h. Deferred read() (set_prompt_end_hint) -> immediate eval() WITHOUT calling end_read().
    // begin_step() must flush df2_ring_dirty_ into df2_->context() rather than discarding it.
    {
        ScopedEnv bf16_env("STRATA_POLY_DF2_QUANT", "bf16");
        auto defer_eng = Engine::open(df2_opt);
        const std::vector<int32_t> p = {4, 9, 14, 19, 24, 29, 34, 39, 44};
        const int32_t anchor_tok = 13;

        // Reference: explicit end_read() before final eval().
        defer_eng->reset();
        defer_eng->set_prompt_end_hint((int64_t) p.size());
        defer_eng->read(p.data(), (int) p.size() - 1);
        defer_eng->end_read();
        defer_eng->eval(&p.back(), 1, true);
        const auto ref_d = capture_draft(*defer_eng, anchor_tok);

        // Under test: omit end_read() before final eval().
        defer_eng->reset();
        defer_eng->set_prompt_end_hint((int64_t) p.size());
        defer_eng->read(p.data(), (int) p.size() - 1);
        defer_eng->eval(&p.back(), 1, true);
        const auto got_d = capture_draft(*defer_eng, anchor_tok);
        defer_eng->end_read();

        const float diff_d = hidden_max_diff(got_d.hidden, ref_d.hidden);
        expect(got_d.toks == ref_d.toks && diff_d < 1e-3f,
               "deferred read() followed directly by eval() without end_read() flushes ring taps cleanly");
    }

    // 2i. window() immediately after eval()/keep() with df2_pending_n_ > 0 (exercises prepare_step_host_only() under
    // STRATA_POLY_FULL_GRAPH=1 as well as begin_step() under default graphs).
    {
        ScopedEnv bf16_env("STRATA_POLY_DF2_QUANT", "bf16");
        Options eager_opt = df2_opt;
        eager_opt.graphs = false;
        Options fg_opt = df2_opt;
        fg_opt.graphs = true;
        auto eager_eng = Engine::open(eager_opt);
        auto fg_eng = Engine::open(fg_opt);

        const std::vector<int32_t> p = {5, 10, 15, 20};
        const int32_t w1[3] = {25, 30, 35};
        const int32_t w2[3] = {40, 45, 50};
        const int32_t anchor_fg = 12;

        auto run_pending_window_seq = [&](Engine& eng) -> DraftSnapshot {
            eng.reset();
            eng.eval(p.data(), (int) p.size(), true);   // leaves df2_pending_n_ == 4
            eng.window(w1, 3);                          // must flush 4 pending rows before overwriting landing()
            eng.keep(2);                                // leaves df2_pending_n_ == 2
            eng.window(w2, 3);                          // second consecutive pending->window (replays captured graph)
            eng.keep(2);                                // leaves df2_pending_n_ == 2
            return capture_draft(eng, anchor_fg);
        };

        const auto ref_fg = run_pending_window_seq(*eager_eng);
        const auto got_fg = run_pending_window_seq(*fg_eng);
        const float diff_fg = hidden_max_diff(got_fg.hidden, ref_fg.hidden);
        expect(got_fg.toks == ref_fg.toks && diff_fg < 1e-3f,
               "window() immediately after eval()/keep() flushes df2_pending_n_ without clobbering landing()");

        // Also run full 12-step speculative decode with graphs enabled vs baseline.
        base->reset();
        fg_eng->reset();
        base->eval(p.data(), (int) p.size(), true);
        fg_eng->eval(p.data(), (int) p.size(), true);
        const int32_t t0_b = most_likely(base->logits(), base->n_vocab());
        const int32_t t0_f = most_likely(fg_eng->logits(), fg_eng->n_vocab());
        const auto ref_toks = decode_baseline_greedy(*base, t0_b, 12);
        int fd = 0, fr = 0;
        const auto fg_toks = decode_speculative_greedy(*fg_eng, t0_f, 12, fd, fr);
        expect(fg_toks == ref_toks, "graph-enabled 12-step DFlash2 decode matches baseline 100%");
    }

    // 2j. Multi-slot on_reset() isolation (--batch 2): resetting non-owner slot 2 preserves owner slot 1's df2_ ring.
    {
        ScopedEnv bf16_env("STRATA_POLY_DF2_QUANT", "bf16");
        Options batch2_opt = df2_opt;
        batch2_opt.batch = 2;
        auto b2 = Engine::open(batch2_opt);

        const std::vector<int32_t> p1 = {7, 14, 21, 28, 35, 42};
        const int32_t anchor_b2 = 18;

        // Baseline: slot 1 uninterrupted.
        b2->bind(1);
        b2->reset();
        b2->eval(p1.data(), (int) p1.size(), true);
        const auto ref_s1 = capture_draft(*b2, anchor_b2);

        // Under test: warm slot 1, then reset non-owner slot 2, then draft on slot 1.
        b2->bind(1);
        b2->reset();
        b2->eval(p1.data(), (int) p1.size(), true);
        expect(!b2->df2_needs_seed(), "batch=2 slot 1 warm after prefill");

        b2->bind(2);
        b2->reset();

        b2->bind(1);
        expect(!b2->df2_needs_seed(), "resetting non-owner slot 2 does NOT invalidate owner slot 1's df2_ ring");
        const auto got_s1 = capture_draft(*b2, anchor_b2);
        const float diff_s1 = hidden_max_diff(got_s1.hidden, ref_s1.hidden);
        expect(got_s1.toks == ref_s1.toks && diff_s1 < 1e-3f,
               "owner slot 1 drafter output is bit-consistent after resetting non-owner slot 2");

        // Resetting owner slot 1 itself DOES invalidate.
        b2->reset();
        expect(b2->df2_needs_seed(), "resetting owner slot 1 itself invalidates df2_ ring");
    }

#if defined(STRATA_GPU_METAL)
    // 2k. Metal physical RAM auto-quant policy: <= 24 GiB physical RAM -> Q4_0+cb_q4; >= 32 GiB -> Q8_0 (even when
    // recommendedMaxWorkingSetSize <= 24 GiB); explicit env override always wins.
    {
        struct TopoResetGuard {
            ~TopoResetGuard() { metal_detail::set_hw_topo_override_for_test(nullptr); }
        } topo_guard;
        ScopedEnv clear_q("STRATA_POLY_DF2_QUANT", nullptr);
        ScopedEnv clear_cb("STRATA_POLY_DF2_CB_Q4", nullptr);

        metal_detail::MetalHwTopo topo24 = metal_detail::hw_topo();
        topo24.host_ram_bytes = uint64_t(24) << 30;
        topo24.working_set_bytes = uint64_t(16) << 30;
        metal_detail::set_hw_topo_override_for_test(&topo24);
        {
            auto e24 = Engine::open(df2_opt);
            auto* nb24 = dynamic_cast<Nanbeige*>(e24.get());
            expect(nb24 && nb24->dflash2_drafter() &&
                       std::strcmp(nb24->dflash2_drafter()->weight_quant_name(), "Q4_0") == 0 &&
                       nb24->dflash2_drafter()->codebook_q4(),
                   "Metal 24 GiB physical RAM auto-selects Q4_0 + cb_q4");
        }

        metal_detail::MetalHwTopo topo32 = metal_detail::hw_topo();
        topo32.host_ram_bytes = uint64_t(32) << 30;
        topo32.working_set_bytes = uint64_t(21) << 30;  // mimics real macOS working set (~67% of 32 GiB)
        metal_detail::set_hw_topo_override_for_test(&topo32);
        {
            auto e32 = Engine::open(df2_opt);
            auto* nb32 = dynamic_cast<Nanbeige*>(e32.get());
            expect(nb32 && nb32->dflash2_drafter() &&
                       std::strcmp(nb32->dflash2_drafter()->weight_quant_name(), "Q8_0") == 0 &&
                       !nb32->dflash2_drafter()->codebook_q4(),
                   "Metal 32 GiB physical RAM auto-selects Q8_0 (cb_q4=false) despite <=24 GiB working set");
        }

        metal_detail::set_hw_topo_override_for_test(&topo24);
        {
            ScopedEnv force_q8("STRATA_POLY_DF2_QUANT", "q8_0");
            ScopedEnv force_cb0("STRATA_POLY_DF2_CB_Q4", "0");
            auto e_ovr = Engine::open(df2_opt);
            auto* nb_ovr = dynamic_cast<Nanbeige*>(e_ovr.get());
            expect(nb_ovr && nb_ovr->dflash2_drafter() &&
                       std::strcmp(nb_ovr->dflash2_drafter()->weight_quant_name(), "Q8_0") == 0 &&
                       !nb_ovr->dflash2_drafter()->codebook_q4(),
                   "explicit STRATA_POLY_DF2_QUANT/STRATA_POLY_DF2_CB_Q4 override Metal <=24 GiB auto-quant");
        }
    }
#endif
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no GPU device available\n");
        return 77;
    }
    try {
        TempDir tmp;
        test_gqa6_drafter_and_ring_fallback(tmp.path);
        test_nanbeige_dflash2_e2e(tmp.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
    std::printf("\nSummary: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
