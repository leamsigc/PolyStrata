// metal/src/poly/dmtp_poly.cpp - Native Metal implementation of strata::poly::DmtpDrafter.
//
// Mirrors engine/src/poly/dmtp_poly.cu 1:1 on Apple Silicon Metal:
//   - Direct HuggingFace config.json + model.safetensors loading with load-time GPU conversion to
//     row-major planar Q8_0 (default) or exact BF16 (plus optional Q4_0 selector codebooks).
//   - Zero-copy reuse of target output.weight LM head via strata::kernels::native_mmvq.
//   - Split-K zero-smem HD=256 GQA ring attention (FP16 & Q8_0) with fused sigmoid gate & Q8 quant.
//   - Single-stream Metal ICB graph capture for draft rounds (zero per-round host sync inside graph).
#include "dmtp_poly.hpp"
#include "dflash2_poly.hpp"
#include "draft_head_q4.hpp"
#include "repack.hpp"

#include "launch.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

constexpr int kHeadDim = 256;
constexpr int kMaxHc = 64;
constexpr int kMaxAttnChunks = 64;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;

struct DmtpArgs {
    const void* p[16]{};
    int64_t i64[6]{};
    int n[14]{};
    float f[4]{};
};
static_assert(sizeof(DmtpArgs) == 248);

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline uint32_t grid_div(int64_t n, uint32_t per) {
    return n > 0 ? uint32_t((uint64_t(n) + uint64_t(per) - 1ULL) / uint64_t(per)) : 0u;
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, std::max<size_t>(bytes, 64), cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

const std::string& dmtp_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_DMTP_SOURCE);
    return src;
}

void run_dmtp(const char* name, const DmtpArgs& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
              gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dmtp", dmtp_source(), name, a, stream, groups, threads, res);
}

// ============================================================================
// Minimal zero-dependency JSON & Safetensors reader (mirrors dmtp_poly.cu)
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p;
    const char* end;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool parse(JsonVal& out, std::string& err) {
        ws();
        if (p >= end) { err = "unexpected end of JSON"; return false; }
        const char c = *p;
        if (c == '{') return parse_obj(out, err);
        if (c == '[') return parse_arr(out, err);
        if (c == '"') { out.type = JsonVal::kStr; return parse_str(out.str, err); }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out.type = JsonVal::kBool; out.b = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out.type = JsonVal::kBool; out.b = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out.type = JsonVal::kNull; return true;
        }
        if (c == '-' || std::isdigit((unsigned char) c)) return parse_num(out, err);
        err = std::string("unexpected char in JSON: ") + c;
        return false;
    }
    bool parse_str(std::string& s, std::string& err) {
        if (*p != '"') { err = "expected '\"'"; return false; }
        ++p;
        s.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) { err = "truncated escape"; return false; }
                const char e = *p++;
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u':
                        if (end - p < 4) { err = "truncated \\u"; return false; }
                        s.push_back('?'); p += 4; break;
                    default: s.push_back(e); break;
                }
            } else {
                s.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') { err = "unterminated string"; return false; }
        ++p;
        return true;
    }
    bool parse_num(JsonVal& out, std::string& err) {
        const char* s0 = p;
        if (*p == '-') ++p;
        bool is_float = false;
        while (p < end && std::isdigit((unsigned char) *p)) ++p;
        if (p < end && *p == '.') {
            is_float = true; ++p;
            while (p < end && std::isdigit((unsigned char) *p)) ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true; ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && std::isdigit((unsigned char) *p)) ++p;
        }
        std::string tmp(s0, p);
        out.type = JsonVal::kNum;
        try {
            out.num = std::stod(tmp);
            out.i64 = is_float ? (int64_t) out.num : std::stoll(tmp);
        } catch (...) {
            err = "bad number: " + tmp;
            return false;
        }
        return true;
    }
    bool parse_arr(JsonVal& out, std::string& err) {
        ++p; out.type = JsonVal::kArr; out.arr.clear();
        ws();
        if (p < end && *p == ']') { ++p; return true; }
        while (p < end) {
            JsonVal v;
            if (!parse(v, err)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; return true; }
            err = "expected ',' or ']'"; return false;
        }
        err = "unterminated array"; return false;
    }
    bool parse_obj(JsonVal& out, std::string& err) {
        ++p; out.type = JsonVal::kObj; out.obj.clear();
        ws();
        if (p < end && *p == '}') { ++p; return true; }
        while (p < end) {
            ws();
            std::string key;
            if (!parse_str(key, err)) return false;
            ws();
            if (p >= end || *p != ':') { err = "expected ':'"; return false; }
            ++p;
            JsonVal v;
            if (!parse(v, err)) return false;
            out.obj[std::move(key)] = std::move(v);
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; return true; }
            err = "expected ',' or '}'"; return false;
        }
        err = "unterminated object"; return false;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::string path;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, Entry> entries;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) { err = "dmtp_poly: cannot open " + p; return false; }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) { err = "dmtp_poly: truncated safetensors file " + p; return false; }
        f.seekg(0);
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20) || 8 + hlen > file_size) {
            err = "dmtp_poly: invalid safetensors header length in " + p;
            return false;
        }
        std::string hdr((size_t) hlen, '\0');
        f.read(hdr.data(), (std::streamsize) hlen);
        if (!f) { err = "dmtp_poly: truncated safetensors header in " + p; return false; }
        data_base = 8 + hlen;
        JsonVal root;
        JsonParser jp{hdr.data(), hdr.data() + hdr.size()};
        std::string jerr;
        if (!jp.parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dmtp_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        entries.clear();
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            const JsonVal& t = kv.second;
            if (t.type != JsonVal::kObj) continue;
            const JsonVal* dt = t.get("dtype");
            const JsonVal* sh = t.get("shape");
            const JsonVal* of = t.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr ||
                !of || of->type != JsonVal::kArr || of->arr.size() != 2)
                continue;
            Entry e;
            e.dtype = dt->str;
            for (const auto& d : sh->arr) e.shape.push_back(d.i64);
            const uint64_t lo = (uint64_t) of->arr[0].i64;
            const uint64_t hi = (uint64_t) of->arr[1].i64;
            if (hi < lo || data_base + hi > file_size) {
                err = "dmtp_poly: out-of-range tensor offset for " + kv.first;
                return false;
            }
            e.offset = data_base + lo;
            e.bytes = hi - lo;
            entries[kv.first] = std::move(e);
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = entries.find(name);
        return it == entries.end() ? nullptr : &it->second;
    }
};

static int get_i(const JsonVal& o, const char* k, int def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
}
static int64_t get_i64(const JsonVal& o, const char* k, int64_t def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? v->i64 : def;
}
static float get_f(const JsonVal& o, const char* k, float def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
}
static bool get_b(const JsonVal& o, const char* k, bool def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kBool) ? v->b : def;
}
static std::string get_s(const JsonVal& o, const char* k, const char* def = "") {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kStr) ? v->str : std::string(def);
}

static bool has_shape(const SafeTensorsFile::Entry& e, std::initializer_list<int64_t> want) {
    if (e.shape.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t w : want) {
        if (e.shape[i++] != w) return false;
    }
    return true;
}

struct MatSlot {
    DmtpWeightFormat fmt = DmtpWeightFormat::kBF16;
    const void* q = nullptr;   // BF16 weights or Q8 int8 plane
    const void* d = nullptr;   // Q8 fp16 scales (row-major [n_out, n_in/32])
    int n_out = 0;
    int n_in = 0;
};

struct MixerWeights {
    const float* norm = nullptr;       // FP32 [hc * N] raw (+1 in kernel)
    MatSlot down;                      // [hc_lowrank, hc * N]
    MatSlot up;                        // [hc * N, hc_lowrank]
    const uint16_t* inject = nullptr;  // BF16 [hc, hc * N] (null for final mixer)
};

struct LayerWeights {
    bool full = false;
    bool kv_q8 = false;
    MatSlot q_gate;                // interleaved [2 * n_head * HD, N]
    MatSlot k_proj;                // [n_kv * HD, N]
    MatSlot v_proj;                // [n_kv * HD, N]
    MatSlot o_proj;                // [N, n_head * HD]
    MatSlot gate_proj;             // [ff, N]
    MatSlot up_proj;               // [ff, N]
    MatSlot down_proj;             // [N, ff]
    MatSlot conv_a;                // [4 * (N / conv_group), N]
    MatSlot conv_f;                // [4 * (N / conv_group), N]
    MixerWeights mix_a;
    MixerWeights mix_m;
    const float* q_norm = nullptr; // FP32 [HD] raw (+1 in kernel)
    const float* k_norm = nullptr; // FP32 [HD] raw (+1 in kernel)
    const float* base_a = nullptr; // FP32 [4 * N]
    const float* base_f = nullptr; // FP32 [4 * N]
};

struct RingBuf {
    int64_t cap = 0;
    bool q8 = false;
    uint16_t* k_f16 = nullptr;
    uint16_t* v_f16 = nullptr;
    int8_t* k_q8 = nullptr;
    uint16_t* ks_q8 = nullptr;
    int8_t* v_q8 = nullptr;
    uint16_t* vs_q8 = nullptr;
};

}  // namespace

struct DmtpDrafter::Impl {
    Config cfg;
    int device = 0;
    bool loaded = false;
    bool graphs_on = true;
    DmtpWeightFormat wf_req = DmtpWeightFormat::kAuto;
    DmtpWeightFormat wf_big = DmtpWeightFormat::kQ8;
    DmtpWeightFormat wf_small = DmtpWeightFormat::kQ8;
    bool cb_q4 = false;
    int full_window = 0;
    int full_cap = 2112;
    bool l4_q8 = false;
    uint64_t vram_bytes = 0;

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;

    void* dmalloc(size_t bytes, std::string& err, const char* what) {
        void* p = nullptr;
        const size_t sz = std::max<size_t>(bytes, 16);
        if (cudaMalloc(&p, sz) != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("dmtp_poly: out of device memory for ") + what;
            return nullptr;
        }
        dev_allocs.push_back(p);
        vram_bytes += sz;
        return p;
    }

    // Weights
    MatSlot fc_w;
    const float* hidden_norm = nullptr;   // FP32 [N] (+1 folded)
    MixerWeights final_mix;
    const float* cond_norm = nullptr;     // FP32 [N] plain (NO +1)
    MatSlot cond_down;
    MatSlot cond_up;
    MatSlot sel_h;                        // BF16 [rank, N]
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;
    std::vector<RingBuf> rings;

    // Precomputed double-float partial RoPE inv frequencies [rot / 2]
    float* rope_inv_hi = nullptr;
    float* rope_inv_lo = nullptr;

    // Embeddings
    enum class EmbedKind { kNone, kDeviceBuf, kHostFn } embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    HostEmbedFn host_embed_fn;
    float* mask_rows_dev = nullptr;       // [B - 2][N]
    float* h_emb_pair = nullptr;          // pinned mapped [2][N]
    float* m_emb_pair = nullptr;

    // Target head binding
    const void* head_w = nullptr;
    void* head_sub = nullptr;
    int32_t* dvocab = nullptr;
    uint32_t head_type = 0;
    int64_t head_vocab = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    bool head_bound = false;
    bool head_indexed = false;
    bool head_timing = false;

    // MTP device sources
    const int32_t* t1_tok_src = nullptr;
    const float* t1_prob_src = nullptr;
    const float* h_mtp_src = nullptr;

    // Stream & events
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_t0 = nullptr;
    cudaEvent_t ev_t1 = nullptr;
    cudaEvent_t ev_head_a = nullptr;
    cudaEvent_t ev_head_b = nullptr;
    bool launched = false;
    bool last_draw_active = false;
    int64_t last_draw_pos = -1;
    int32_t last_draw_anchor = -1;
    Clock::time_point launch_t0{};

    // Device scratch
    float* tap_landing = nullptr;     // [kMaxWindowRows][n_taps * N]
    float* ctx_f32_stage = nullptr;   // [kContextChunk][n_taps * N]
    float* ctx_out = nullptr;         // [kContextChunk][N]
    float* ctx_norm = nullptr;        // [kContextChunk][N]
    float* ctx_kb = nullptr;          // [kContextChunk][KV]
    float* ctx_vb = nullptr;          // [kContextChunk][KV]
    int8_t* ctx_xq = nullptr;         // [kContextChunk][K_tap]
    float* ctx_xd = nullptr;          // [kContextChunk][K_tap / 32]

    // Block forward scratch
    float* emb = nullptr;             // [B][N]
    float* hn = nullptr;              // [N]
    float* cd = nullptr;              // [cond_rank]
    float* delta = nullptr;           // [N]
    float* x = nullptr;               // [B][hc * N]
    float* xhat = nullptr;            // [B][hc * N]
    float* z = nullptr;               // [B][hc_lowrank]
    float* gate = nullptr;            // [B][hc_lowrank]
    float* mixw = nullptr;            // [B][hc * N]
    float* mixed = nullptr;           // [B][N]
    float* inj = nullptr;             // [B][hc]
    float* dyn = nullptr;             // [B][4 * groups]
    float* xc = nullptr;              // [B][N]
    float* qfull = nullptr;           // [B][2 * AQ]
    float* kb = nullptr;              // [B][KV]
    float* vb = nullptr;              // [B][KV]
    float* qo = nullptr;              // [B][AQ]
    float* ga = nullptr;              // [B][AQ]
    float* out = nullptr;             // [B][N]
    float* g_mlp = nullptr;           // [B][ff]
    float* u_mlp = nullptr;           // [B][ff]
    float* swi = nullptr;             // [B][ff]
    float* hidden = nullptr;          // [Dn][N]
    float* att_part = nullptr;        // [kMaxAttnChunks][B][n_head][258]
    size_t att_part_bytes = 0;
    int8_t* blk_xq = nullptr;         // [B][blk_q_max]
    float* blk_xd = nullptr;          // [B][blk_q_max / 32]

    // Head & selector scratch
    void* xq_head = nullptr;
    float* logits = nullptr;          // [Dn][n_dvocab]
    float* topscratch = nullptr;      // [Dn][kTopBlocks][kTopK] * 2
    float* topval = nullptr;          // [Dn][kTopK]
    int32_t* toptok = nullptr;        // [Dn][kTopK]
    float* hsel = nullptr;            // [Dn][rank]
    int32_t* out_tok = nullptr;       // [Dn]
    float* out_prob = nullptr;        // [Dn]

    // Mapped metadata & outputs
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* d_meta = nullptr;
    int32_t* d_tok = nullptr;         // [B]
    int32_t* h_out_ids = nullptr;
    int32_t* m_out_ids = nullptr;
    float* h_out_conf = nullptr;
    float* m_out_conf = nullptr;
    int32_t* h_out_q_ids = nullptr;
    int32_t* m_out_q_ids = nullptr;
    float* h_out_q_p = nullptr;
    float* m_out_q_p = nullptr;
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_max_width = 4;
    PolyTreeSpec* h_tree = nullptr;
    PolyTreeSpec* d_tree = nullptr;

    // Captured Metal ICB graph
    cudaGraphExec_t draft_graph = nullptr;
    bool draft_graph_head_planar_q6k = false;

    bool head_planar_live() const noexcept {
        return head_type == 14u && head_w && poly::metal_planar_pack_registry_active() &&
               poly::metal_planar_pack_query(head_w) == poly::PlanarPackFormat::Q6_K_N8;
    }

    ~Impl() {
        if (cs) cudaStreamSynchronize(cs);
        if (draft_graph) cudaGraphExecDestroy(draft_graph);
        if (ev_t0) cudaEventDestroy(ev_t0);
        if (ev_t1) cudaEventDestroy(ev_t1);
        if (ev_head_a) cudaEventDestroy(ev_head_a);
        if (ev_head_b) cudaEventDestroy(ev_head_b);
        if (cs) cudaStreamDestroy(cs);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }

    void drop_graphs() {
        if (draft_graph) {
            // A captured graph may still be executing on cs; destroying its
            // exec without syncing first is UB if a caller drops graphs
            // mid-round. Teardown above already syncs for the same reason.
            if (cs) cudaStreamSynchronize(cs);
            cudaGraphExecDestroy(draft_graph);
            draft_graph = nullptr;
        }
        draft_graph_head_planar_q6k = false;
    }

    void launch_copy_i32(int32_t* dst, const int32_t* src, int n, cudaStream_t st) const {
        DmtpArgs a;
        a.p[0] = dst;
        a.p[1] = src;
        a.n[0] = n;
        const gpu::metal::Access m[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sz[2] = {size_t(n) * 4u, size_t(n) * 4u};
        run_dmtp("dmtp_copy_i32", a, st, {grid_div(n, 32), 1, 1}, 32, {a.p, 2, true, nullptr, m, sz});
    }

    void launch_quant_rows(const float* src, int K, int8_t* xq, float* xd, int ncols, cudaStream_t st) const {
        DmtpArgs a;
        a.p[0] = src;
        a.p[1] = xq;
        a.p[2] = xd;
        a.n[0] = K;
        const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[3] = {size_t(ncols) * size_t(K) * 4u, size_t(ncols) * size_t(K),
                              size_t(ncols) * size_t(K >> 5) * 4u};
        run_dmtp("dmtp_quant_rows", a, st, {grid_div(K >> 5, 8), uint32_t(ncols), 1}, 256,
                 {a.p, 3, true, nullptr, m, sz});
    }

    void launch_gemm(const MatSlot* const* mats, float* const* ys, int n_seg,
                     const float* x_f32, const int8_t* xq, const float* xd, int ncols, cudaStream_t st) const {
        if (n_seg <= 0 || ncols <= 0) return;
        const DmtpWeightFormat fmt = mats[0]->fmt;
        const int n_in = mats[0]->n_in;
        const int nb = n_in >> 5;
        int tot = 0;
        for (int i = 0; i < n_seg; ++i) tot += mats[i]->n_out;

        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = std::min(8, ncols - c0);
            DmtpArgs a;
            const void* ptrs[12];
            gpu::metal::Access acc[12];
            size_t sz[12];
            int np = 0;
            int row0 = 0;
            for (int i = 0; i < n_seg; ++i) {
                a.p[i * 3 + 0] = mats[i]->q;
                a.p[i * 3 + 1] = mats[i]->d;
                a.p[i * 3 + 2] = ys[i] + size_t(c0) * size_t(mats[i]->n_out);
                a.n[i * 2 + 0] = mats[i]->n_out;
                a.n[i * 2 + 1] = row0;
                row0 += mats[i]->n_out;

                ptrs[np] = a.p[i * 3 + 0];
                acc[np] = gpu::metal::Access::R;
                sz[np] = size_t(mats[i]->n_out) * size_t(n_in) * (fmt == DmtpWeightFormat::kBF16 ? 2u : 1u);
                ++np;
                if (fmt == DmtpWeightFormat::kQ8) {
                    ptrs[np] = a.p[i * 3 + 1];
                    acc[np] = gpu::metal::Access::R;
                    sz[np] = size_t(mats[i]->n_out) * size_t(nb) * 2u;
                    ++np;
                }
                ptrs[np] = a.p[i * 3 + 2];
                acc[np] = gpu::metal::Access::W;
                sz[np] = size_t(nc) * size_t(mats[i]->n_out) * 4u;
                ++np;
            }
            a.n[6] = n_seg;
            a.n[7] = tot;
            a.n[8] = n_in;
            a.n[9] = nc;

            if (fmt == DmtpWeightFormat::kQ8) {
                a.p[9] = xq + size_t(c0) * size_t(n_in);
                a.p[10] = xd + size_t(c0) * size_t(nb);
                ptrs[np] = a.p[9];
                acc[np] = gpu::metal::Access::R;
                sz[np] = size_t(nc) * size_t(n_in);
                ++np;
                ptrs[np] = a.p[10];
                acc[np] = gpu::metal::Access::R;
                sz[np] = size_t(nc) * size_t(nb) * 4u;
                ++np;
                if (tot < 512 && n_in >= 2048 && (n_in % 2048) == 0) {
                    run_dmtp("dmtp_gemm_q8_k4", a, st, {uint32_t(tot), 1, 1}, 128,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                } else if (tot < 8192) {
                    run_dmtp("dmtp_gemm_q8_2", a, st, {grid_div(tot, 2), 1, 1}, 64,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                } else {
                    run_dmtp("dmtp_gemm_q8", a, st, {grid_div(tot, 4), 1, 1}, 128,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                }
            } else {
                a.p[9] = x_f32 + size_t(c0) * size_t(n_in);
                ptrs[np] = a.p[9];
                acc[np] = gpu::metal::Access::R;
                sz[np] = size_t(nc) * size_t(n_in) * 4u;
                ++np;
                run_dmtp("dmtp_gemm_bf16", a, st, {grid_div(tot, 4), 1, 1}, 128,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
        }
    }

    void run_mixer(const MixerWeights& m, const float* x_in, int T, float* mixed_out, bool quant_out,
                   cudaStream_t st) const {
        const int N = cfg.hidden_size, hc = cfg.hc_count, wide = hc * N, lr = cfg.hc_lowrank;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);

        {
            DmtpArgs a;
            a.p[0] = x_in;
            a.p[1] = m.norm;
            a.p[2] = xhat;
            a.p[3] = q_small ? blk_xq : nullptr;
            a.p[4] = q_small ? blk_xd : nullptr;
            a.n[0] = hc;
            a.n[1] = N;
            a.f[0] = cfg.rms_norm_eps;
            const void* ptrs[5] = {a.p[0], a.p[1], a.p[2], a.p[3], a.p[4]};
            const gpu::metal::Access acc[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                               gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {size_t(T) * size_t(wide) * 4u, size_t(wide) * 4u, size_t(T) * size_t(wide) * 4u,
                                  size_t(T) * size_t(wide), size_t(T) * size_t(wide >> 5) * 4u};
            run_dmtp("dmtp_hc_norm", a, st, {uint32_t(T * hc), 1, 1}, 256,
                     {ptrs, q_small ? 5u : 3u, true, nullptr, acc, sz});
        }
        if (m.inject != nullptr) {
            DmtpArgs a;
            a.p[0] = xhat;
            a.p[1] = m.inject;
            a.p[2] = inj;
            a.n[0] = hc;
            a.n[1] = wide;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[3] = {size_t(T) * size_t(wide) * 4u, size_t(hc) * size_t(wide) * 2u,
                                  size_t(T) * size_t(hc) * 4u};
            run_dmtp("dmtp_inject_bf16", a, st, {uint32_t(hc), uint32_t(T), 1}, 256, {a.p, 3, true, nullptr, acc, sz});
        }
        {
            const MatSlot* ms[1] = {&m.down};
            float* ys[1] = {z};
            launch_gemm(ms, ys, 1, xhat, blk_xq, blk_xd, T, st);
        }
        {
            DmtpArgs a;
            a.p[0] = z;
            a.p[1] = q_small ? nullptr : gate;
            a.p[2] = q_small ? blk_xq : nullptr;
            a.p[3] = q_small ? blk_xd : nullptr;
            a.n[0] = hc;
            a.n[1] = lr;
            const void* ptrs[4];
            gpu::metal::Access acc[4];
            size_t sz[4];
            int np = 0;
            ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(T) * size_t(lr) * 4u; ++np;
            if (!q_small) {
                ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(T) * size_t(lr) * 4u; ++np;
            } else {
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(T) * size_t(lr); ++np;
                ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(T) * size_t(lr >> 5) * 4u; ++np;
            }
            run_dmtp("dmtp_gate_pre", a, st, {grid_div(lr >> 5, 8), uint32_t(T), 1}, 256,
                     {ptrs, size_t(np), true, nullptr, acc, sz});
        }
        {
            const MatSlot* ms[1] = {&m.up};
            float* ys[1] = {mixw};
            launch_gemm(ms, ys, 1, gate, blk_xq, blk_xd, T, st);
        }
        {
            const bool q_mix = quant_out && q_small;
            DmtpArgs a;
            a.p[0] = mixw;
            a.p[1] = xhat;
            a.p[2] = mixed_out;
            a.p[3] = q_mix ? blk_xq : nullptr;
            a.p[4] = q_mix ? blk_xd : nullptr;
            a.n[0] = hc;
            a.n[1] = N;
            const void* ptrs[5] = {a.p[0], a.p[1], a.p[2], a.p[3], a.p[4]};
            const gpu::metal::Access acc[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                               gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {size_t(T) * size_t(wide) * 4u, size_t(T) * size_t(wide) * 4u,
                                  size_t(T) * size_t(N) * 4u, size_t(T) * size_t(N),
                                  size_t(T) * size_t(N >> 5) * 4u};
            run_dmtp("dmtp_mix_mean", a, st, {grid_div(N >> 5, 8), uint32_t(T), 1}, 256,
                     {ptrs, q_mix ? 5u : 3u, true, nullptr, acc, sz});
        }
    }

    void record_context_f32(const float* taps, int n, const int32_t* pos_dev, int64_t pos0_host,
                            bool l4_only, cudaStream_t st) const {
        const int N = cfg.hidden_size;
        const int KV = cfg.num_kv_heads * cfg.head_dim;
        const int K_tap = (int) cfg.tap_layers.size() * N;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);
        const bool q_big = (wf_big == DmtpWeightFormat::kQ8);

        if (q_small) launch_quant_rows(taps, K_tap, ctx_xq, ctx_xd, n, st);
        {
            const MatSlot* ms[1] = {&fc_w};
            float* ys[1] = {ctx_out};
            launch_gemm(ms, ys, 1, taps, ctx_xq, ctx_xd, n, st);
        }
        {
            DmtpArgs a;
            a.p[0] = ctx_out;
            a.p[1] = hidden_norm;
            a.p[2] = q_big ? nullptr : ctx_norm;
            a.p[3] = q_big ? ctx_xq : nullptr;
            a.p[4] = q_big ? ctx_xd : nullptr;
            a.n[0] = N;
            a.f[0] = cfg.rms_norm_eps;
            const void* ptrs[5];
            gpu::metal::Access acc[5];
            size_t sz[5];
            int np = 0;
            ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(n) * size_t(N) * 4u; ++np;
            ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(N) * 4u; ++np;
            if (!q_big) {
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(n) * size_t(N) * 4u; ++np;
            } else {
                ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(n) * size_t(N); ++np;
                ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(n) * size_t(N >> 5) * 4u; ++np;
            }
            run_dmtp("dmtp_ctx_rms_quant", a, st, {uint32_t(n), 1, 1}, 256,
                     {ptrs, size_t(np), true, nullptr, acc, sz});
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& L = layers[(size_t) l];
            if (l4_only && !L.full) continue;
            const RingBuf& rg = rings[(size_t) l];
            {
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* ys[2] = {ctx_kb, ctx_vb};
                launch_gemm(ms, ys, 2, ctx_norm, ctx_xq, ctx_xd, n, st);
            }
            DmtpArgs a;
            a.p[0] = ctx_kb;
            a.p[1] = ctx_vb;
            a.p[2] = L.k_norm;
            a.p[3] = pos_dev;
            a.p[8] = rope_inv_hi;
            a.p[9] = rope_inv_lo;
            a.n[0] = cfg.rotary_dim;
            a.n[1] = cfg.num_kv_heads;
            a.f[0] = cfg.rms_norm_eps;
            a.i64[0] = rg.cap;
            a.i64[1] = pos0_host;
            const void* ptrs[10];
            gpu::metal::Access acc[10];
            size_t sz[10];
            int np = 0;
            ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(n) * size_t(KV) * 4u; ++np;
            ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(n) * size_t(KV) * 4u; ++np;
            ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(kHeadDim) * 4u; ++np;
            if (pos_dev) { ptrs[np] = pos_dev; acc[np] = gpu::metal::Access::R; sz[np] = 4u; ++np; }
            ptrs[np] = rope_inv_hi; acc[np] = gpu::metal::Access::R; sz[np] = size_t(cfg.rotary_dim >> 1) * 4u; ++np;
            ptrs[np] = rope_inv_lo; acc[np] = gpu::metal::Access::R; sz[np] = size_t(cfg.rotary_dim >> 1) * 4u; ++np;
            if (!rg.q8) {
                a.p[4] = rg.k_f16;
                a.p[5] = rg.v_f16;
                const size_t rb = size_t(rg.cap) * size_t(KV) * 2u;
                ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = rb; ++np;
                ptrs[np] = a.p[5]; acc[np] = gpu::metal::Access::W; sz[np] = rb; ++np;
                run_dmtp("dmtp_ctx_kv_ring_store_f16", a, st, {uint32_t(n), uint32_t(cfg.num_kv_heads), 1}, kHeadDim,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            } else {
                a.p[4] = rg.k_q8;
                a.p[5] = rg.ks_q8;
                a.p[6] = rg.v_q8;
                a.p[7] = rg.vs_q8;
                const size_t cb = size_t(rg.cap) * size_t(KV);
                const size_t sb = size_t(rg.cap) * size_t(KV >> 5) * 2u;
                ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = cb; ++np;
                ptrs[np] = a.p[5]; acc[np] = gpu::metal::Access::W; sz[np] = sb; ++np;
                ptrs[np] = a.p[6]; acc[np] = gpu::metal::Access::W; sz[np] = cb; ++np;
                ptrs[np] = a.p[7]; acc[np] = gpu::metal::Access::W; sz[np] = sb; ++np;
                run_dmtp("dmtp_ctx_kv_ring_store_q8", a, st, {uint32_t(n), uint32_t(cfg.num_kv_heads), 1}, kHeadDim,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
        }
    }

    void record_block_core(const float* emb_in, const float* h_mtp_in, const int32_t* pos_dev, int64_t pos0_host,
                           bool run_head, cudaStream_t st) const {
        const int B = cfg.block_size;
        const int N = cfg.hidden_size;
        const int hc = cfg.hc_count;
        const int wide = hc * N;
        const int ff = cfg.intermediate_size;
        const int AQ = cfg.num_heads * cfg.head_dim;
        const int KV = cfg.num_kv_heads * cfg.head_dim;
        const int G = cfg.conv_group_size;
        const int groups = N / G;
        const int dyn_stride = 4 * groups;
        const int cr = cfg.cond_rank;
        const int Dn = cfg.scored_last - cfg.scored_first + 1;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);
        const bool q_big = (wf_big == DmtpWeightFormat::kQ8);
        const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = (gqa + 3) / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;

        // 1. T1 Prefix Conditioner: delta = up(down(RMSNorm_plain(h_mtp)))
        {
            DmtpArgs a;
            a.p[0] = h_mtp_in;
            a.p[1] = cond_norm;
            a.p[2] = q_small ? nullptr : hn;
            a.p[3] = q_small ? blk_xq : nullptr;
            a.p[4] = q_small ? blk_xd : nullptr;
            a.n[0] = N;
            a.f[0] = cfg.cond_eps;
            const void* ptrs[5];
            gpu::metal::Access acc[5];
            size_t sz[5];
            int np = 0;
            ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(N) * 4u; ++np;
            ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(N) * 4u; ++np;
            if (!q_small) {
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(N) * 4u; ++np;
            } else {
                ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(N); ++np;
                ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(N >> 5) * 4u; ++np;
            }
            run_dmtp("dmtp_conditioner_norm", a, st, {1, 1, 1}, 256, {ptrs, size_t(np), true, nullptr, acc, sz});
        }
        {
            const MatSlot* ms[1] = {&cond_down};
            float* ys[1] = {cd};
            launch_gemm(ms, ys, 1, hn, blk_xq, blk_xd, 1, st);
        }
        if (q_small) launch_quant_rows(cd, cr, blk_xq, blk_xd, 1, st);
        {
            const MatSlot* ms[1] = {&cond_up};
            float* ys[1] = {delta};
            launch_gemm(ms, ys, 1, cd, blk_xq, blk_xd, 1, st);
        }

        // 2. Block init across hc streams with delta on t1_slot
        {
            DmtpArgs a;
            a.p[0] = emb_in;
            a.p[1] = delta;
            a.p[2] = x;
            a.n[0] = cfg.t1_slot;
            a.n[1] = hc;
            a.n[2] = N;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[3] = {size_t(B) * size_t(N) * 4u, size_t(N) * 4u, size_t(B) * size_t(wide) * 4u};
            const uint32_t init_blocks = uint32_t(B * hc) * grid_div(N, 256);
            run_dmtp("dmtp_block_init", a, st, {init_blocks, 1, 1}, 256, {a.p, 3, true, nullptr, acc, sz});
        }

        // 3. 5 Hyper-Connected DFlash2 layers
        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& L = layers[(size_t) l];
            const RingBuf& rg = rings[(size_t) l];

            // --- Attention sublayer ---
            run_mixer(L.mix_a, x, B, mixed, /*quant_out=*/true, st);
            {
                const MatSlot* ms[1] = {&L.conv_a};
                float* ys[1] = {dyn};
                launch_gemm(ms, ys, 1, mixed, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = mixed;
                a.p[1] = dyn;
                a.p[2] = L.base_a;
                a.p[3] = q_big ? nullptr : xc;
                a.p[4] = q_big ? blk_xq : nullptr;
                a.p[5] = q_big ? blk_xd : nullptr;
                a.n[0] = N;
                a.n[1] = G;
                a.n[2] = dyn_stride;
                const void* ptrs[6];
                gpu::metal::Access acc[6];
                size_t sz[6];
                int np = 0;
                ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(N) * 4u; ++np;
                ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(dyn_stride) * 4u; ++np;
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(4) * size_t(N) * 4u; ++np;
                if (!q_big) {
                    ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N) * 4u; ++np;
                } else {
                    ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N); ++np;
                    ptrs[np] = a.p[5]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N >> 5) * 4u; ++np;
                }
                run_dmtp("dmtp_dyn_conv2_prepare", a, st, {grid_div(N >> 5, 8), uint32_t(B), 1}, 256,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
            {
                const MatSlot* ms[3] = {&L.q_gate, &L.k_proj, &L.v_proj};
                float* ys[3] = {qfull, kb, vb};
                launch_gemm(ms, ys, 3, xc, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = qfull;
                a.p[1] = kb;
                a.p[2] = vb;
                a.p[3] = L.q_norm;
                a.p[4] = L.k_norm;
                a.p[5] = pos_dev;
                a.p[6] = qo;
                a.p[12] = rope_inv_hi;
                a.p[13] = rope_inv_lo;
                a.n[0] = cfg.rotary_dim;
                a.n[1] = cfg.num_heads;
                a.n[2] = cfg.num_kv_heads;
                a.f[0] = cfg.rms_norm_eps;
                a.i64[0] = rg.cap;
                a.i64[1] = pos0_host;
                const void* ptrs[14];
                gpu::metal::Access acc[14];
                size_t sz[14];
                int np = 0;
                ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(2 * AQ) * 4u; ++np;
                ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(KV) * 4u; ++np;
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(KV) * 4u; ++np;
                ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(kHeadDim) * 4u; ++np;
                ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(kHeadDim) * 4u; ++np;
                if (pos_dev) { ptrs[np] = pos_dev; acc[np] = gpu::metal::Access::R; sz[np] = 4u; ++np; }
                ptrs[np] = a.p[6]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(AQ) * 4u; ++np;
                ptrs[np] = rope_inv_hi; acc[np] = gpu::metal::Access::R; sz[np] = size_t(cfg.rotary_dim >> 1) * 4u; ++np;
                ptrs[np] = rope_inv_lo; acc[np] = gpu::metal::Access::R; sz[np] = size_t(cfg.rotary_dim >> 1) * 4u; ++np;
                if (!rg.q8) {
                    a.p[7] = rg.k_f16;
                    a.p[8] = rg.v_f16;
                    const size_t rb = size_t(rg.cap) * size_t(KV) * 2u;
                    ptrs[np] = a.p[7]; acc[np] = gpu::metal::Access::W; sz[np] = rb; ++np;
                    ptrs[np] = a.p[8]; acc[np] = gpu::metal::Access::W; sz[np] = rb; ++np;
                    run_dmtp("dmtp_block_qk_prepare_ring_f16", a, st,
                             {uint32_t(B), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHeadDim,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                } else {
                    a.p[7] = rg.k_q8;
                    a.p[8] = rg.ks_q8;
                    a.p[9] = rg.v_q8;
                    a.p[10] = rg.vs_q8;
                    const size_t cb = size_t(rg.cap) * size_t(KV);
                    const size_t sb = size_t(rg.cap) * size_t(KV >> 5) * 2u;
                    ptrs[np] = a.p[7]; acc[np] = gpu::metal::Access::W; sz[np] = cb; ++np;
                    ptrs[np] = a.p[8]; acc[np] = gpu::metal::Access::W; sz[np] = sb; ++np;
                    ptrs[np] = a.p[9]; acc[np] = gpu::metal::Access::W; sz[np] = cb; ++np;
                    ptrs[np] = a.p[10]; acc[np] = gpu::metal::Access::W; sz[np] = sb; ++np;
                    run_dmtp("dmtp_block_qk_prepare_ring_q8", a, st,
                             {uint32_t(B), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHeadDim,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                }
            }

            // Split-K zero-smem HD=256 GQA ring attention + fused sigmoid gate & optional Q8 quant
            const int64_t win = L.full ? (full_window > 0 ? (int64_t) full_window + 1 : 0)
                                       : ((int64_t) cfg.sliding_window + 1);
            {
                DmtpArgs a;
                a.p[0] = qo;
                a.p[5] = pos_dev;
                a.p[6] = att_part;
                a.n[0] = B;
                a.n[1] = cfg.num_heads;
                a.n[2] = cfg.num_kv_heads;
                a.n[3] = q_tiles;
                a.f[0] = attn_scale;
                a.i64[0] = rg.cap;
                a.i64[1] = win;
                a.i64[2] = 0;
                a.i64[3] = pos0_host;
                const void* ptrs[8];
                gpu::metal::Access acc[8];
                size_t sz[8];
                int np = 0;
                ptrs[np] = qo; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(AQ) * 4u; ++np;
                if (pos_dev) { ptrs[np] = pos_dev; acc[np] = gpu::metal::Access::R; sz[np] = 4u; ++np; }
                ptrs[np] = att_part; acc[np] = gpu::metal::Access::W; sz[np] = att_part_bytes; ++np;
                if (!rg.q8) {
                    a.p[1] = rg.k_f16;
                    a.p[3] = rg.v_f16;
                    const size_t rb = size_t(rg.cap) * size_t(KV) * 2u;
                    ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = rb; ++np;
                    ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::R; sz[np] = rb; ++np;
                    run_dmtp("dmtp_attn_part_f16", a, st, {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), 1}, 128,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                } else {
                    a.p[1] = rg.k_q8;
                    a.p[2] = rg.ks_q8;
                    a.p[3] = rg.v_q8;
                    a.p[4] = rg.vs_q8;
                    const size_t cb = size_t(rg.cap) * size_t(KV);
                    const size_t sb = size_t(rg.cap) * size_t(KV >> 5) * 2u;
                    ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = cb; ++np;
                    ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::R; sz[np] = sb; ++np;
                    ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::R; sz[np] = cb; ++np;
                    ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::R; sz[np] = sb; ++np;
                    run_dmtp("dmtp_attn_part_q8", a, st, {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), 1}, 128,
                             {ptrs, size_t(np), true, nullptr, acc, sz});
                }
            }
            {
                DmtpArgs a;
                a.p[0] = att_part;
                a.p[1] = pos_dev;
                a.p[2] = qfull;
                a.p[3] = q_big ? nullptr : ga;
                a.p[4] = q_big ? blk_xq : nullptr;
                a.p[5] = q_big ? blk_xd : nullptr;
                a.n[0] = B;
                a.n[1] = cfg.num_heads;
                a.i64[0] = win;
                a.i64[1] = 0;
                a.i64[2] = pos0_host;
                const void* ptrs[6];
                gpu::metal::Access acc[6];
                size_t sz[6];
                int np = 0;
                ptrs[np] = att_part; acc[np] = gpu::metal::Access::R; sz[np] = att_part_bytes; ++np;
                if (pos_dev) { ptrs[np] = pos_dev; acc[np] = gpu::metal::Access::R; sz[np] = 4u; ++np; }
                ptrs[np] = qfull; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(2 * AQ) * 4u; ++np;
                if (!q_big) {
                    ptrs[np] = ga; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(AQ) * 4u; ++np;
                } else {
                    ptrs[np] = blk_xq; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(AQ); ++np;
                    ptrs[np] = blk_xd; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(AQ >> 5) * 4u; ++np;
                }
                run_dmtp("dmtp_attn_merge_gate", a, st, {uint32_t(cfg.num_heads), uint32_t(B), 1}, kHeadDim,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
            {
                const MatSlot* ms[1] = {&L.o_proj};
                float* ys[1] = {out};
                launch_gemm(ms, ys, 1, ga, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = out;
                a.p[1] = dyn + 2 * groups;
                a.p[2] = L.base_a + 2 * N;
                a.p[3] = inj;
                a.p[4] = x;
                a.n[0] = hc;
                a.n[1] = N;
                a.n[2] = G;
                a.n[3] = dyn_stride;
                a.f[0] = 0.0f;
                const gpu::metal::Access acc[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                   gpu::metal::Access::R, gpu::metal::Access::R,
                                                   gpu::metal::Access::RW};
                const size_t sz[5] = {size_t(B) * size_t(N) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                      size_t(2) * size_t(N) * 4u, size_t(B) * size_t(hc) * 4u,
                                      size_t(B) * size_t(wide) * 4u};
                run_dmtp("dmtp_dyn_conv2_finish_combine", a, st, {uint32_t(B), 1, 1}, 256,
                         {a.p, 5, true, nullptr, acc, sz});
            }

            // --- MLP sublayer ---
            run_mixer(L.mix_m, x, B, mixed, /*quant_out=*/true, st);
            {
                const MatSlot* ms[1] = {&L.conv_f};
                float* ys[1] = {dyn};
                launch_gemm(ms, ys, 1, mixed, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = mixed;
                a.p[1] = dyn;
                a.p[2] = L.base_f;
                a.p[3] = q_big ? nullptr : xc;
                a.p[4] = q_big ? blk_xq : nullptr;
                a.p[5] = q_big ? blk_xd : nullptr;
                a.n[0] = N;
                a.n[1] = G;
                a.n[2] = dyn_stride;
                const void* ptrs[6];
                gpu::metal::Access acc[6];
                size_t sz[6];
                int np = 0;
                ptrs[np] = a.p[0]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(N) * 4u; ++np;
                ptrs[np] = a.p[1]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(dyn_stride) * 4u; ++np;
                ptrs[np] = a.p[2]; acc[np] = gpu::metal::Access::R; sz[np] = size_t(4) * size_t(N) * 4u; ++np;
                if (!q_big) {
                    ptrs[np] = a.p[3]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N) * 4u; ++np;
                } else {
                    ptrs[np] = a.p[4]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N); ++np;
                    ptrs[np] = a.p[5]; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(N >> 5) * 4u; ++np;
                }
                run_dmtp("dmtp_dyn_conv2_prepare", a, st, {grid_div(N >> 5, 8), uint32_t(B), 1}, 256,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
            {
                const MatSlot* ms[2] = {&L.gate_proj, &L.up_proj};
                float* ys[2] = {g_mlp, u_mlp};
                launch_gemm(ms, ys, 2, xc, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = g_mlp;
                a.p[1] = u_mlp;
                a.p[2] = q_big ? nullptr : swi;
                a.p[3] = q_big ? blk_xq : nullptr;
                a.p[4] = q_big ? blk_xd : nullptr;
                a.n[0] = ff;
                const void* ptrs[5];
                gpu::metal::Access acc[5];
                size_t sz[5];
                int np = 0;
                ptrs[np] = g_mlp; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(ff) * 4u; ++np;
                ptrs[np] = u_mlp; acc[np] = gpu::metal::Access::R; sz[np] = size_t(B) * size_t(ff) * 4u; ++np;
                if (!q_big) {
                    ptrs[np] = swi; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(ff) * 4u; ++np;
                } else {
                    ptrs[np] = blk_xq; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(ff); ++np;
                    ptrs[np] = blk_xd; acc[np] = gpu::metal::Access::W; sz[np] = size_t(B) * size_t(ff >> 5) * 4u; ++np;
                }
                run_dmtp("dmtp_swiglu_quant", a, st, {grid_div(ff >> 5, 8), uint32_t(B), 1}, 256,
                         {ptrs, size_t(np), true, nullptr, acc, sz});
            }
            {
                const MatSlot* ms[1] = {&L.down_proj};
                float* ys[1] = {out};
                launch_gemm(ms, ys, 1, swi, blk_xq, blk_xd, B, st);
            }
            {
                DmtpArgs a;
                a.p[0] = out;
                a.p[1] = dyn + 2 * groups;
                a.p[2] = L.base_f + 2 * N;
                a.p[3] = inj;
                a.p[4] = x;
                a.n[0] = hc;
                a.n[1] = N;
                a.n[2] = G;
                a.n[3] = dyn_stride;
                a.f[0] = cfg.clip_mlp_output;
                const gpu::metal::Access acc[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                   gpu::metal::Access::R, gpu::metal::Access::R,
                                                   gpu::metal::Access::RW};
                const size_t sz[5] = {size_t(B) * size_t(N) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                      size_t(2) * size_t(N) * 4u, size_t(B) * size_t(hc) * 4u,
                                      size_t(B) * size_t(wide) * 4u};
                run_dmtp("dmtp_dyn_conv2_finish_combine", a, st, {uint32_t(B), 1, 1}, 256,
                         {a.p, 5, true, nullptr, acc, sz});
            }
        }

        // 4. Final HC mixer on scored rows [scored_first .. scored_last] (Dn = 6, NO final layernorm)
        run_mixer(final_mix, x + size_t(cfg.scored_first) * size_t(wide), Dn, hidden, /*quant_out=*/false, st);

        if (!run_head || !head_bound) return;

        // 5. Target LM head over Dn = 6 scored rows + top-16 streaming
        if (head_timing && !graphs_on && ev_head_a) cudaEventRecord(ev_head_a, st);
        if (head_type == 0u) {
            gemv_f32(static_cast<const float*>(head_w), hidden, logits, N, (int) n_dvocab, (int) n_dvocab, Dn, st);
        } else if (head_type == 30u) {
            gemv_bf16(static_cast<const uint16_t*>(head_w), hidden, logits, N, (int) n_dvocab, (int) n_dvocab, Dn, st);
        } else {
            bool planar_done = false;
            if (head_type == 14u && poly::metal_planar_pack_registry_active()) {
                int64_t no_full = 0;
                if (poly::metal_planar_pack_query_entry(head_w, nullptr, &no_full) ==
                    poly::PlanarPackFormat::Q6_K_N8) {
                    if (head_indexed) {
                        poly::planar_q6_n8_gemm_f32_indexed(
                            head_w, dvocab, (int) n_dvocab, (int) no_full,
                            hidden, logits, N, Dn, st, poly::metal_fast_math_enabled());
                    } else {
                        if (n_dvocab != no_full && ((n_dvocab & 7) != 0 || (no_full & 7) != 0)) {
                            poly::metal_planar_q6_n8_abort_unsupported("dmtp_head(unaligned head slice)", head_w);
                        }
                        poly::planar_q6_n8_gemm_f32(
                            head_w, hidden, logits, N, (int) n_dvocab, Dn, st,
                            poly::metal_fast_math_enabled());
                    }
                    planar_done = true;
                }
            }
            if (!planar_done) {
                kernels::native_quantize_q8_1(hidden, xq_head, N, Dn, st);
                if (head_indexed) {
                    const size_t x_row_b = kernels::native_q8_1_bytes(N);
                    for (int r0 = 0; r0 < Dn; r0 += 8) {
                        const int rc = std::min(8, Dn - r0);
                        mmvq_rows_indexed((int) head_type, head_w, dvocab,
                                          static_cast<const uint8_t*>(xq_head) + size_t(r0) * x_row_b,
                                          logits + size_t(r0) * size_t(n_dvocab), N, (int) n_dvocab, rc, st);
                    }
                } else {
                    kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, Dn, st);
                }
            }
        }
        if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (Dn * n_dvocab), false, st);

        float* cval = topscratch;
        int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + size_t(Dn) * size_t(kTopBlocks) * size_t(kTopK));
        {
            DmtpArgs a;
            a.p[0] = logits;
            a.p[1] = cval;
            a.p[2] = cidx;
            a.n[0] = (int) n_dvocab;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[3] = {size_t(Dn) * size_t(n_dvocab) * 4u,
                                  size_t(Dn) * size_t(kTopBlocks) * size_t(kTopK) * 4u,
                                  size_t(Dn) * size_t(kTopBlocks) * size_t(kTopK) * 4u};
            run_dmtp("dmtp_topk_part", a, st, {uint32_t(Dn), uint32_t(kTopBlocks), 1}, 256,
                     {a.p, 3, true, nullptr, acc, sz});
        }
        {
            DmtpArgs a;
            a.p[0] = cval;
            a.p[1] = cidx;
            a.p[2] = dvocab;
            a.p[3] = topval;
            a.p[4] = toptok;
            const void* ptrs[5];
            gpu::metal::Access acc[5];
            size_t sz[5];
            int np = 0;
            ptrs[np] = cval; acc[np] = gpu::metal::Access::R; sz[np] = size_t(Dn) * size_t(kTopBlocks) * size_t(kTopK) * 4u; ++np;
            ptrs[np] = cidx; acc[np] = gpu::metal::Access::R; sz[np] = size_t(Dn) * size_t(kTopBlocks) * size_t(kTopK) * 4u; ++np;
            if (dvocab) { ptrs[np] = dvocab; acc[np] = gpu::metal::Access::R; sz[np] = size_t(n_dvocab) * 4u; ++np; }
            ptrs[np] = topval; acc[np] = gpu::metal::Access::W; sz[np] = size_t(Dn) * size_t(kTopK) * 4u; ++np;
            ptrs[np] = toptok; acc[np] = gpu::metal::Access::W; sz[np] = size_t(Dn) * size_t(kTopK) * 4u; ++np;
            run_dmtp("dmtp_topk_merge", a, st, {uint32_t(Dn), 1, 1}, 256, {ptrs, size_t(np), true, nullptr, acc, sz});
        }
        if (head_timing && !graphs_on && ev_head_b) cudaEventRecord(ev_head_b, st);

        // Selector hidden projection (single-stream for clean Metal ICB capture)
        {
            const MatSlot* ms[1] = {&sel_h};
            float* ys[1] = {hsel};
            launch_gemm(ms, ys, 1, hidden, nullptr, nullptr, Dn, st);
        }

        // 6. Candidate selector walk starting from T1
        {
            DmtpArgs a;
            a.p[0] = hsel;
            a.p[1] = topval;
            a.p[2] = toptok;
            a.p[3] = pred_cb;
            a.p[4] = succ_cb;
            a.p[5] = d_tok + cfg.t1_slot;
            a.p[6] = out_tok;
            a.p[7] = out_prob;
            a.p[8] = d_meta + 8;
            a.p[9] = m_out_q_ids;
            a.p[10] = m_out_q_p;
            a.i64[0] = cfg.vocab_size;
            a.n[0] = cfg.selector_rank;
            a.n[1] = Dn;
            const size_t cb_bytes = cb_q4 ? (size_t(cfg.vocab_size) * size_t(cfg.selector_rank >> 5) * 18u)
                                          : (size_t(cfg.vocab_size) * size_t(cfg.selector_rank) * 2u);
            if (tree_on && d_tree) {
                a.p[11] = d_tree;
                a.p[12] = d_tok;
                a.n[2] = tree_max_width;
                a.f[0] = tree_temp;
                a.f[1] = tree_decay;
                const gpu::metal::Access acc[13] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::R};
                const size_t sz[13] = {
                    size_t(Dn) * size_t(cfg.selector_rank) * 4u, size_t(Dn) * size_t(kTopK) * 4u,
                    size_t(Dn) * size_t(kTopK) * 4u, cb_bytes, cb_bytes, 4u,
                    size_t(Dn) * 4u, size_t(Dn) * 4u, 20u,
                    size_t(kMaxDrafts) * size_t(kTopK) * 4u, size_t(kMaxDrafts) * size_t(kTopK) * 4u,
                    sizeof(PolyTreeSpec), 4u};
                run_dmtp(cb_q4 ? "dmtp_select_tree_q4" : "dmtp_select_tree_bf16", a, st, {1, 1, 1}, 256,
                         {a.p, 13, true, nullptr, acc, sz});
            } else {
                const gpu::metal::Access acc[11] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sz[11] = {
                    size_t(Dn) * size_t(cfg.selector_rank) * 4u, size_t(Dn) * size_t(kTopK) * 4u,
                    size_t(Dn) * size_t(kTopK) * 4u, cb_bytes, cb_bytes, 4u,
                    size_t(Dn) * 4u, size_t(Dn) * 4u, 20u,
                    size_t(kMaxDrafts) * size_t(kTopK) * 4u, size_t(kMaxDrafts) * size_t(kTopK) * 4u};
                run_dmtp(cb_q4 ? "dmtp_select_q4" : "dmtp_select_bf16", a, st, {1, 1, 1}, 256,
                         {a.p, 11, true, nullptr, acc, sz});
            }
        }
    }

    void record_draft_round(cudaStream_t st) const {
        const int B = cfg.block_size;
        const int N = cfg.hidden_size;
        const int Dn = cfg.scored_last - cfg.scored_first + 1;

        launch_copy_i32(d_meta, m_meta, 16, st);
        launch_copy_i32(d_tok, d_meta + 1, 1, st);
        launch_copy_i32(d_tok + cfg.t1_slot, t1_tok_src, 1, st);
        launch_copy_i32(d_tok + 2, d_meta + 2, B - 2, st);

        if (embed_kind == EmbedKind::kDeviceBuf) {
            DmtpArgs a;
            a.p[0] = tok_embd_dev;
            a.p[1] = d_tok;
            a.p[2] = emb;
            a.i64[0] = tok_embd_vocab;
            a.n[0] = (int) tok_embd_type;
            a.n[1] = N;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[3] = {0u, size_t(B) * 4u, size_t(B) * size_t(N) * 4u};
            run_dmtp("dmtp_embed_gather", a, st, {grid_div(N, 256), uint32_t(B), 1}, 256,
                     {a.p, 3, true, nullptr, acc, sz});
        } else {
            DmtpArgs a;
            a.p[0] = m_emb_pair;
            a.p[1] = mask_rows_dev;
            a.p[2] = emb;
            a.n[0] = N;
            a.n[1] = B;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[3] = {size_t(2) * size_t(N) * 4u, size_t(B - 2) * size_t(N) * 4u,
                                  size_t(B) * size_t(N) * 4u};
            run_dmtp("dmtp_host_embed_fill", a, st, {grid_div(N, 256), 1, 1}, 256, {a.p, 3, true, nullptr, acc, sz});
        }

        record_block_core(emb, h_mtp_src, d_meta, 0, /*run_head=*/true, st);

        {
            DmtpArgs a;
            a.p[0] = d_tok + cfg.t1_slot;
            a.p[1] = t1_prob_src;
            a.p[2] = out_tok;
            a.p[3] = out_prob;
            a.p[4] = m_out_ids;
            a.p[5] = m_out_conf;
            a.n[0] = Dn;
            const gpu::metal::Access acc[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                               gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[6] = {4u, 4u, size_t(Dn) * 4u, size_t(Dn) * 4u, size_t(Dn + 1) * 4u, size_t(Dn + 1) * 4u};
            run_dmtp("dmtp_pack_outputs", a, st, {1, 1, 1}, 32, {a.p, 6, true, nullptr, acc, sz});
        }
    }

    bool capture_draft_graph(std::string& err) {
        if (draft_graph) return true;
        if (!t1_tok_src || !t1_prob_src || !h_mtp_src) {
            err = "dmtp_poly: MTP draft sources not wired before capture";
            return false;
        }
        if (embed_kind == EmbedKind::kNone) {
            err = "dmtp_poly: embeddings not bound before capture";
            return false;
        }
        const bool live_head_planar = head_planar_live();
        if (live_head_planar) {
            const int Dn = cfg.scored_last - cfg.scored_first + 1;
            if (!poly::metal_planar_q6_n8_ensure_f16_scratch(cs, size_t(std::max(32, Dn)) * size_t(cfg.hidden_size))) {
                err = "dmtp_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
                return false;
            }
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dmtp_poly: cudaStreamBeginCapture failed";
            return false;
        }
        bool ok = true;
        try {
            record_draft_round(cs);
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&draft_graph, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dmtp_poly: draft graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        draft_graph_head_planar_q6k = live_head_planar;
        cudaGraphDestroy(graph);
        cudaGraphUpload(draft_graph, cs);
        cudaStreamSynchronize(cs);
        return true;
    }
};

// ============================================================================
// Public DmtpDrafter API
// ============================================================================

DmtpDrafter::DmtpDrafter() = default;
DmtpDrafter::~DmtpDrafter() { delete impl_; }

DmtpWeightFormat DmtpDrafter::parse_weight_format(const char* s, DmtpWeightFormat fallback) {
    if (!s || !*s) return fallback;
    std::string v(s);
    for (char& c : v) c = (char) std::tolower((unsigned char) c);
    if (v == "auto") return DmtpWeightFormat::kAuto;
    if (v == "bf16" || v == "fp16") return DmtpWeightFormat::kBF16;
    if (v == "q8" || v == "q8_0" || v == "int8") return DmtpWeightFormat::kQ8;
    if (v == "nvfp4" || v == "fp4") return DmtpWeightFormat::kNVFP4;
    return fallback;
}

int DmtpDrafter::resolve_full_window(int requested, int max_context, size_t gpu_total_bytes) {
    int req = requested;
    if (req < 0) {
        if (const char* env = std::getenv("STRATA_POLY_DMTP_FULL_WINDOW"); env && *env) {
            std::string s(env);
            for (char& c : s) c = (char) std::tolower((unsigned char) c);
            if (s != "auto") {
                req = std::atoi(s.c_str());
                if (req < 0) req = -1;
            }
        }
    }
    if (req == 0) return 0;
    if (req > 0) return req;
    const bool large_vram = (gpu_total_bytes >= (size_t(20) << 30));
    if (large_vram && max_context <= 65536) return 0;
    return 16384;
}

bool DmtpDrafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    delete impl_;
    impl_ = nullptr;

    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }
    if (!fs::is_regular_file(cfg_path, ec) || !fs::is_regular_file(st_path, ec)) {
        err = "dmtp_poly: expected config.json and model.safetensors in " + path;
        return false;
    }

    std::string cfg_raw;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) { err = "dmtp_poly: cannot open " + cfg_path; return false; }
        cfg_raw.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal root;
    JsonParser jp{cfg_raw.data(), cfg_raw.data() + cfg_raw.size()};
    std::string jerr;
    if (!jp.parse(root, jerr) || root.type != JsonVal::kObj) {
        err = "dmtp_poly: malformed config.json (" + jerr + ")";
        return false;
    }
    const JsonVal* dc = root.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dmtp_poly: config.json missing dflash_config";
        return false;
    }

    Config C;
    C.hidden_size = get_i(root, "hidden_size", 0);
    C.num_layers = get_i(root, "num_hidden_layers", 0);
    C.num_heads = get_i(root, "num_attention_heads", 0);
    C.num_kv_heads = get_i(root, "num_key_value_heads", 0);
    C.head_dim = get_i(root, "head_dim", 256);
    C.intermediate_size = get_i(root, "intermediate_size", 0);
    C.vocab_size = get_i64(root, "vocab_size", 0);
    C.rms_norm_eps = get_f(root, "rms_norm_eps", 1e-6f);
    C.rope_theta = get_f(root, "rope_theta", 10000000.0f);
    const float partial_rot = get_f(root, "partial_rotary_factor", 0.25f);
    C.rotary_dim = (int) std::llround((double) partial_rot * (double) C.head_dim);
    C.is_causal = get_b(root, "is_causal", false);
    C.block_size = get_i(*dc, "block_size", get_i(root, "block_size", 8));
    C.sliding_window = get_i(*dc, "swa_window_size", 2048);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.hc_count = get_i(*dc, "hc_count", 4);
    C.hc_lowrank = get_i(*dc, "hc_lowrank", 256);
    C.cond_rank = get_i(*dc, "mtp_t1_residual_rank", 256);
    C.cond_eps = get_f(*dc, "mtp_t1_residual_eps", 1e-6f);
    C.t1_slot = get_i(*dc, "mtp_t1_input_slot", 1);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.mask_token_id = get_i(*dc, "mask_token_id", 248280);
    C.clip_mlp_output = get_f(*dc, "clip_mlp_output", 1000.0f);

    if (get_s(*dc, "mask_mode") != "consecutive" ||
        get_s(*dc, "target_hidden_source") != "post_next_hc_mix" ||
        get_s(*dc, "hc_method") != "gated_residual_simple" ||
        get_s(*dc, "conv_type") != "dflash2" ||
        get_s(*dc, "mtp_t1_residual_type") != "frozen_t1_lowrank_rmsnorm" ||
        !get_b(*dc, "use_attn_output_gate", false) ||
        !get_b(*dc, "use_final_hc_mixer", false) ||
        !get_b(*dc, "mtp", false) ||
        !get_b(*dc, "mtp_t1_residual", false) ||
        get_b(*dc, "has_final_layernorm", true) ||
        get_b(*dc, "mtp_t1_residual_norm_zero_centered_gamma", true)) {
        err = "dmtp_poly: unsupported dflash_config flags for DMTP drafter";
        return false;
    }

    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& v : tl->arr) C.tap_layers.push_back((int) v.i64);
    }
    if (const JsonVal* fl = dc->get("full_attention_layer_ids"); fl && fl->type == JsonVal::kArr) {
        for (const auto& v : fl->arr) C.full_attention_layers.push_back((int) v.i64);
    }
    if (const JsonVal* sr = dc->get("scored_query_slots"); sr && sr->type == JsonVal::kArr && !sr->arr.empty()) {
        C.scored_first = (int) sr->arr.front().i64;
        C.scored_last = (int) sr->arr.back().i64;
        for (size_t i = 0; i < sr->arr.size(); ++i) {
            if ((int) sr->arr[i].i64 != C.scored_first + (int) i) {
                err = "dmtp_poly: scored_query_slots must be contiguous";
                return false;
            }
        }
    }

    if (C.block_size != 8 || C.num_layers < 1 || C.hidden_size <= 0 || C.hidden_size % 256 != 0 ||
        C.head_dim != 256 || C.num_kv_heads < 1 || C.num_heads % C.num_kv_heads != 0 ||
        (C.num_heads / C.num_kv_heads != 8 && C.num_heads / C.num_kv_heads != 16) ||
        C.rotary_dim < 2 || C.rotary_dim % 2 != 0 || C.rotary_dim > C.head_dim ||
        C.intermediate_size <= 0 || C.intermediate_size % 256 != 0 ||
        C.conv_kernel_size != 2 || C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        C.hc_count < 1 || C.hc_count > kMaxHc ||
        C.hc_lowrank <= 0 || C.hc_lowrank % 256 != 0 ||
        C.cond_rank <= 0 || C.cond_rank % 256 != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        C.is_causal || C.t1_slot != 1 || C.scored_first != 1 || C.scored_last != C.block_size - 2 ||
        C.tap_layers.empty() || C.mask_token_id < 0 || C.mask_token_id + C.block_size > C.vocab_size) {
        err = "dmtp_poly: unsupported DMTP geometry in config.json";
        return false;
    }
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dmtp_poly: hidden_size mismatch (" + std::to_string(C.hidden_size) + " vs target " +
              std::to_string(opts.target_n_embd) + ")";
        return false;
    }
    if (opts.target_hc > 0 && C.hc_count != opts.target_hc) {
        err = "dmtp_poly: hc_count mismatch (" + std::to_string(C.hc_count) + " vs target " +
              std::to_string(opts.target_hc) + ")";
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size != opts.target_n_vocab) {
        err = "dmtp_poly: vocab_size mismatch (" + std::to_string(C.vocab_size) + " vs target " +
              std::to_string(opts.target_n_vocab) + ")";
        return false;
    }
    if (opts.target_n_layer > 0) {
        for (int t : C.tap_layers) {
            if (t < 0 || t >= opts.target_n_layer) {
                err = "dmtp_poly: tap layer " + std::to_string(t) + " out of target range";
                return false;
            }
        }
    }

    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    auto impl = std::make_unique<Impl>();
    impl->cfg = C;
    impl->device = device;
    impl->cb_q4 = opts.codebook_q4;

    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    if (const char* g = std::getenv("STRATA_POLY_DMTP_GRAPHS"); g && g[0] == '0') impl->graphs_on = false;

    DmtpWeightFormat wf = opts.weights;
    if (wf == DmtpWeightFormat::kAuto) {
        wf = parse_weight_format(std::getenv("STRATA_POLY_DMTP_WEIGHTS"), DmtpWeightFormat::kAuto);
    }
    impl->wf_req = wf;
    if (wf == DmtpWeightFormat::kBF16) {
        impl->wf_big = DmtpWeightFormat::kBF16;
        impl->wf_small = DmtpWeightFormat::kBF16;
    } else {
        impl->wf_big = DmtpWeightFormat::kQ8;
        impl->wf_small = DmtpWeightFormat::kQ8;
    }

    const int max_ctx = std::max(opts.max_context, C.sliding_window + 64);
    impl->full_window = resolve_full_window(opts.full_window, max_ctx, total_b);
    const int eff_l4_span = (impl->full_window > 0) ? std::min(max_ctx, impl->full_window) : max_ctx;
    impl->full_cap = std::max(C.sliding_window + 64, eff_l4_span + 64);
    int l4_q8_req = opts.l4_kv_q8;
    if (l4_q8_req < 0) {
        if (const char* env = std::getenv("STRATA_POLY_DMTP_L4_Q8"); env && *env) {
            if (env[0] == '0') l4_q8_req = 0;
            else if (env[0] == '1') l4_q8_req = 1;
        }
    }
    impl->l4_q8 = (l4_q8_req >= 0) ? (l4_q8_req != 0) : (impl->full_cap > 4096);
    if (const char* ht = std::getenv("STRATA_POLY_DMTP_HEAD_TIMING"); ht && ht[0] == '1') {
        impl->head_timing = true;
        impl->graphs_on = false;
    }

    if (cudaStreamCreate(&impl->cs) != cudaSuccess ||
        cudaEventCreate(&impl->ev_t0) != cudaSuccess ||
        cudaEventCreate(&impl->ev_t1) != cudaSuccess) {
        err = "dmtp_poly: failed creating Metal stream/events";
        return false;
    }
    if (impl->head_timing) {
        if (cudaEventCreate(&impl->ev_head_a) != cudaSuccess || cudaEventCreate(&impl->ev_head_b) != cudaSuccess) {
            err = "dmtp_poly: failed creating head timing events";
            return false;
        }
    }

    const int N = C.hidden_size, hc = C.hc_count, wide = hc * N, lr = C.hc_lowrank, cr = C.cond_rank;
    const int AQ = C.num_heads * C.head_dim, KV = C.num_kv_heads * C.head_dim, ff = C.intermediate_size;
    const int NT = (int) C.tap_layers.size();
    const int conv_rows = 4 * (N / C.conv_group_size);
    const int R = C.selector_rank;

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) { err = "dmtp_poly: failed to open " + st_path; return false; }

    const size_t max_mat_elems = std::max<size_t>({
        (size_t) N * (size_t) N * (size_t) NT,
        (size_t) 2 * (size_t) AQ * (size_t) N,
        (size_t) 2 * (size_t) ff * (size_t) N,
        (size_t) wide * (size_t) std::max(lr, hc),
        (size_t) C.vocab_size * (size_t) R,
    });
    std::vector<uint16_t> host_buf;
    uint16_t* d_stage = nullptr;
    if (cudaMalloc((void**) &d_stage, max_mat_elems * 2) != cudaSuccess) {
        err = "dmtp_poly: out of device memory for load staging";
        return false;
    }
    struct StageFree {
        uint16_t*& p;
        ~StageFree() { if (p) cudaFree(p); }
    } free_stage{d_stage};

    auto read_bf16 = [&](const std::string& name, std::initializer_list<int64_t> want,
                         std::vector<uint16_t>& dst) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) { err = "dmtp_poly: missing tensor " + name; return false; }
        if (e->dtype != "BF16") { err = "dmtp_poly: tensor " + name + " is " + e->dtype + ", expected BF16"; return false; }
        if (!has_shape(*e, want)) { err = "dmtp_poly: wrong shape for tensor " + name; return false; }
        int64_t elems = 1;
        for (int64_t w : want) elems *= w;
        if (e->bytes != (uint64_t) elems * 2) { err = "dmtp_poly: wrong byte size for " + name; return false; }
        dst.resize((size_t) elems);
        sf.seekg((std::streamoff) e->offset);
        sf.read(reinterpret_cast<char*>(dst.data()), (std::streamsize) e->bytes);
        if (!sf) { err = "dmtp_poly: short read on " + name; return false; }
        return true;
    };

    try {
        auto upload_f32 = [&](const std::string& name, std::initializer_list<int64_t> want, float add) -> const float* {
            if (!read_bf16(name, want, host_buf)) return nullptr;
            const size_t n = host_buf.size();
            float* d = (float*) impl->dmalloc(n * sizeof(float), err, name.c_str());
            if (!d) return nullptr;
            if (cudaMemcpy(d_stage, host_buf.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dmtp_poly: H2D failed on " + name;
                return nullptr;
            }
            DmtpArgs a;
            a.p[0] = d_stage;
            a.p[1] = d;
            a.i64[0] = (int64_t) n;
            a.f[0] = add;
            const gpu::metal::Access acc[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[2] = {n * 2u, n * 4u};
            run_dmtp("dmtp_bf16_to_f32", a, impl->cs, {grid_div((int64_t) n, 256), 1, 1}, 256,
                     {a.p, 2, true, nullptr, acc, sz});
            cudaStreamSynchronize(impl->cs);
            return d;
        };

        auto upload_raw_bf16 = [&](const std::string& name, std::initializer_list<int64_t> want) -> const uint16_t* {
            if (!read_bf16(name, want, host_buf)) return nullptr;
            const size_t bytes = host_buf.size() * 2;
            uint16_t* d = (uint16_t*) impl->dmalloc(bytes, err, name.c_str());
            if (!d || cudaMemcpy(d, host_buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (err.empty()) err = "dmtp_poly: H2D failed on " + name;
                return nullptr;
            }
            return d;
        };

        auto upload_mat_from_host = [&](DmtpWeightFormat fmt, const uint16_t* src, int rows, int K,
                                        const char* what) -> MatSlot {
            MatSlot m;
            m.fmt = fmt;
            m.n_out = rows;
            m.n_in = K;
            const size_t elems = size_t(rows) * size_t(K);
            if (fmt == DmtpWeightFormat::kBF16) {
                void* d = impl->dmalloc(elems * 2, err, what);
                if (!d || cudaMemcpy(d, src, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (err.empty()) err = std::string("dmtp_poly: H2D failed on ") + what;
                    return MatSlot{};
                }
                m.q = d;
                return m;
            }
            if (cudaMemcpy(d_stage, src, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("dmtp_poly: H2D staging failed on ") + what;
                return MatSlot{};
            }
            const int64_t n_blocks = int64_t(rows) * int64_t(K / 32);
            int8_t* qs = (int8_t*) impl->dmalloc(elems, err, what);
            uint16_t* dpl = (uint16_t*) impl->dmalloc(size_t(n_blocks) * 2u, err, what);
            if (!qs || !dpl) return MatSlot{};
            DmtpArgs a;
            a.p[0] = d_stage;
            a.p[1] = qs;
            a.p[2] = dpl;
            a.i64[0] = n_blocks;
            const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[3] = {elems * 2u, elems, size_t(n_blocks) * 2u};
            run_dmtp("dmtp_bf16_to_q8_row", a, impl->cs, {grid_div(n_blocks, 256), 1, 1}, 256,
                     {a.p, 3, true, nullptr, acc, sz});
            if (cudaStreamSynchronize(impl->cs) != cudaSuccess) {
                err = std::string("dmtp_poly: Q8 quant failed on ") + what;
                return MatSlot{};
            }
            m.q = qs;
            m.d = dpl;
            return m;
        };

        auto upload_mat = [&](DmtpWeightFormat fmt, const std::string& name, int rows, int K) -> MatSlot {
            if (!read_bf16(name, {rows, K}, host_buf)) return MatSlot{};
            return upload_mat_from_host(fmt, host_buf.data(), rows, K, name.c_str());
        };

        auto upload_mixer = [&](const std::string& p, bool has_inject, MixerWeights& mw) -> bool {
            mw.norm = upload_f32(p + "hc_norm.weight", {wide}, 0.0f);
            mw.down = upload_mat(impl->wf_small, p + "input_mix_weight_down.weight", lr, wide);
            mw.up = upload_mat(impl->wf_small, p + "input_mix_weight_up.weight", wide, lr);
            if (has_inject) mw.inject = upload_raw_bf16(p + "block_inject_weight.weight", {hc, wide});
            return mw.norm && mw.down.q && mw.up.q && (!has_inject || mw.inject);
        };

        impl->fc_w = upload_mat(impl->wf_small, "fc.weight", N, N * NT);
        impl->hidden_norm = upload_f32("hidden_norm.weight", {N}, 1.0f);
        if (!impl->fc_w.q || !impl->hidden_norm) return false;
        if (!upload_mixer("hc_mixer.", false, impl->final_mix)) return false;

        impl->cond_norm = upload_f32("mtp_prefix_conditioner.norm.weight", {N}, 0.0f);
        impl->cond_down = upload_mat(impl->wf_small, "mtp_prefix_conditioner.down_proj.weight", cr, N);
        impl->cond_up = upload_mat(impl->wf_small, "mtp_prefix_conditioner.proj.weight", N, cr);
        if (!impl->cond_norm || !impl->cond_down.q || !impl->cond_up.q) return false;

        impl->sel_h = upload_mat(DmtpWeightFormat::kBF16, "candidate_selector.hidden_projection.weight", R, N);
        if (!impl->sel_h.q) return false;

        auto upload_codebook = [&](const std::string& name) -> const uint16_t* {
            if (!read_bf16(name, {C.vocab_size, R}, host_buf)) return nullptr;
            if (!impl->cb_q4) {
                const size_t bytes = host_buf.size() * 2;
                uint16_t* d = (uint16_t*) impl->dmalloc(bytes, err, name.c_str());
                if (!d || cudaMemcpy(d, host_buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (err.empty()) err = "dmtp_poly: H2D failed on " + name;
                    return nullptr;
                }
                return d;
            }
            const int64_t n_blocks = C.vocab_size * int64_t(R / 32);
            uint8_t* d = (uint8_t*) impl->dmalloc(size_t(n_blocks) * 18u, err, name.c_str());
            if (!d) return nullptr;
            if (cudaMemcpy(d_stage, host_buf.data(), host_buf.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dmtp_poly: H2D staging failed on " + name;
                return nullptr;
            }
            DmtpArgs a;
            a.p[0] = d_stage;
            a.p[1] = d;
            a.i64[0] = n_blocks;
            const gpu::metal::Access acc[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[2] = {host_buf.size() * 2u, size_t(n_blocks) * 18u};
            run_dmtp("dmtp_bf16_to_q4_cb", a, impl->cs, {grid_div(n_blocks, 256), 1, 1}, 256,
                     {a.p, 2, true, nullptr, acc, sz});
            if (cudaStreamSynchronize(impl->cs) != cudaSuccess) {
                err = "dmtp_poly: Q4 codebook quant failed on " + name;
                return nullptr;
            }
            return reinterpret_cast<const uint16_t*>(d);
        };
        impl->pred_cb = upload_codebook("candidate_selector.predecessor_codebook");
        impl->succ_cb = upload_codebook("candidate_selector.successor_codebook");
        if (!impl->pred_cb || !impl->succ_cb) return false;

        impl->layers.resize((size_t) C.num_layers);
        std::vector<uint16_t> q_tmp, g_tmp, qg_tmp;
        for (int l = 0; l < C.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            LayerWeights& L = impl->layers[(size_t) l];
            L.full = std::find(C.full_attention_layers.begin(), C.full_attention_layers.end(), l) !=
                     C.full_attention_layers.end();
            L.kv_q8 = L.full && impl->l4_q8;

            if (!read_bf16(p + "self_attn.q_proj.weight", {AQ, N}, q_tmp)) return false;
            if (!read_bf16(p + "self_attn.output_gate_proj.weight", {AQ, N}, g_tmp)) return false;
            qg_tmp.resize(size_t(2) * size_t(AQ) * size_t(N));
            for (int h = 0; h < C.num_heads; ++h) {
                for (int r = 0; r < C.head_dim; ++r) {
                    std::memcpy(&qg_tmp[(size_t(2 * h) * C.head_dim + r) * N],
                                &q_tmp[(size_t(h) * C.head_dim + r) * N], size_t(N) * 2u);
                    std::memcpy(&qg_tmp[(size_t(2 * h + 1) * C.head_dim + r) * N],
                                &g_tmp[(size_t(h) * C.head_dim + r) * N], size_t(N) * 2u);
                }
            }
            L.q_gate = upload_mat_from_host(impl->wf_big, qg_tmp.data(), 2 * AQ, N, (p + "q_gate").c_str());
            L.k_proj = upload_mat(impl->wf_big, p + "self_attn.k_proj.weight", KV, N);
            L.v_proj = upload_mat(impl->wf_big, p + "self_attn.v_proj.weight", KV, N);
            L.o_proj = upload_mat(impl->wf_big, p + "self_attn.o_proj.weight", N, AQ);
            L.gate_proj = upload_mat(impl->wf_big, p + "mlp.gate_proj.weight", ff, N);
            L.up_proj = upload_mat(impl->wf_big, p + "mlp.up_proj.weight", ff, N);
            L.down_proj = upload_mat(impl->wf_big, p + "mlp.down_proj.weight", N, ff);
            L.conv_a = upload_mat(impl->wf_small, p + "attention_conv.kernel_projection.weight", conv_rows, N);
            L.conv_f = upload_mat(impl->wf_small, p + "mlp_conv.kernel_projection.weight", conv_rows, N);
            if (!upload_mixer(p + "attn_hc.", true, L.mix_a)) return false;
            if (!upload_mixer(p + "mlp_hc.", true, L.mix_m)) return false;
            L.q_norm = upload_f32(p + "self_attn.q_norm.weight", {C.head_dim}, 0.0f);
            L.k_norm = upload_f32(p + "self_attn.k_norm.weight", {C.head_dim}, 0.0f);
            L.base_a = upload_f32(p + "attention_conv.base_kernel", {2, 2, N}, 0.0f);
            L.base_f = upload_f32(p + "mlp_conv.base_kernel", {2, 2, N}, 0.0f);
            if (!L.q_gate.q || !L.k_proj.q || !L.v_proj.q || !L.o_proj.q || !L.gate_proj.q || !L.up_proj.q ||
                !L.down_proj.q || !L.conv_a.q || !L.conv_f.q || !L.q_norm || !L.k_norm || !L.base_a || !L.base_f)
                return false;
        }
    } catch (const std::exception& ex) {
        err = std::string("dmtp_poly: Metal conversion failed: ") + ex.what();
        return false;
    }

    host_buf.clear(); host_buf.shrink_to_fit();
    cudaFree(d_stage);
    d_stage = nullptr;

    // Precompute double-float partial RoPE inv frequencies
    const int half_rot = C.rotary_dim >> 1;
    impl->rope_inv_hi = (float*) impl->dmalloc(size_t(half_rot) * sizeof(float), err, "rope_inv_hi");
    impl->rope_inv_lo = (float*) impl->dmalloc(size_t(half_rot) * sizeof(float), err, "rope_inv_lo");
    if (!impl->rope_inv_hi || !impl->rope_inv_lo) return false;
    {
        std::vector<float> inv_hi((size_t) half_rot), inv_lo((size_t) half_rot);
        for (int i = 0; i < half_rot; ++i) {
            const double inv = std::pow((double) C.rope_theta, -(double) (2 * i) / (double) C.rotary_dim);
            inv_hi[(size_t) i] = (float) inv;
            inv_lo[(size_t) i] = (float) (inv - (double) inv_hi[(size_t) i]);
        }
        cudaMemcpy(impl->rope_inv_hi, inv_hi.data(), inv_hi.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(impl->rope_inv_lo, inv_lo.data(), inv_lo.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    // Allocate per-layer KV rings
    impl->rings.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        RingBuf& rg = impl->rings[(size_t) l];
        const LayerWeights& L = impl->layers[(size_t) l];
        rg.cap = L.full ? (int64_t) impl->full_cap : (int64_t) (C.sliding_window + 64);
        rg.q8 = L.kv_q8;
        if (!rg.q8) {
            const size_t bytes = size_t(rg.cap) * size_t(KV) * sizeof(uint16_t);
            rg.k_f16 = (uint16_t*) impl->dmalloc(bytes, err, "kv ring k");
            rg.v_f16 = (uint16_t*) impl->dmalloc(bytes, err, "kv ring v");
            if (!rg.k_f16 || !rg.v_f16) return false;
            cudaMemset(rg.k_f16, 0, bytes);
            cudaMemset(rg.v_f16, 0, bytes);
        } else {
            const size_t cbytes = size_t(rg.cap) * size_t(KV) * sizeof(int8_t);
            const size_t sbytes = size_t(rg.cap) * size_t(KV / 32) * sizeof(uint16_t);
            rg.k_q8 = (int8_t*) impl->dmalloc(cbytes, err, "kv q8 ring k");
            rg.v_q8 = (int8_t*) impl->dmalloc(cbytes, err, "kv q8 ring v");
            rg.ks_q8 = (uint16_t*) impl->dmalloc(sbytes, err, "kv q8 ring ks");
            rg.vs_q8 = (uint16_t*) impl->dmalloc(sbytes, err, "kv q8 ring vs");
            if (!rg.k_q8 || !rg.v_q8 || !rg.ks_q8 || !rg.vs_q8) return false;
            cudaMemset(rg.k_q8, 0, cbytes);
            cudaMemset(rg.v_q8, 0, cbytes);
            cudaMemset(rg.ks_q8, 0, sbytes);
            cudaMemset(rg.vs_q8, 0, sbytes);
        }
    }

    // Allocate scratch buffers
    const int B = C.block_size;
    const int Dn = C.scored_last - C.scored_first + 1;
    const int K_tap = NT * N;
    const int blk_q_max = std::max({wide, AQ, ff, N});

    auto alloc_f = [&](size_t count, const char* what) -> float* {
        return (float*) impl->dmalloc(count * sizeof(float), err, what);
    };
    impl->tap_landing = alloc_f(size_t(kMaxWindowRows) * K_tap, "tap_landing");
    impl->ctx_f32_stage = alloc_f(size_t(kContextChunk) * K_tap, "ctx_f32_stage");
    impl->ctx_out = alloc_f(size_t(kContextChunk) * N, "ctx_out");
    impl->ctx_norm = alloc_f(size_t(kContextChunk) * N, "ctx_norm");
    impl->ctx_kb = alloc_f(size_t(kContextChunk) * KV, "ctx_kb");
    impl->ctx_vb = alloc_f(size_t(kContextChunk) * KV, "ctx_vb");
    impl->ctx_xq = (int8_t*) impl->dmalloc(size_t(kContextChunk) * K_tap, err, "ctx_xq");
    impl->ctx_xd = alloc_f(size_t(kContextChunk) * (K_tap / 32), "ctx_xd");

    impl->emb = alloc_f(size_t(B) * N, "emb");
    impl->mask_rows_dev = alloc_f(size_t(B - 2) * N, "mask_rows");
    impl->hn = alloc_f(size_t(N), "hn");
    impl->cd = alloc_f(size_t(cr), "cd");
    impl->delta = alloc_f(size_t(N), "delta");
    impl->x = alloc_f(size_t(B) * wide, "x");
    impl->xhat = alloc_f(size_t(B) * wide, "xhat");
    impl->z = alloc_f(size_t(B) * lr, "z");
    impl->gate = alloc_f(size_t(B) * lr, "gate");
    impl->mixw = alloc_f(size_t(B) * wide, "mixw");
    impl->mixed = alloc_f(size_t(B) * N, "mixed");
    impl->inj = alloc_f(size_t(B) * hc, "inj");
    impl->dyn = alloc_f(size_t(B) * conv_rows, "dyn");
    impl->xc = alloc_f(size_t(B) * N, "xc");
    impl->qfull = alloc_f(size_t(B) * 2 * AQ, "qfull");
    impl->kb = alloc_f(size_t(B) * KV, "kb");
    impl->vb = alloc_f(size_t(B) * KV, "vb");
    impl->qo = alloc_f(size_t(B) * AQ, "qo");
    impl->ga = alloc_f(size_t(B) * AQ, "ga");
    impl->out = alloc_f(size_t(B) * N, "out");
    impl->g_mlp = alloc_f(size_t(B) * ff, "g_mlp");
    impl->u_mlp = alloc_f(size_t(B) * ff, "u_mlp");
    impl->swi = alloc_f(size_t(B) * ff, "swi");
    impl->hidden = alloc_f(size_t(Dn) * N, "hidden");
    const size_t part_floats = size_t(kMaxAttnChunks) * size_t(B) * size_t(C.num_heads) * 258u;
    impl->att_part_bytes = part_floats * sizeof(float);
    impl->att_part = alloc_f(part_floats, "att_part");
    impl->blk_xq = (int8_t*) impl->dmalloc(size_t(B) * blk_q_max, err, "blk_xq");
    impl->blk_xd = alloc_f(size_t(B) * (blk_q_max / 32), "blk_xd");

    impl->hsel = alloc_f(size_t(Dn) * R, "hsel");
    impl->topval = alloc_f(size_t(Dn) * kTopK, "topval");
    impl->toptok = (int32_t*) impl->dmalloc(size_t(Dn) * kTopK * sizeof(int32_t), err, "toptok");
    impl->out_tok = (int32_t*) impl->dmalloc(size_t(Dn) * sizeof(int32_t), err, "out_tok");
    impl->out_prob = alloc_f(size_t(Dn), "out_prob");
    impl->topscratch = alloc_f(size_t(Dn) * kTopBlocks * kTopK * 2, "topscratch");
    impl->d_meta = (int32_t*) impl->dmalloc(32 * sizeof(int32_t), err, "d_meta");
    impl->d_tok = (int32_t*) impl->dmalloc(size_t(B) * sizeof(int32_t), err, "d_tok");

    if (!impl->tap_landing || !impl->ctx_f32_stage || !impl->ctx_out || !impl->ctx_norm || !impl->ctx_kb ||
        !impl->ctx_vb || !impl->ctx_xq || !impl->ctx_xd || !impl->emb || !impl->mask_rows_dev || !impl->hn ||
        !impl->cd || !impl->delta || !impl->x || !impl->xhat || !impl->z || !impl->gate || !impl->mixw ||
        !impl->mixed || !impl->inj || !impl->dyn || !impl->xc || !impl->qfull || !impl->kb || !impl->vb ||
        !impl->qo || !impl->ga || !impl->out || !impl->g_mlp || !impl->u_mlp || !impl->swi || !impl->hidden ||
        !impl->att_part || !impl->blk_xq || !impl->blk_xd || !impl->hsel || !impl->topval || !impl->toptok ||
        !impl->out_tok || !impl->out_prob || !impl->topscratch || !impl->d_meta || !impl->d_tok) {
        return false;
    }
    cudaMemset(impl->tap_landing, 0, size_t(kMaxWindowRows) * K_tap * sizeof(float));

    auto map_buf = [&](size_t bytes, void** h, void** d) -> bool {
        if (!alloc_mapped(bytes, h, d)) {
            err = "dmtp_poly: cudaHostAllocMapped failed";
            return false;
        }
        impl->host_allocs.push_back(*h);
        return true;
    };
    if (!map_buf(32 * sizeof(int32_t), (void**) &impl->h_meta, (void**) &impl->m_meta) ||
        !map_buf(16 * sizeof(int32_t), (void**) &impl->h_out_ids, (void**) &impl->m_out_ids) ||
        !map_buf(16 * sizeof(float), (void**) &impl->h_out_conf, (void**) &impl->m_out_conf) ||
        !map_buf(size_t(kMaxDrafts) * kTopK * sizeof(int32_t), (void**) &impl->h_out_q_ids, (void**) &impl->m_out_q_ids) ||
        !map_buf(size_t(kMaxDrafts) * kTopK * sizeof(float), (void**) &impl->h_out_q_p, (void**) &impl->m_out_q_p) ||
        !map_buf(size_t(2) * size_t(N) * sizeof(float), (void**) &impl->h_emb_pair, (void**) &impl->m_emb_pair) ||
        !map_buf(sizeof(PolyTreeSpec), (void**) &impl->h_tree, (void**) &impl->d_tree)) {
        return false;
    }
    fill_linear_poly_tree(*impl->h_tree, C.block_size);

    impl->loaded = true;
    impl_ = impl.release();
    return true;
}

bool DmtpDrafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dmtp_poly: invalid device embedding table";
        return false;
    }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    return true;
}

bool DmtpDrafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!fn) { err = "dmtp_poly: empty host embed callback"; return false; }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    const int B = impl_->cfg.block_size, N = impl_->cfg.hidden_size;
    std::vector<float> host_masks(size_t(B - 2) * size_t(N));
    for (int j = 2; j < B; ++j) {
        impl_->host_embed_fn(impl_->cfg.mask_token_id + j - 1, host_masks.data() + size_t(j - 2) * N);
    }
    if (cudaMemcpy(impl_->mask_rows_dev, host_masks.data(), host_masks.size() * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dmtp_poly: failed to upload mask embeddings";
        return false;
    }
    return true;
}

bool DmtpDrafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                            const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale,
                            const void* shared_screen_table) {
    (void) shared_screen_table;
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!head_w_dev || head_rows <= 0) { err = "dmtp_poly: invalid head pointer"; return false; }
    if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type)) {
        err = "dmtp_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }
    if (poly::metal_planar_pack_query(head_w_dev) != poly::PlanarPackFormat::None) {
        err = "dmtp_poly: bind_head requires raw (non-planar) head_w_dev before STRATA_METAL_PLANAR_Q6K repack";
        return false;
    }
    impl_->drop_graphs();
    impl_->head_bound = false;
    impl_->head_w = nullptr;

    const int N = impl_->cfg.hidden_size;
    const int Dn = impl_->cfg.scored_last - impl_->cfg.scored_first + 1;
    impl_->head_type = head_type;
    impl_->head_vocab = head_rows;
    impl_->head_scale = head_scale;
    impl_->head_sub = nullptr;
    impl_->dvocab = nullptr;
    impl_->head_indexed = false;

    const int64_t active_rows = !draft_vocab.empty() ? (int64_t) draft_vocab.size() : head_rows;
    impl_->n_dvocab = active_rows;
    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dmtp_poly: draft_vocab id out of range";
                return false;
            }
        }
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        impl_->dvocab = (int32_t*) impl_->dmalloc(dv_bytes, err, "dmtp dvocab");
        if (!impl_->dvocab ||
            cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (err.empty()) err = "dmtp_poly: failed to upload draft_vocab";
            return false;
        }
        if (head_type != 0u && head_type != 30u) {
            // In-place zero-copy indexed head via mmvq_rows_indexed() (saves 170-415 MiB vs gathering head_sub).
            impl_->head_w = head_w_dev;
            impl_->head_indexed = true;
        } else {
            const size_t row_bytes = (head_type == 0u) ? (size_t(N) * 4u) : (size_t(N) * 2u);
            impl_->head_sub = impl_->dmalloc(size_t(active_rows) * row_bytes, err, "dmtp head sub");
            if (!impl_->head_sub) return false;
            try {
                DmtpArgs a;
                a.p[0] = head_w_dev;
                a.p[1] = impl_->dvocab;
                a.p[2] = impl_->head_sub;
                a.i64[0] = (int64_t) row_bytes;
                a.i64[1] = active_rows;
                const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sz[3] = {0u, dv_bytes, size_t(active_rows) * row_bytes};
                run_dmtp("dmtp_gather_rows", a, impl_->cs, {uint32_t(active_rows), 1, 1}, 256,
                         {a.p, 3, true, nullptr, acc, sz});
                cudaStreamSynchronize(impl_->cs);
            } catch (const std::exception& ex) {
                err = std::string("dmtp_poly: head row gather failed: ") + ex.what();
                return false;
            }
            impl_->head_w = impl_->head_sub;
        }
    } else {
        impl_->head_w = head_w_dev;
    }

    impl_->logits = (float*) impl_->dmalloc(size_t(Dn) * size_t(active_rows) * sizeof(float), err, "dmtp logits");
    if (!impl_->logits) return false;
    if (head_type != 0u && head_type != 30u) {
        const size_t q8_1_bytes = kernels::native_q8_1_bytes(N, Dn);
        impl_->xq_head = impl_->dmalloc(align256(q8_1_bytes + 4096), err, "dmtp xq_head");
        if (!impl_->xq_head) return false;
    }
    impl_->head_bound = true;
    return true;
}

void DmtpDrafter::set_draft_sources(const int32_t* t1_tok_dev, const float* t1_prob_dev, const float* h_mtp_dev) {
    if (!impl_) return;
    if (impl_->t1_tok_src != t1_tok_dev || impl_->t1_prob_src != t1_prob_dev || impl_->h_mtp_src != h_mtp_dev) {
        impl_->drop_graphs();
    }
    impl_->t1_tok_src = t1_tok_dev;
    impl_->t1_prob_src = t1_prob_dev;
    impl_->h_mtp_src = h_mtp_dev;
}

bool DmtpDrafter::prepare(std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    const auto t0 = Clock::now();
    if (impl_->graphs_on && impl_->head_bound && impl_->t1_tok_src && impl_->t1_prob_src && impl_->h_mtp_src) {
        const bool live_head_planar = impl_->head_planar_live();
        if (impl_->draft_graph && impl_->draft_graph_head_planar_q6k != live_head_planar) {
            impl_->drop_graphs();
        }
        if (!impl_->capture_draft_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DmtpDrafter::warm_commit(std::string& err) {
    err = "dmtp_poly: early commit is CUDA/HIP-only";
    return false;
}

void DmtpDrafter::reset() {
    if (!impl_ || !impl_->loaded) return;
    cudaStreamSynchronize(impl_->cs);
}

bool DmtpDrafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (n <= 0) return true;
    const auto t0 = Clock::now();
    const int K_tap = (int) impl_->cfg.tap_layers.size() * impl_->cfg.hidden_size;
    try {
        for (int64_t off = 0; off < n; off += kContextChunk) {
            const int m = (int) std::min<int64_t>(kContextChunk, n - off);
            impl_->record_context_f32(taps_dev + size_t(off) * size_t(K_tap), m, nullptr, pos0 + off, l4_only,
                                      impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: context sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DmtpDrafter::context_bf16(const uint16_t* taps_bf16_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (n <= 0) return true;
    const auto t0 = Clock::now();
    const int K_tap = (int) impl_->cfg.tap_layers.size() * impl_->cfg.hidden_size;
    try {
        for (int64_t off = 0; off < n; off += kContextChunk) {
            const int m = (int) std::min<int64_t>(kContextChunk, n - off);
            const size_t elems = size_t(m) * size_t(K_tap);
            DmtpArgs a;
            a.p[0] = taps_bf16_dev + size_t(off) * size_t(K_tap);
            a.p[1] = impl_->ctx_f32_stage;
            a.i64[0] = (int64_t) elems;
            a.f[0] = 0.0f;
            const gpu::metal::Access acc[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[2] = {elems * 2u, elems * 4u};
            run_dmtp("dmtp_bf16_to_f32", a, impl_->cs, {grid_div((int64_t) elems, 256), 1, 1}, 256,
                     {a.p, 2, true, nullptr, acc, sz});
            impl_->record_context_f32(impl_->ctx_f32_stage, m, nullptr, pos0 + off, l4_only, impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: context_bf16 sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DmtpDrafter::commit_after(void*, const float*, int, int64_t, std::string& err) {
    err = "dmtp_poly: early commit is CUDA/HIP-only";
    return false;
}

void DmtpDrafter::wait_early_commit(void*) {}

bool DmtpDrafter::early_commit_sync(std::string&) { return true; }

bool DmtpDrafter::draft_launch(int64_t pos, int32_t anchor, int32_t t1_host_tok, std::string& err, void* wait_ev) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!impl_->head_bound || !impl_->t1_tok_src || !impl_->t1_prob_src || !impl_->h_mtp_src) {
        err = "dmtp_poly: head or MTP sources not bound";
        return false;
    }
    impl_->launch_t0 = Clock::now();
    const int B = impl_->cfg.block_size, N = impl_->cfg.hidden_size;

    if (wait_ev) cudaStreamWaitEvent(impl_->cs, (cudaEvent_t) wait_ev, 0);

    impl_->h_meta[0] = (int32_t) pos;
    impl_->h_meta[1] = anchor;
    for (int j = 2; j < B; ++j) impl_->h_meta[j] = impl_->cfg.mask_token_id + j - 1;
    {
        auto& dctx = dflash2_draw_context();
        const float dt = dctx.temperature;
        int32_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
        impl_->h_meta[8] = dt_bits;
        impl_->h_meta[9] = (int32_t) (uint32_t) (dctx.seed & 0xffffffffull);
        impl_->h_meta[10] = (int32_t) (uint32_t) (dctx.seed >> 32);
        impl_->h_meta[11] = (int32_t) (uint32_t) (dctx.counter & 0xffffffffull);
        impl_->h_meta[12] = (int32_t) (uint32_t) (dctx.counter >> 32);
        impl_->last_draw_active = (dt > 0.0f);
        impl_->last_draw_pos = pos;
        impl_->last_draw_anchor = anchor;
        if (impl_->last_draw_active) dctx.valid = false;
    }

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_emb_pair);
        impl_->host_embed_fn(t1_host_tok, impl_->h_emb_pair + N);
    }

    if (impl_->graphs_on) {
        const bool live_head_planar = impl_->head_planar_live();
        if (impl_->draft_graph && impl_->draft_graph_head_planar_q6k != live_head_planar) {
            impl_->drop_graphs();
        }
        if (!impl_->draft_graph && !impl_->capture_draft_graph(err)) return false;
        cudaEventRecord(impl_->ev_t0, impl_->cs);
        if (cudaGraphLaunch(impl_->draft_graph, impl_->cs) != cudaSuccess) {
            err = std::string("dmtp_poly: draft graph launch failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cudaEventRecord(impl_->ev_t1, impl_->cs);
    } else {
        try {
            cudaEventRecord(impl_->ev_t0, impl_->cs);
            impl_->record_draft_round(impl_->cs);
            cudaEventRecord(impl_->ev_t1, impl_->cs);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    impl_->launched = true;
    return true;
}

bool DmtpDrafter::draft_finish(int32_t* ids_out, float* probs_out, int& n_out, std::string& err) {
    n_out = 0;
    if (!impl_ || !impl_->launched) {
        err = "dmtp_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: draft sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    float gpu_ms = 0.0f;
    if (cudaEventElapsedTime(&gpu_ms, impl_->ev_t0, impl_->ev_t1) == cudaSuccess) ms_gpu += (double) gpu_ms;
    if (impl_->head_timing && impl_->ev_head_a && impl_->ev_head_b) {
        float hg = 0.0f;
        if (cudaEventElapsedTime(&hg, impl_->ev_head_a, impl_->ev_head_b) == cudaSuccess) ms_head += (double) hg;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;

    const int Dn = dflash_drafts();
    const int total = 1 + Dn;
    if (ids_out) std::memcpy(ids_out, impl_->h_out_ids, size_t(total) * sizeof(int32_t));
    if (probs_out) std::memcpy(probs_out, impl_->h_out_conf, size_t(total) * sizeof(float));
    if (impl_->last_draw_active) {
        auto& dctx = dflash2_draw_context();
        const int copy_d = std::min(Dn, kMaxDrafts - 1);
        const bool mtp_populated_slot0 =
            (dctx.n_drafts == 1 && dctx.pos == impl_->last_draw_pos && dctx.anchor == impl_->last_draw_anchor);
        if (!mtp_populated_slot0) {
            std::memset(dctx.q_ids, 0, size_t(kTopK) * sizeof(int32_t));
            std::memset(dctx.q_p, 0, size_t(kTopK) * sizeof(float));
            dctx.q_ids[0] = impl_->h_out_ids[0];
            dctx.q_p[0] = 1.0f;
        }
        std::memcpy(dctx.q_ids + kTopK, impl_->h_out_q_ids, size_t(copy_d) * kTopK * sizeof(int32_t));
        std::memcpy(dctx.q_p + kTopK, impl_->h_out_q_p, size_t(copy_d) * kTopK * sizeof(float));
        dctx.pos = impl_->last_draw_pos;
        dctx.anchor = impl_->last_draw_anchor;
        dctx.n_drafts = 1 + copy_d;
        dctx.top_k = kTopK;
        dctx.valid = true;
        impl_->last_draw_active = false;
    }
    n_out = total;
    return true;
}

bool DmtpDrafter::draft(int64_t pos, int32_t anchor, int32_t t1_host_tok, int32_t* ids_out, float* probs_out,
                        int& n_out, std::string& err, void* wait_ev) {
    return draft_launch(pos, anchor, t1_host_tok, err, wait_ev) && draft_finish(ids_out, probs_out, n_out, err);
}

bool DmtpDrafter::draft_core(const float* emb_dev, const float* h_mtp_dev, int64_t pos,
                             float* hidden_out_dev, float* delta_out_dev, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    const auto t0 = Clock::now();
    impl_->h_meta[0] = (int32_t) pos;
    try {
        impl_->launch_copy_i32(impl_->d_meta, impl_->m_meta, 4, impl_->cs);
        impl_->record_block_core(emb_dev, h_mtp_dev, impl_->d_meta, pos, /*run_head=*/false, impl_->cs);
        const int Dn = dflash_drafts(), N = impl_->cfg.hidden_size;
        if (hidden_out_dev) {
            cudaMemcpyAsync(hidden_out_dev, impl_->hidden, size_t(Dn) * size_t(N) * sizeof(float),
                            cudaMemcpyDeviceToDevice, impl_->cs);
        }
        if (delta_out_dev) {
            cudaMemcpyAsync(delta_out_dev, impl_->delta, size_t(N) * sizeof(float),
                            cudaMemcpyDeviceToDevice, impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: draft_core sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void DmtpDrafter::set_graphs_enabled(bool on) {
    if (!impl_) return;
    if (impl_->graphs_on != on) {
        impl_->drop_graphs();
        impl_->graphs_on = on;
    }
}

void DmtpDrafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    if (!impl_) return;
    temp = std::clamp(temp, 0.05f, 4.0f);
    depth_decay = std::clamp(depth_decay, 0.50f, 1.0f);
    max_width = std::clamp(max_width, 1, 6);
    if (impl_->tree_on == on && impl_->tree_temp == temp && impl_->tree_decay == depth_decay &&
        impl_->tree_max_width == max_width)
        return;
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    impl_->drop_graphs();
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_max_width = max_width;
}

bool DmtpDrafter::tree_mode() const { return impl_ && impl_->tree_on; }

const PolyTreeSpec* DmtpDrafter::last_tree() const {
    return (impl_ && impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

bool DmtpDrafter::loaded() const { return impl_ && impl_->loaded; }
bool DmtpDrafter::bound() const { return impl_ && impl_->loaded && impl_->head_bound; }
bool DmtpDrafter::uses_host_embed() const { return impl_ && impl_->embed_kind == Impl::EmbedKind::kHostFn; }
const DmtpDrafter::Config& DmtpDrafter::config() const {
    static const Config empty{};
    return impl_ ? impl_->cfg : empty;
}
DmtpWeightFormat DmtpDrafter::weight_format() const {
    return impl_ ? impl_->wf_big : DmtpWeightFormat::kBF16;
}
const char* DmtpDrafter::weight_format_name() const {
    if (!impl_) return "none";
    if (impl_->wf_big == DmtpWeightFormat::kBF16) return "BF16";
    return "Q8_0";
}
int DmtpDrafter::full_ring_window() const { return impl_ ? impl_->full_window : 0; }
int DmtpDrafter::full_ring_cap() const { return impl_ ? impl_->full_cap : 0; }
bool DmtpDrafter::l4_is_q8() const { return impl_ && impl_->l4_q8; }
bool DmtpDrafter::head_screen() const { return false; }
int DmtpDrafter::device() const { return impl_ ? impl_->device : -1; }
uint64_t DmtpDrafter::vram_bytes() const { return impl_ ? impl_->vram_bytes : 0; }
float* DmtpDrafter::landing() const { return impl_ ? impl_->tap_landing : nullptr; }
void* DmtpDrafter::stream() const { return impl_ ? (void*) impl_->cs : nullptr; }

void DmtpDrafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride,
                                int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    DmtpArgs a;
    a.p[0] = src;
    a.p[1] = out;
    a.i64[0] = src_stride;
    a.i64[1] = out_stride;
    a.n[0] = n_embd;
    const gpu::metal::Access acc[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {(size_t(rows - 1) * size_t(src_stride) + size_t(n_embd)) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    run_dmtp("dmtp_tap_copy_rows", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
             {a.p, 2, true, nullptr, acc, sz});
}

void DmtpDrafter::f32_to_bf16(const float* src, uint16_t* dst, size_t n, void* stream) {
    if (n == 0) return;
    DmtpArgs a;
    a.p[0] = src;
    a.p[1] = dst;
    a.i64[0] = (int64_t) n;
    const gpu::metal::Access acc[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {n * 4u, n * 2u};
    run_dmtp("dmtp_f32_to_bf16", a, stream, {grid_div((int64_t) n, 256), 1, 1}, 256, {a.p, 2, true, nullptr, acc, sz});
}

void DmtpDrafter::gather_embed_rows(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab,
                                    const int32_t* tokens_dev, int rows, int n_embd, float* out, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    DmtpArgs a;
    a.p[0] = tok_embd_dev;
    a.p[1] = tokens_dev;
    a.p[2] = out;
    a.i64[0] = n_vocab;
    a.n[0] = (int) tok_type;
    a.n[1] = n_embd;
    const gpu::metal::Access acc[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[3] = {0u, size_t(rows) * 4u, size_t(rows) * size_t(n_embd) * 4u};
    run_dmtp("dmtp_embed_gather", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
             {a.p, 3, true, nullptr, acc, sz});
}

}  // namespace strata::poly
