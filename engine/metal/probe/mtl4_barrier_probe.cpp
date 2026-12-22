// engine/metal/probe/mtl4_barrier_probe.cpp
// Standalone Metal 3 Direct vs Metal 3 ICB vs Metal 4 Command Model barrier-bubble microbenchmark.
// Measures 836 compute dispatches with configurable barrier counts (680, 400, 200, 0) on identical
// ping-pong + concurrent-wave buffers so dual-die Apple10 (M5 Ultra) barrier bubble can be quantified
// before deciding whether a full runtime.cpp Metal 4 rewrite is justified.

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

static constexpr const char* kProbeMsl = R"(
#include <metal_stdlib>
using namespace metal;

struct ProbeArgs {
    device float4* src;
    device float4* dst;
    device float*  side_out;
    uint n_vec4;
    uint step;
    uint is_wave_head;
};

kernel void probe_rmw(constant ProbeArgs& a [[buffer(0)]],
                      uint tid [[thread_position_in_grid]],
                      uint lid [[thread_position_in_threadgroup]],
                      uint tgid [[threadgroup_position_in_grid]]) {
    if (tid >= a.n_vec4) return;
    float4 v = a.src[tid];
    float k = 0.000125f * float((a.step & 7u) + 1u);
    float4 out = fma(v, float4(0.9999f), float4(k));
    if (a.is_wave_head != 0u) {
        a.dst[tid] = out;
    } else if (lid == 0u) {
        a.side_out[tgid] = out.x + out.y + out.z + out.w;
    }
}
)";

struct ProbeArgs {
    uint64_t src;
    uint64_t dst;
    uint64_t side_out;
    uint32_t n_vec4;
    uint32_t step;
    uint32_t is_wave_head;
    uint32_t pad;
};

struct Schedule {
    uint32_t n_dispatches = 836;
    uint32_t n_barriers = 680;
    uint32_t n_vec4 = 4096;
    uint32_t n_tgs = 16;
    std::vector<uint8_t> barrier_before;
    std::vector<ProbeArgs> args;
    int final_parity = 0;
};

Schedule build_schedule(uint32_t n_dispatches, uint32_t n_barriers, uint32_t n_vec4,
                        uint64_t gpu_a, uint64_t gpu_b, uint64_t gpu_side) {
    Schedule sch;
    sch.n_dispatches = n_dispatches;
    sch.n_barriers = std::min(n_barriers, n_dispatches > 0 ? n_dispatches - 1u : 0u);
    sch.n_vec4 = n_vec4;
    sch.n_tgs = (n_vec4 + 255u) / 256u;
    sch.barrier_before.assign(n_dispatches, 0);
    sch.args.resize(n_dispatches);

    // Distribute n_barriers evenly across slots [1, n_dispatches - 1] using Bresenham stepping.
    if (sch.n_barriers > 0 && n_dispatches > 1) {
        const uint32_t slots = n_dispatches - 1u;
        uint32_t placed = 0;
        for (uint32_t i = 0; i < slots; ++i) {
            const uint32_t want = static_cast<uint32_t>((uint64_t(i + 1u) * sch.n_barriers) / slots);
            if (want > placed) {
                sch.barrier_before[i + 1u] = 1;
                ++placed;
            }
        }
    }

    int parity = 0;
    for (uint32_t i = 0; i < n_dispatches; ++i) {
        const bool wave_head = (i == 0u) || (sch.barrier_before[i] != 0u);
        if (i > 0u && sch.barrier_before[i] != 0u) {
            parity ^= 1;
        }
        const uint64_t src = (parity == 0) ? gpu_a : gpu_b;
        const uint64_t dst = (parity == 0) ? gpu_b : gpu_a;
        const uint64_t side_ptr = gpu_side + uint64_t(i) * uint64_t(sch.n_tgs) * sizeof(float);
        sch.args[i] = ProbeArgs{src, dst, side_ptr, n_vec4, i, wave_head ? 1u : 0u, 0u};
    }
    sch.final_parity = parity ^ 1;  // last wave-head wrote into dst of current parity
    return sch;
}

void init_buffers(MTL::Buffer* buf_a, MTL::Buffer* buf_b, MTL::Buffer* buf_side,
                  uint32_t n_vec4, uint32_t n_dispatches, uint32_t n_tgs) {
    float* a = static_cast<float*>(buf_a->contents());
    float* b = static_cast<float*>(buf_b->contents());
    for (uint32_t i = 0; i < n_vec4 * 4u; ++i) {
        a[i] = 0.25f + 0.001f * float(i & 255u);
        b[i] = 0.0f;
    }
    std::memset(buf_side->contents(), 0, size_t(n_dispatches) * size_t(n_tgs) * sizeof(float));
}

double compute_checksum(MTL::Buffer* buf_a, MTL::Buffer* buf_b, MTL::Buffer* buf_side,
                        const Schedule& sch) {
    const float* final_buf = static_cast<const float*>(sch.final_parity == 0 ? buf_a->contents() : buf_b->contents());
    double sum = 0.0;
    for (uint32_t i = 0; i < sch.n_vec4 * 4u; ++i) sum += double(final_buf[i]);
    const float* side = static_cast<const float*>(buf_side->contents());
    const size_t n_side = size_t(sch.n_dispatches) * size_t(sch.n_tgs);
    for (size_t i = 0; i < n_side; ++i) sum += double(side[i]);
    return sum;
}

struct BenchResult {
    bool supported = false;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    double checksum = 0.0;
    std::string note;
};

BenchResult run_m3_direct(MTL::Device* dev, MTL::CommandQueue* q, MTL::ComputePipelineState* pso,
                          MTL::Buffer* buf_a, MTL::Buffer* buf_b, MTL::Buffer* buf_side,
                          MTL::Buffer* args_buf, const Schedule& sch, int warmup, int iters) {
    BenchResult res;
    res.supported = true;
    const MTL::Size grid(sch.n_tgs, 1, 1);
    const MTL::Size threads(256, 1, 1);
    const uint32_t D = sch.n_dispatches;

    auto exec_once = [&](double& gpu_ms_out) {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        MTL::CommandBuffer* cb = q->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        enc->useResource(buf_a, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(buf_b, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(buf_side, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(args_buf, MTL::ResourceUsageRead);
        enc->setComputePipelineState(pso);
        for (uint32_t i = 0; i < D; ++i) {
            if (sch.barrier_before[i]) enc->memoryBarrier(MTL::BarrierScopeBuffers);
            enc->setBuffer(args_buf, size_t(i) * 256u, 0);
            enc->dispatchThreadgroups(grid, threads);
        }
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const double s = cb->GPUStartTime();
        const double e = cb->GPUEndTime();
        gpu_ms_out = (e > s) ? (e - s) * 1e3 : 0.0;
        pool->release();
    };

    init_buffers(buf_a, buf_b, buf_side, sch.n_vec4, D, sch.n_tgs);
    double dummy = 0.0;
    exec_once(dummy);
    res.checksum = compute_checksum(buf_a, buf_b, buf_side, sch);

    for (int i = 0; i < warmup; ++i) exec_once(dummy);

    std::vector<double> wall_v, gpu_v;
    wall_v.reserve(static_cast<size_t>(iters));
    gpu_v.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double gms = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        exec_once(gms);
        const auto t1 = std::chrono::steady_clock::now();
        wall_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        gpu_v.push_back(gms);
    }
    std::sort(wall_v.begin(), wall_v.end());
    std::sort(gpu_v.begin(), gpu_v.end());
    res.wall_ms = wall_v[wall_v.size() / 2];
    res.gpu_ms = gpu_v[gpu_v.size() / 2];
    (void)dev;
    return res;
}

BenchResult run_m3_icb(MTL::Device* dev, MTL::CommandQueue* q, MTL::ComputePipelineState* pso,
                       MTL::Buffer* buf_a, MTL::Buffer* buf_b, MTL::Buffer* buf_side,
                       MTL::Buffer* args_buf, const Schedule& sch, int warmup, int iters) {
    BenchResult res;
    if (!pso->supportIndirectCommandBuffers()) {
        res.note = "pipeline does not support ICB";
        return res;
    }
    const uint32_t D = sch.n_dispatches;
    MTL::IndirectCommandBufferDescriptor* idesc = MTL::IndirectCommandBufferDescriptor::alloc()->init();
    idesc->setCommandTypes(MTL::IndirectCommandTypeConcurrentDispatch);
    idesc->setInheritBuffers(false);
    idesc->setInheritPipelineState(false);
    idesc->setMaxKernelBufferBindCount(1);
    MTL::IndirectCommandBuffer* icb = dev->newIndirectCommandBuffer(idesc, D, MTL::ResourceOptions(0));
    idesc->release();
    if (!icb) {
        res.note = "newIndirectCommandBuffer failed";
        return res;
    }
    const MTL::Size grid(sch.n_tgs, 1, 1);
    const MTL::Size threads(256, 1, 1);
    for (uint32_t i = 0; i < D; ++i) {
        MTL::IndirectComputeCommand* cmd = icb->indirectComputeCommand(i);
        if (sch.barrier_before[i]) cmd->setBarrier();
        cmd->setComputePipelineState(pso);
        cmd->setKernelBuffer(args_buf, size_t(i) * 256u, 0);
        cmd->concurrentDispatchThreadgroups(grid, threads);
    }

    res.supported = true;
    auto exec_once = [&](double& gpu_ms_out) {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        MTL::CommandBuffer* cb = q->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        enc->useResource(buf_a, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(buf_b, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(buf_side, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->useResource(args_buf, MTL::ResourceUsageRead);
        enc->executeCommandsInBuffer(icb, NS::Range::Make(0, D));
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const double s = cb->GPUStartTime();
        const double e = cb->GPUEndTime();
        gpu_ms_out = (e > s) ? (e - s) * 1e3 : 0.0;
        pool->release();
    };

    init_buffers(buf_a, buf_b, buf_side, sch.n_vec4, D, sch.n_tgs);
    double dummy = 0.0;
    exec_once(dummy);
    res.checksum = compute_checksum(buf_a, buf_b, buf_side, sch);

    for (int i = 0; i < warmup; ++i) exec_once(dummy);

    std::vector<double> wall_v, gpu_v;
    wall_v.reserve(static_cast<size_t>(iters));
    gpu_v.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double gms = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        exec_once(gms);
        const auto t1 = std::chrono::steady_clock::now();
        wall_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        gpu_v.push_back(gms);
    }
    std::sort(wall_v.begin(), wall_v.end());
    std::sort(gpu_v.begin(), gpu_v.end());
    res.wall_ms = wall_v[wall_v.size() / 2];
    res.gpu_ms = gpu_v[gpu_v.size() / 2];
    icb->release();
    return res;
}

#if __has_include(<Metal/MTL4CommandBuffer.hpp>)
BenchResult run_m4_direct(MTL::Device* dev, MTL::ComputePipelineState* pso,
                          MTL::Buffer* buf_a, MTL::Buffer* buf_b, MTL::Buffer* buf_side,
                          MTL::Buffer* args_buf, const Schedule& sch,
                          MTL4::VisibilityOptions vis_opt, int warmup, int iters) {
    BenchResult res;
    if (!dev->supportsFamily(MTL::GPUFamilyMetal4)) {
        res.note = "device does not support GPUFamilyMetal4";
        return res;
    }

    NS::Error* err = nullptr;
    MTL4::CommandQueue* q4 = dev->newMTL4CommandQueue();
    if (!q4) {
        res.note = "newMTL4CommandQueue returned nullptr";
        return res;
    }

    MTL::ResidencySetDescriptor* rsd = MTL::ResidencySetDescriptor::alloc()->init();
    rsd->setInitialCapacity(8);
    MTL::ResidencySet* rs = dev->newResidencySet(rsd, &err);
    rsd->release();
    if (!rs) {
        q4->release();
        res.note = err ? err->localizedDescription()->utf8String() : "newResidencySet failed";
        return res;
    }
    rs->addAllocation(buf_a);
    rs->addAllocation(buf_b);
    rs->addAllocation(buf_side);
    rs->addAllocation(args_buf);
    rs->commit();
    q4->addResidencySet(rs);

    MTL4::ArgumentTableDescriptor* atd = MTL4::ArgumentTableDescriptor::alloc()->init();
    atd->setMaxBufferBindCount(4);
    MTL4::ArgumentTable* at = dev->newArgumentTable(atd, &err);
    atd->release();
    if (!at) {
        rs->release();
        q4->release();
        res.note = err ? err->localizedDescription()->utf8String() : "newArgumentTable failed";
        return res;
    }

    MTL4::CommandAllocator* alloc = dev->newCommandAllocator();
    MTL4::CommandBuffer* cb = dev->newCommandBuffer();
    if (!alloc || !cb) {
        if (cb) cb->release();
        if (alloc) alloc->release();
        at->release();
        rs->release();
        q4->release();
        res.note = "failed to create MTL4CommandAllocator / MTL4CommandBuffer";
        return res;
    }

    const MTL::Size grid(sch.n_tgs, 1, 1);
    const MTL::Size threads(256, 1, 1);
    const uint32_t D = sch.n_dispatches;
    const uint64_t args_gpu = args_buf->gpuAddress();

    struct FeedbackState {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        double gpu_ms = 0.0;
        std::string err_str;
    };

    auto exec_once = [&](double& gpu_ms_out, std::string& err_out) -> bool {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        alloc->reset();
        cb->beginCommandBuffer(alloc);
        MTL4::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setArgumentTable(at);
        for (uint32_t i = 0; i < D; ++i) {
            if (sch.barrier_before[i]) {
                enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, vis_opt);
            }
            at->setAddress(args_gpu + uint64_t(i) * 256u, 0);
            enc->dispatchThreadgroups(grid, threads);
        }
        enc->endEncoding();
        cb->endCommandBuffer();

        FeedbackState fb;
        MTL4::CommitOptions* opts = MTL4::CommitOptions::alloc()->init();
        opts->addFeedbackHandler([&fb](MTL4::CommitFeedback* p) {
            std::lock_guard<std::mutex> lk(fb.mu);
            if (p) {
                if (p->error()) fb.err_str = p->error()->localizedDescription()->utf8String();
                const double s = p->GPUStartTime();
                const double e = p->GPUEndTime();
                if (e > s) fb.gpu_ms = (e - s) * 1e3;
            }
            fb.done = true;
            fb.cv.notify_one();
        });
        const MTL4::CommandBuffer* cbs[1] = {cb};
        q4->commit(cbs, 1, opts);
        {
            std::unique_lock<std::mutex> lk(fb.mu);
            if (!fb.cv.wait_for(lk, std::chrono::seconds(15), [&fb] { return fb.done; })) {
                err_out = "MTL4 commit feedback timed out";
                opts->release();
                pool->release();
                return false;
            }
        }
        opts->release();
        pool->release();
        if (!fb.err_str.empty()) {
            err_out = fb.err_str;
            return false;
        }
        gpu_ms_out = fb.gpu_ms;
        return true;
    };

    init_buffers(buf_a, buf_b, buf_side, sch.n_vec4, D, sch.n_tgs);
    double dummy = 0.0;
    std::string run_err;
    if (!exec_once(dummy, run_err)) {
        res.note = run_err;
        cb->release();
        alloc->release();
        at->release();
        rs->release();
        q4->release();
        return res;
    }
    res.supported = true;
    res.checksum = compute_checksum(buf_a, buf_b, buf_side, sch);

    for (int i = 0; i < warmup; ++i) {
        if (!exec_once(dummy, run_err)) {
            res.supported = false;
            res.note = run_err;
            break;
        }
    }

    if (res.supported) {
        std::vector<double> wall_v, gpu_v;
        wall_v.reserve(static_cast<size_t>(iters));
        gpu_v.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            double gms = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            if (!exec_once(gms, run_err)) {
                res.supported = false;
                res.note = run_err;
                break;
            }
            const auto t1 = std::chrono::steady_clock::now();
            wall_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            gpu_v.push_back(gms);
        }
        if (res.supported) {
            std::sort(wall_v.begin(), wall_v.end());
            std::sort(gpu_v.begin(), gpu_v.end());
            res.wall_ms = wall_v[wall_v.size() / 2];
            res.gpu_ms = gpu_v[gpu_v.size() / 2];
        }
    }

    cb->release();
    alloc->release();
    at->release();
    rs->release();
    q4->release();
    return res;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const uint32_t n_dispatches = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 836u;
    const int iters = (argc > 2) ? std::max(5, std::atoi(argv[2])) : 50;
    const uint32_t n_vec4 = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 4096u;
    const int warmup = 5;

    NS::AutoreleasePool* root_pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    if (!dev) {
        std::fprintf(stderr, "mtl4_barrier_probe: no Metal device available\n");
        root_pool->release();
        return 1;
    }

    const bool has_mtl4_hw =
#if __has_include(<Metal/MTL4CommandBuffer.hpp>)
        dev->supportsFamily(MTL::GPUFamilyMetal4);
#else
        false;
#endif
    std::printf("mtl4_barrier_probe: device=%s  dispatches=%u  elems_vec4=%u (%.1f KiB)  iters=%d  MTL4_headers=%d  GPUFamilyMetal4=%d\n",
                dev->name()->utf8String(), n_dispatches, n_vec4,
                double(n_vec4) * 16.0 / 1024.0, iters,
#if __has_include(<Metal/MTL4CommandBuffer.hpp>)
                1,
#else
                0,
#endif
                has_mtl4_hw ? 1 : 0);

    NS::Error* err = nullptr;
    MTL::CompileOptions* copts = MTL::CompileOptions::alloc()->init();
    NS::String* src_str = NS::String::string(kProbeMsl, NS::UTF8StringEncoding);
    MTL::Library* lib = dev->newLibrary(src_str, copts, &err);
    copts->release();
    if (!lib) {
        std::fprintf(stderr, "mtl4_barrier_probe: MSL compile failed: %s\n",
                     err ? err->localizedDescription()->utf8String() : "unknown");
        dev->release();
        root_pool->release();
        return 1;
    }
    MTL::Function* fn = lib->newFunction(NS::String::string("probe_rmw", NS::UTF8StringEncoding));
    MTL::ComputePipelineDescriptor* pdesc = MTL::ComputePipelineDescriptor::alloc()->init();
    pdesc->setComputeFunction(fn);
    pdesc->setSupportIndirectCommandBuffers(true);
    MTL::ComputePipelineState* pso = dev->newComputePipelineState(pdesc, MTL::PipelineOptionNone, nullptr, &err);
    pdesc->release();
    fn->release();
    lib->release();
    if (!pso) {
        std::fprintf(stderr, "mtl4_barrier_probe: PSO creation failed: %s\n",
                     err ? err->localizedDescription()->utf8String() : "unknown");
        dev->release();
        root_pool->release();
        return 1;
    }

    const uint32_t n_tgs = (n_vec4 + 255u) / 256u;
    const size_t data_bytes = size_t(n_vec4) * 16u;
    const size_t side_bytes = std::max<size_t>(256u, size_t(n_dispatches) * size_t(n_tgs) * sizeof(float));
    const size_t args_bytes = size_t(n_dispatches) * 256u;
    const MTL::ResourceOptions ropts = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;
    MTL::Buffer* buf_a = dev->newBuffer(data_bytes, ropts);
    MTL::Buffer* buf_b = dev->newBuffer(data_bytes, ropts);
    MTL::Buffer* buf_side = dev->newBuffer(side_bytes, ropts);
    MTL::Buffer* args_buf = dev->newBuffer(args_bytes, ropts);
    MTL::CommandQueue* q3 = dev->newCommandQueue();

    std::vector<uint32_t> barrier_sweep = {680u, 400u, 200u, 0u};
    for (uint32_t& b : barrier_sweep) {
        if (b >= n_dispatches) b = (n_dispatches > 0) ? (n_dispatches - 1u) : 0u;
    }

    std::printf("\n%-8s | %-20s | %-20s | %-20s | %-20s | %s\n",
                "Barriers", "M3 Direct (gpu/wall)", "M3 ICB (gpu/wall)",
                "M4 DevVis (gpu/wall)", "M4 NoVis (gpu/wall)", "Parity");
    std::printf("%s\n", std::string(118, '-').c_str());

    double m3d_0 = 0.0, m3i_0 = 0.0, m4d_0 = 0.0;
    double m3d_680 = 0.0, m3i_680 = 0.0, m4d_680 = 0.0;
    bool have_m4 = false;

    for (uint32_t nb : barrier_sweep) {
        Schedule sch = build_schedule(n_dispatches, nb, n_vec4,
                                      buf_a->gpuAddress(), buf_b->gpuAddress(), buf_side->gpuAddress());
        uint8_t* adst = static_cast<uint8_t*>(args_buf->contents());
        std::memset(adst, 0, args_bytes);
        for (uint32_t i = 0; i < n_dispatches; ++i) {
            std::memcpy(adst + size_t(i) * 256u, &sch.args[i], sizeof(ProbeArgs));
        }

        const BenchResult r_m3d = run_m3_direct(dev, q3, pso, buf_a, buf_b, buf_side, args_buf, sch, warmup, iters);
        const BenchResult r_m3i = run_m3_icb(dev, q3, pso, buf_a, buf_b, buf_side, args_buf, sch, warmup, iters);
        BenchResult r_m4d, r_m4n;
#if __has_include(<Metal/MTL4CommandBuffer.hpp>)
        if (has_mtl4_hw) {
            r_m4d = run_m4_direct(dev, pso, buf_a, buf_b, buf_side, args_buf, sch,
                                  MTL4::VisibilityOptionDevice, warmup, iters);
            r_m4n = run_m4_direct(dev, pso, buf_a, buf_b, buf_side, args_buf, sch,
                                  MTL4::VisibilityOptionNone, warmup, iters);
        }
#endif
        auto fmt = [](const BenchResult& r) -> std::string {
            if (!r.supported) return r.note.empty() ? "N/A" : ("N/A(" + r.note.substr(0, 12) + ")");
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%6.3f / %6.3f ms", r.gpu_ms, r.wall_ms);
            return buf;
        };
        const double diff_icb = r_m3i.supported ? std::fabs(r_m3i.checksum - r_m3d.checksum) : 0.0;
        const double diff_m4 = r_m4d.supported ? std::fabs(r_m4d.checksum - r_m3d.checksum) : 0.0;
        const bool ok_icb = !r_m3i.supported || diff_icb <= 1e-3 * (1.0 + std::fabs(r_m3d.checksum));
        const bool ok_m4 = !r_m4d.supported || diff_m4 <= 1e-3 * (1.0 + std::fabs(r_m3d.checksum));
        std::printf("%-8u | %-20s | %-20s | %-20s | %-20s | %s (icb_d=%.2g m4_d=%.2g)\n",
                    sch.n_barriers, fmt(r_m3d).c_str(), fmt(r_m3i).c_str(),
                    fmt(r_m4d).c_str(), fmt(r_m4n).c_str(),
                    (ok_icb && ok_m4) ? "PASS" : "DIFF", diff_icb, diff_m4);

        if (nb == barrier_sweep.front()) {
            m3d_680 = r_m3d.gpu_ms;
            m3i_680 = r_m3i.supported ? r_m3i.gpu_ms : 0.0;
            m4d_680 = r_m4d.supported ? r_m4d.gpu_ms : 0.0;
            have_m4 = r_m4d.supported;
        }
        if (nb == 0u) {
            m3d_0 = r_m3d.gpu_ms;
            m3i_0 = r_m3i.supported ? r_m3i.gpu_ms : 0.0;
            m4d_0 = r_m4d.supported ? r_m4d.gpu_ms : 0.0;
        }
    }

    const uint32_t max_b = barrier_sweep.front();
    if (max_b > 0) {
        const double us_m3d = (m3d_680 - m3d_0) * 1e3 / double(max_b);
        const double us_m3i = (m3i_680 > 0.0) ? (m3i_680 - m3i_0) * 1e3 / double(max_b) : 0.0;
        const double us_m4d = have_m4 ? (m4d_680 - m4d_0) * 1e3 / double(max_b) : 0.0;
        std::printf("\nSummary (marginal GPU cost per barrier across %u -> 0 barriers):\n", max_b);
        std::printf("  M3 Direct : %.3f ms bubble (%.2f us/barrier)\n", m3d_680 - m3d_0, us_m3d);
        if (m3i_680 > 0.0) {
            std::printf("  M3 ICB    : %.3f ms bubble (%.2f us/barrier)\n", m3i_680 - m3i_0, us_m3i);
        }
        if (have_m4) {
            const double delta_vs_icb_ms = (m3i_680 > 0.0) ? (m3i_680 - m4d_680) : (m3d_680 - m4d_680);
            const double pct_vs_icb = (m3i_680 > 0.0) ? (100.0 * delta_vs_icb_ms / m3i_680) : 0.0;
            std::printf("  M4 DevVis : %.3f ms bubble (%.2f us/barrier) | vs M3 ICB: %+.3f ms (%+.1f%%)\n",
                        m4d_680 - m4d_0, us_m4d, delta_vs_icb_ms, pct_vs_icb);
            std::printf("  Go/No-Go  : %s\n",
                        (delta_vs_icb_ms >= 0.4)
                            ? "GO (>= 0.4 ms/tok win vs M3 ICB -> follow-up MTL4 runtime PR justified)"
                            : "NO-GO (< 0.4 ms/tok win vs M3 ICB -> keep Metal 3 ICB + ParallelScope)");
        } else {
            std::printf("  M4 DevVis : not available on this host/SDK\n");
        }
    }

    q3->release();
    args_buf->release();
    buf_side->release();
    buf_b->release();
    buf_a->release();
    pso->release();
    dev->release();
    root_pool->release();
    return 0;
}
