// metal/src/poly/hw_topo.hpp - Apple Silicon Metal physical topology probe (IOKit AGXAccelerator),
// closed-form occupancy scaling equations, and STRATA_METAL_AUTOTUNE escape hatch.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {

struct MetalHwTopo {
    int gpu_cores = 0;              // AGXAccelerator "gpu-core-count" (fallback: is_apple10 ? 10 : 8)
    int num_mgpus = 0;              // GPUConfigurationVariable["num_mgpus"]
    int num_gps = 0;                // GPUConfigurationVariable["num_gps"]
    int gpu_gen = 0;                // GPUConfigurationVariable["gpu_gen"]
    char gpu_var = '\0';            // GPUConfigurationVariable["gpu_var"] ('G','S','C','D')
    uint64_t host_ram_bytes = 0;    // sysctl hw.memsize
    uint64_t working_set_bytes = 0; // prop.totalGlobalMem
    bool is_apple10 = false;        // prop.gcnArchName == "apple10"
    bool has_sme = false;           // sysctl hw.optional.arm.FEAT_SME
    bool from_iokit = false;        // true if gpu_cores read from AGXAccelerator
    std::string device_name;        // prop.name
};

/// Process-cached physical topology (lock-free fast path; honors set_hw_topo_override_for_test()).
const MetalHwTopo& hw_topo() noexcept;

/// Test-only runtime topology override (copies *topo; pass nullptr to reset to real hardware).
void set_hw_topo_override_for_test(const MetalHwTopo* topo);

/// Parse STRATA_METAL_TEST_GPU_CORES: returns 0 when null/empty, positive int clamped to [1, 512],
/// or throws std::runtime_error on invalid input.
int parse_test_gpu_cores_env(const char* raw);

/// Parse STRATA_METAL_AUTOTUNE: unset/empty/1/on/true/yes/auto/refresh -> true; 0/off/false/no -> false;
/// throws std::runtime_error on invalid input.
bool parse_metal_autotune_env(const char* raw);

/// Global capability auto-promotion switch (default true; STRATA_METAL_AUTOTUNE=0 disables all auto-promotion).
bool metal_autotune_enabled() noexcept;

/// Eager startup validation for STRATA_METAL_AUTOTUNE, STRATA_METAL_TEST_GPU_CORES, and STRATA_METAL_SERVE_WARMUP.
void metal_autotune_validate_env();

/// Parse STRATA_METAL_SERVE_WARMUP: unset/empty -> -1 (follow metal_autotune_enabled());
/// 1/on/true/yes/auto -> 1; 0/off/false/no -> 0; throws std::runtime_error on invalid input.
int parse_metal_serve_warmup_env(const char* raw);

/// Startup 1-token Metal serve graph warmup switch (STRATA_METAL_SERVE_WARMUP): explicit env > metal_autotune_enabled().
bool metal_serve_warmup_enabled() noexcept;

/// Test-only runtime override for metal_autotune_enabled(): -1 = env, 0 = off, 1 = on.
void set_metal_autotune_override_for_test(int mode);

/// Shared tri-state boolean env helper: -1 = unset/empty, 1 = truthy (1/on/true/yes), 0 = falsy.
int parse_optional_bool_env(const char* name) noexcept;

/// Unified master prefill-fusion switch (STRATA_METAL_PREFILL_FUSE): explicit env > metal_autotune_enabled().
bool metal_prefill_fuse_enabled() noexcept;

/// Default MPP policy. Dispatch also requires a successful cooperative layout probe.
bool auto_moe_mpp(const MetalHwTopo& topo, bool optimize) noexcept;

/// Print one concise startup topology summary line to stderr.
void log_metal_hw_topo();

// ---- Pure closed-form occupancy scaling equations (parameterized by physical GPU core count) ----

inline uint64_t topo_nr4_min(int gpu_cores) noexcept {
    return std::max<uint64_t>(2048ULL, uint64_t(std::max(gpu_cores, 1)) * 128ULL);
}

inline uint64_t topo_planar_q8_nr4_min(int gpu_cores) noexcept {
    return std::max<uint64_t>(512ULL, uint64_t(std::max(gpu_cores, 1)) * 64ULL);
}

inline uint32_t topo_mma256_nt2_min_no(int gpu_cores) noexcept {
    return std::max<uint32_t>(2048u, uint32_t(std::max(gpu_cores, 1)) * 128u);
}

inline uint32_t topo_mma256_nt1_min_no(int gpu_cores) noexcept {
    return std::max<uint32_t>(2048u, uint32_t(std::max(gpu_cores, 1)) * 64u);
}

inline uint32_t topo_fast_mulr2_min_no(int gpu_cores) noexcept {
    return gpu_cores >= 32 ? uint32_t(gpu_cores) * 32u : 0u;
}

inline uint64_t topo_gemm_min_tgs(int gpu_cores) noexcept {
    return std::max<uint64_t>(16ULL, uint64_t(std::max(gpu_cores, 1)) * 2ULL);
}

inline int topo_default_prompt_batch(const MetalHwTopo& topo) noexcept {
    return (topo.is_apple10 && topo.host_ram_bytes >= (uint64_t(64) << 30)) ? 4096 : 1024;
}

}  // namespace strata::poly::metal_detail
