// metal/src/poly/hw_topo.cpp - IOKit AGXAccelerator topology probe and STRATA_METAL_AUTOTUNE policy.
#include "hw_topo.hpp"
#include "strata/gpu/metal.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>
#endif

namespace strata::poly::metal_detail {
namespace {

std::mutex g_topo_mu;
MetalHwTopo g_topo_override_storage;
std::atomic<const MetalHwTopo*> g_topo_override{nullptr};
std::atomic<int> g_autotune_override{-1};  // -1 = env, 0 = off, 1 = on

std::string lower_copy(const char* raw) {
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

#if defined(__APPLE__)
bool cf_to_int(CFTypeRef ref, int& out) noexcept {
    if (!ref) return false;
    const CFTypeID tid = CFGetTypeID(ref);
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v)) {
            out = static_cast<int>(v);
            return true;
        }
        return false;
    }
    if (tid == CFDataGetTypeID()) {
        auto data = static_cast<CFDataRef>(ref);
        const CFIndex len = CFDataGetLength(data);
        const UInt8* bytes = CFDataGetBytePtr(data);
        if (!bytes) return false;
        if (len == 4) {
            uint32_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            out = static_cast<int>(v);
            return true;
        }
        if (len == 8) {
            uint64_t v = 0;
            std::memcpy(&v, bytes, sizeof(v));
            out = static_cast<int>(v);
            return true;
        }
    }
    return false;
}

bool cf_to_char(CFTypeRef ref, char& out) noexcept {
    if (!ref) return false;
    const CFTypeID tid = CFGetTypeID(ref);
    if (tid == CFStringGetTypeID()) {
        char buf[16]{};
        if (CFStringGetCString(static_cast<CFStringRef>(ref), buf, sizeof(buf), kCFStringEncodingUTF8) &&
            buf[0] != '\0') {
            out = buf[0];
            return true;
        }
        return false;
    }
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v) && v >= 32 && v <= 126) {
            out = static_cast<char>(v);
            return true;
        }
    }
    return false;
}

void probe_iokit_agx(MetalHwTopo& topo) noexcept {
    CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
    if (!match) return;
    io_iterator_t iter = 0;
#if defined(kIOMainPortDefault)
    const mach_port_t port = kIOMainPortDefault;
#else
    const mach_port_t port = 0;
#endif
    // IOServiceGetMatchingServices always consumes one reference to `match`.
    if (IOServiceGetMatchingServices(port, match, &iter) != KERN_SUCCESS) return;
    for (io_object_t svc = IOIteratorNext(iter); svc != 0; svc = IOIteratorNext(iter)) {
        bool got_cores = false;
        if (CFTypeRef cc = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
            int v = 0;
            if (cf_to_int(cc, v) && v > 0) {
                topo.gpu_cores = v;
                topo.from_iokit = true;
                got_cores = true;
            }
            CFRelease(cc);
        }
        if (CFTypeRef cfg =
                IORegistryEntryCreateCFProperty(svc, CFSTR("GPUConfigurationVariable"), kCFAllocatorDefault, 0)) {
            if (CFGetTypeID(cfg) == CFDictionaryGetTypeID()) {
                auto dict = static_cast<CFDictionaryRef>(cfg);
                int v = 0;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("num_mgpus")), v) && v > 0) topo.num_mgpus = v;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("num_gps")), v) && v > 0) topo.num_gps = v;
                if (cf_to_int(CFDictionaryGetValue(dict, CFSTR("gpu_gen")), v) && v > 0) topo.gpu_gen = v;
                char ch = '\0';
                if (cf_to_char(CFDictionaryGetValue(dict, CFSTR("gpu_var")), ch)) topo.gpu_var = ch;
            }
            CFRelease(cfg);
        }
        IOObjectRelease(svc);
        if (got_cores) break;
    }
    IOObjectRelease(iter);
}
#endif

MetalHwTopo probe_hw_topo() noexcept {
    MetalHwTopo topo{};
    try {
        gpu::DeviceProp prop{};
        if (gpu::get_device_properties(&prop, 0) == gpu::kSuccess) {
            topo.working_set_bytes = prop.totalGlobalMem;
            topo.is_apple10 = (std::strcmp(prop.gcnArchName, "apple10") == 0);
            topo.device_name = prop.name;
        }
#if defined(__APPLE__)
        {
            uint64_t mem = 0;
            size_t len = sizeof(mem);
            if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) {
                topo.host_ram_bytes = mem;
            }
        }
        {
            int sme = 0;
            size_t len = sizeof(sme);
            if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &len, nullptr, 0) == 0 && len == sizeof(sme)) {
                topo.has_sme = (sme != 0);
            }
        }
        probe_iokit_agx(topo);
#endif
        int ov_cores = 0;
        try {
            ov_cores = parse_test_gpu_cores_env(std::getenv("STRATA_METAL_TEST_GPU_CORES"));
        } catch (...) {
            ov_cores = 0;
        }
        if (ov_cores > 0) {
            topo.gpu_cores = ov_cores;
            topo.from_iokit = false;
        } else if (topo.gpu_cores <= 0) {
            topo.gpu_cores = topo.is_apple10 ? 10 : 8;
            topo.from_iokit = false;
        }
    } catch (...) {
        if (topo.gpu_cores <= 0) {
            topo.gpu_cores = topo.is_apple10 ? 10 : 8;
            topo.from_iokit = false;
        }
    }
    return topo;
}

}  // namespace

int parse_test_gpu_cores_env(const char* raw) {
    if (!raw || !*raw) return 0;
    if (std::isspace(static_cast<unsigned char>(raw[0])) || raw[0] == '-' || raw[0] == '+') {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_TEST_GPU_CORES (expected positive integer 1..512): ") + raw);
    }
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || parsed <= 0) {
        throw std::runtime_error(
            std::string("invalid STRATA_METAL_TEST_GPU_CORES (expected positive integer 1..512): ") + raw);
    }
    return static_cast<int>(std::clamp<long long>(parsed, 1LL, 512LL));
}

bool parse_metal_autotune_env(const char* raw) {
    if (!raw || !*raw) return true;
    const std::string s = lower_copy(raw);
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto" || s == "refresh") return true;
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    throw std::runtime_error(
        std::string("invalid STRATA_METAL_AUTOTUNE (expected 0/1/off/on/auto/refresh): ") + raw);
}

bool metal_autotune_enabled() noexcept {
    const int ov = g_autotune_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
        try {
            return parse_metal_autotune_env(std::getenv("STRATA_METAL_AUTOTUNE"));
        } catch (...) {
            return false;
        }
    }();
    return env_on;
}

int parse_metal_serve_warmup_env(const char* raw) {
    if (!raw || !*raw) return -1;
    const std::string s = lower_copy(raw);
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto") return 1;
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    throw std::runtime_error(
        std::string("invalid STRATA_METAL_SERVE_WARMUP (expected 0/1/off/on/true/false/yes/no/auto): ") + raw);
}

bool metal_serve_warmup_enabled() noexcept {
    try {
        const int env = parse_metal_serve_warmup_env(std::getenv("STRATA_METAL_SERVE_WARMUP"));
        if (env >= 0) return env != 0;
    } catch (...) {
        return false;
    }
    return metal_autotune_enabled();
}

void metal_autotune_validate_env() {
    (void) parse_metal_autotune_env(std::getenv("STRATA_METAL_AUTOTUNE"));
    (void) parse_test_gpu_cores_env(std::getenv("STRATA_METAL_TEST_GPU_CORES"));
    (void) parse_metal_serve_warmup_env(std::getenv("STRATA_METAL_SERVE_WARMUP"));
}

void set_metal_autotune_override_for_test(int mode) {
    g_autotune_override.store(mode, std::memory_order_release);
}

int parse_optional_bool_env(const char* name) noexcept {
    if (!name || !*name) return -1;
    const char* v = std::getenv(name);
    if (!v || !*v) return -1;
    auto eq = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(v[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    return 0;
}

bool metal_prefill_fuse_enabled() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled();
}

const MetalHwTopo& hw_topo() noexcept {
    if (const MetalHwTopo* ov = g_topo_override.load(std::memory_order_acquire)) return *ov;
    static const MetalHwTopo base = probe_hw_topo();
    return base;
}

void set_hw_topo_override_for_test(const MetalHwTopo* topo) {
    std::lock_guard<std::mutex> lk(g_topo_mu);
    if (!topo) {
        g_topo_override.store(nullptr, std::memory_order_release);
    } else {
        g_topo_override_storage = *topo;
        g_topo_override.store(&g_topo_override_storage, std::memory_order_release);
    }
}

bool auto_moe_mpp(const MetalHwTopo& topo, bool optimize) noexcept {
    return optimize && topo.is_apple10 && metal_autotune_enabled();
}

void log_metal_hw_topo() {
    const MetalHwTopo& t = hw_topo();
    gpu::DeviceProp prop{};
    const bool ok = (gpu::get_device_properties(&prop, 0) == gpu::kSuccess);
    const char* arch = (ok && prop.gcnArchName[0]) ? prop.gcnArchName : (t.is_apple10 ? "apple10" : "apple");
    const char* name = !t.device_name.empty() ? t.device_name.c_str() : "Apple GPU";
    const char* src_note = "";
    if (!t.from_iokit) {
        const char* ov = std::getenv("STRATA_METAL_TEST_GPU_CORES");
        src_note = (ov && *ov) ? " (override)" : " (fallback)";
    }
    const char var_ch = (t.gpu_var >= 32 && t.gpu_var <= 126) ? t.gpu_var : '?';
    std::fprintf(stderr,
                 "strata-poly: Metal topology: %s (%s, %d GPU cores%s, %d mGPUs, gen=%d, var=%c, RAM=%.1f GiB, autotune=%s)\n",
                 name, arch, t.gpu_cores, src_note, t.num_mgpus, t.gpu_gen, var_ch,
                 double(t.host_ram_bytes) / double(uint64_t(1) << 30),
                 metal_autotune_enabled() ? "on" : "off");
}

}  // namespace strata::poly::metal_detail
