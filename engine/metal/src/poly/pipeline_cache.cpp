// metal/src/poly/pipeline_cache.cpp - Opt-in persistent MTLBinaryArchive disk cache for strata-poly pipelines.
#include "pipeline_cache.hpp"
#include "strata/gpu/metal.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kArchiveSchemaTag = "polystrata-mtl-binarc-v1";

const char* raw_archive_dir_env() noexcept {
    return std::getenv("STRATA_METAL_ARCHIVE_DIR");
}

bool icb_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_ICB");
        return !v || v[0] != '0';
    }();
    return on;
}

struct ScopedAutoreleasePool {
    NS::AutoreleasePool* pool = nullptr;
    ScopedAutoreleasePool() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~ScopedAutoreleasePool() {
        if (pool) pool->release();
    }
    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
};

template <typename T>
struct ScopedObj {
    T* ptr = nullptr;
    explicit ScopedObj(T* p = nullptr) noexcept : ptr(p) {}
    ~ScopedObj() {
        if (ptr) ptr->release();
    }
    ScopedObj(const ScopedObj&) = delete;
    ScopedObj& operator=(const ScopedObj&) = delete;
    T* get() const noexcept { return ptr; }
    T* operator->() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
    void reset(T* p = nullptr) noexcept {
        if (ptr) ptr->release();
        ptr = p;
    }
    T* release_ownership() noexcept {
        T* p = ptr;
        ptr = nullptr;
        return p;
    }
};

std::string normalize_dir(const char* raw) {
    if (!raw || raw[0] == '\0') return {};
    std::error_code ec;
    const std::filesystem::path p(raw);
    const std::filesystem::path abs = std::filesystem::absolute(p, ec);
    return ec ? std::string(raw) : abs.string();
}

std::string read_sysctl_string(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return {};
    std::string buf(len, '\0');
    if (sysctlbyname(name, buf.data(), &len, nullptr, 0) != 0) return {};
    while (!buf.empty() && buf.back() == '\0') buf.pop_back();
    return buf;
}

struct HostFingerprint {
    std::string dev_name;
    std::string arch_name;
    std::string os_ver;
    std::string os_rel;
};

const HostFingerprint& host_fingerprint(MTL::Device* dev) {
    static const HostFingerprint fp = [dev] {
        ScopedAutoreleasePool pool;
        HostFingerprint out;
        if (dev) {
            if (NS::String* n = dev->name(); n && n->utf8String()) {
                out.dev_name = n->utf8String();
            }
            if (MTL::Architecture* a = dev->architecture(); a && a->name() && a->name()->utf8String()) {
                out.arch_name = a->name()->utf8String();
            }
        }
        out.os_ver = read_sysctl_string("kern.osversion");
        out.os_rel = read_sysctl_string("kern.osrelease");
        return out;
    }();
    return fp;
}

std::string compute_archive_key_hex(const char* source_name, const char* source, bool fast_math, bool icb_on,
                                    const char* dev_name, const char* arch_name, const char* os_ver,
                                    const char* os_rel) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto feed = [&](const char* data, size_t len) {
        const uint64_t le_len = static_cast<uint64_t>(len);
        uint8_t hdr[8];
        for (int i = 0; i < 8; ++i) {
            hdr[i] = static_cast<uint8_t>((le_len >> (i * 8)) & 0xffu);
        }
        CC_SHA256_Update(&ctx, hdr, static_cast<CC_LONG>(sizeof(hdr)));
        if (len > 0 && data) {
            size_t off = 0;
            while (off < len) {
                const size_t chunk = std::min<size_t>(len - off, size_t(1) << 30);
                CC_SHA256_Update(&ctx, data + off, static_cast<CC_LONG>(chunk));
                off += chunk;
            }
        }
    };
    auto feed_cstr = [&](const char* s) {
        if (!s) feed("", 0);
        else feed(s, std::strlen(s));
    };

    feed_cstr(kArchiveSchemaTag);
    feed_cstr(dev_name);
    feed_cstr(arch_name);
    feed_cstr(os_ver);
    feed_cstr(os_rel);
    feed_cstr(icb_on ? "icb1" : "icb0");
    feed_cstr(fast_math ? "fm1" : "fm0");
    feed_cstr(source_name);
    feed_cstr(source);

    unsigned char digest[CC_SHA256_DIGEST_LENGTH]{};
    CC_SHA256_Final(digest, &ctx);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.resize(CC_SHA256_DIGEST_LENGTH * 2);
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2] = kHex[(digest[i] >> 4) & 0xfu];
        hex[i * 2 + 1] = kHex[digest[i] & 0xfu];
    }
    return hex;
}

std::string sanitize_source_name(const char* name) {
    if (!name || !*name) return "unnamed";
    std::string out;
    out.reserve(std::strlen(name));
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(name); *p; ++p) {
        const unsigned char c = *p;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? "unnamed" : out;
}

const char* ns_error_str(NS::Error* e, const char* fallback = "?") noexcept {
    if (e && e->localizedDescription() && e->localizedDescription()->utf8String()) {
        return e->localizedDescription()->utf8String();
    }
    return fallback;
}

struct LibEntry {
    MTL::Library* lib = nullptr;
    MTL::BinaryArchive* archive = nullptr;
    std::string archive_path;
    bool dirty = false;
    bool loaded_from_disk = false;
};

struct CacheState {
    std::mutex mu;
    std::atomic<bool> active{false};
    bool use_override = false;
    std::string env_dir;
    std::string override_dir;
    std::unordered_map<std::string, LibEntry> libs;
    std::unordered_map<std::string, MTL::ComputePipelineState*> pipes;
    std::vector<MTL::ComputePipelineState*> retired_pipes;
    PipelineArchiveStats stats;
    bool warned_dir_error = false;
    bool warned_save_error = false;
    uint64_t tmp_seq = 0;

    CacheState() {
        env_dir = normalize_dir(raw_archive_dir_env());
        recompute_active_locked();
    }

    const std::string& active_dir_locked() const noexcept {
        return use_override ? override_dir : env_dir;
    }

    void recompute_active_locked() noexcept {
        const std::string& dir = active_dir_locked();
        if (dir.empty()) {
            active.store(false, std::memory_order_release);
            return;
        }
        active.store(gpu::metal::prof_level() == 0, std::memory_order_release);
    }
};

CacheState& cache_state() {
    static CacheState* s = new CacheState();
    return *s;
}

void flush_pipeline_archives_atexit() {
    flush_pipeline_archives();
}

void register_atexit_flush_once() {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(flush_pipeline_archives_atexit); });
}

MTL::BinaryArchive* make_empty_archive(MTL::Device* dev) {
    ScopedObj<MTL::BinaryArchiveDescriptor> bdesc(MTL::BinaryArchiveDescriptor::alloc()->init());
    bdesc->setUrl(nullptr);
    NS::Error* berr = nullptr;
    return dev->newBinaryArchive(bdesc.get(), &berr);
}

}  // namespace

bool pipeline_archive_enabled() noexcept {
    return cache_state().active.load(std::memory_order_acquire);
}

PipelineArchiveStats pipeline_archive_stats() noexcept {
    CacheState& st = cache_state();
    std::lock_guard<std::mutex> lk(st.mu);
    return st.stats;
}

std::string compute_pipeline_archive_key_for_test(const char* source_name, const char* source, bool fast_math,
                                                  bool icb_on, const char* dev_name, const char* arch_name,
                                                  const char* os_ver, const char* os_rel) {
    return compute_archive_key_hex(source_name, source, fast_math, icb_on, dev_name, arch_name, os_ver, os_rel);
}

void set_pipeline_archive_dir_for_test(const char* dir) {
    CacheState& st = cache_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (dir == nullptr) {
        st.use_override = false;
        st.override_dir.clear();
        st.env_dir = normalize_dir(raw_archive_dir_env());
    } else {
        st.use_override = true;
        st.override_dir = normalize_dir(dir);
    }

    st.retired_pipes.reserve(st.retired_pipes.size() + st.pipes.size());
    for (auto& kv : st.pipes) {
        if (kv.second) st.retired_pipes.push_back(kv.second);
    }
    st.pipes.clear();

    if (!st.libs.empty()) {
        ScopedAutoreleasePool pool;
        for (auto& kv : st.libs) {
            if (kv.second.archive) kv.second.archive->release();
            if (kv.second.lib) kv.second.lib->release();
        }
        st.libs.clear();
    }

    st.stats = PipelineArchiveStats{};
    st.warned_dir_error = false;
    st.warned_save_error = false;
    st.recompute_active_locked();
}

MTL::ComputePipelineState* pipeline(const char* source_name, const char* source, const char* function,
                                    std::string& err, bool fast_math) {
    // Default-OFF and profiling bypass: delegate directly to upstream runtime.cpp for a byte-identical
    // default path and full profiler kernel names.
    if (!pipeline_archive_enabled()) {
        return gpu::metal::pipeline(source_name, source, function, err, fast_math);
    }

    if (!source_name || !source || !function) {
        err = "invalid null pipeline argument";
        return nullptr;
    }

    CacheState& st = cache_state();
    const std::string lib_key = fast_math ? (std::string(source_name) + "_fm") : std::string(source_name);
    const std::string pipe_key = lib_key + "::" + function;

    std::unique_lock<std::mutex> lk(st.mu);
    const std::string& archive_dir = st.active_dir_locked();
    if (archive_dir.empty() || gpu::metal::prof_level() > 0) {
        lk.unlock();
        return gpu::metal::pipeline(source_name, source, function, err, fast_math);
    }

    if (auto it = st.pipes.find(pipe_key); it != st.pipes.end()) {
        return it->second;
    }

    MTL::Device* dev = gpu::metal::device();
    if (!dev) {
        err = "no Metal device";
        return nullptr;
    }

    ScopedAutoreleasePool pool;
    const bool icb_on = icb_enabled();

    auto lib_it = st.libs.find(lib_key);
    if (lib_it == st.libs.end()) {
        ScopedObj<MTL::CompileOptions> co(MTL::CompileOptions::alloc()->init());
        co->setMathMode(fast_math ? MTL::MathModeFast : MTL::MathModeSafe);
        NS::Error* compile_err = nullptr;
        NS::String* ns_src = NS::String::string(source, NS::UTF8StringEncoding);
        ScopedObj<MTL::Library> lib(ns_src ? dev->newLibrary(ns_src, co.get(), &compile_err) : nullptr);
        if (!lib) {
            err = std::string("MSL compile of ") + lib_key + ": " + ns_error_str(compile_err);
            return nullptr;
        }

        const HostFingerprint& fp = host_fingerprint(dev);
        const std::string key_hex = compute_archive_key_hex(
            source_name, source, fast_math, icb_on, fp.dev_name.c_str(), fp.arch_name.c_str(), fp.os_ver.c_str(),
            fp.os_rel.c_str());
        const std::string filename = sanitize_source_name(source_name) + "_" + (fast_math ? "fm1" : "fm0") + "_" +
                                     (icb_on ? "icb1" : "icb0") + "_" + key_hex.substr(0, 16) + ".mtlarc";
        const std::string archive_path = (std::filesystem::path(archive_dir) / filename).string();

        ScopedObj<MTL::BinaryArchive> archive;
        bool loaded_from_disk = false;

        std::error_code ec;
        const bool exists = std::filesystem::is_regular_file(archive_path, ec) && !ec;
        const uintmax_t fsize = exists ? std::filesystem::file_size(archive_path, ec) : 0;
        if (exists && !ec) {
            if (fsize > 0) {
                NS::String* ns_path = NS::String::string(archive_path.c_str(), NS::UTF8StringEncoding);
                NS::URL* url = ns_path ? NS::URL::fileURLWithPath(ns_path) : nullptr;
                if (url) {
                    ScopedObj<MTL::BinaryArchiveDescriptor> bdesc(MTL::BinaryArchiveDescriptor::alloc()->init());
                    bdesc->setUrl(url);
                    NS::Error* berr = nullptr;
                    archive.reset(dev->newBinaryArchive(bdesc.get(), &berr));
                    if (archive) {
                        loaded_from_disk = true;
                        ++st.stats.archives_loaded;
                    } else {
                        ++st.stats.corrupt_recovered;
                        std::fprintf(stderr, "strata-poly: Metal binary archive corrupt/stale (%s): %s; rebuilding\n",
                                     archive_path.c_str(), ns_error_str(berr, "invalid archive"));
                        archive.reset(make_empty_archive(dev));
                    }
                } else {
                    archive.reset(make_empty_archive(dev));
                }
            } else {
                ++st.stats.corrupt_recovered;
                std::fprintf(stderr, "strata-poly: Metal binary archive empty (%s); rebuilding\n",
                             archive_path.c_str());
                archive.reset(make_empty_archive(dev));
            }
        } else {
            archive.reset(make_empty_archive(dev));
        }

        LibEntry entry;
        entry.archive_path = archive_path;
        entry.loaded_from_disk = loaded_from_disk;
        lib_it = st.libs.emplace(lib_key, std::move(entry)).first;
        lib_it->second.lib = lib.release_ownership();
        lib_it->second.archive = archive.release_ownership();
    }

    LibEntry& entry = lib_it->second;
    NS::String* ns_fn = NS::String::string(function, NS::UTF8StringEncoding);
    ScopedObj<MTL::Function> fn(ns_fn ? entry.lib->newFunction(ns_fn) : nullptr);
    if (!fn) {
        err = std::string("no MSL function ") + function;
        return nullptr;
    }

    ScopedObj<MTL::ComputePipelineDescriptor> desc(MTL::ComputePipelineDescriptor::alloc()->init());
    desc->setComputeFunction(fn.get());
    if (icb_on) {
        desc->setSupportIndirectCommandBuffers(true);
    }

    MTL::ComputePipelineState* p = nullptr;
    NS::Error* pipe_err = nullptr;

    if (entry.archive != nullptr) {
        const NS::Object* objs[1] = {entry.archive};
        NS::Array* arr = NS::Array::array(objs, 1);

        if (entry.loaded_from_disk) {
            desc->setBinaryArchives(arr);
            NS::Error* hit_err = nullptr;
            p = dev->newComputePipelineState(desc.get(), MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &hit_err);
            if (p != nullptr) {
                ++st.stats.hits;
            }
        }

        if (p == nullptr) {
            ++st.stats.misses;
            // Compile once into the archive, then materialize from the archive without recompiling.
            desc->setBinaryArchives(nullptr);
            NS::Error* aerr = nullptr;
            if (entry.archive->addComputePipelineFunctions(desc.get(), &aerr)) {
                entry.dirty = true;
                register_atexit_flush_once();
            }
            desc->setBinaryArchives(arr);
            pipe_err = nullptr;
            p = dev->newComputePipelineState(desc.get(), MTL::PipelineOptionNone, nullptr, &pipe_err);
            if (p == nullptr) {
                // Defensive fallback if the archive rejected the descriptor.
                desc->setBinaryArchives(nullptr);
                pipe_err = nullptr;
                p = dev->newComputePipelineState(desc.get(), MTL::PipelineOptionNone, nullptr, &pipe_err);
            }
        }
    } else {
        p = dev->newComputePipelineState(desc.get(), MTL::PipelineOptionNone, nullptr, &pipe_err);
    }

    if (!p) {
        err = std::string("pipeline ") + function + ": " + ns_error_str(pipe_err);
        return nullptr;
    }

    ScopedObj<MTL::ComputePipelineState> owned_p(p);
    auto [pipe_it, inserted] = st.pipes.emplace(pipe_key, nullptr);
    (void) inserted;
    MTL::ComputePipelineState* raw_p = owned_p.release_ownership();
    pipe_it->second = raw_p;
    return raw_p;
}

void flush_pipeline_archives() noexcept {
    try {
        CacheState& st = cache_state();
        std::lock_guard<std::mutex> lk(st.mu);

        const std::string& archive_dir = st.active_dir_locked();
        if (archive_dir.empty()) return;

        bool any_dirty = false;
        for (const auto& kv : st.libs) {
            if (kv.second.dirty && kv.second.archive != nullptr) {
                any_dirty = true;
                break;
            }
        }
        if (!any_dirty) return;

        std::error_code ec;
        const std::filesystem::path dir_path(archive_dir);
        std::filesystem::create_directories(dir_path, ec);
        if (ec || !std::filesystem::is_directory(dir_path, ec) || ec) {
            ++st.stats.save_errors;
            if (!st.warned_dir_error) {
                st.warned_dir_error = true;
                std::fprintf(stderr, "strata-poly: cannot create Metal binary archive dir %s: %s\n",
                             archive_dir.c_str(), ec ? ec.message().c_str() : "not a directory");
            }
            return;
        }
        if (::access(archive_dir.c_str(), W_OK) != 0) {
            const int err_no = errno;
            ++st.stats.save_errors;
            if (!st.warned_dir_error) {
                st.warned_dir_error = true;
                std::fprintf(stderr, "strata-poly: Metal binary archive dir is not writable (%s): %s\n",
                             archive_dir.c_str(), std::strerror(err_no));
            }
            return;
        }

        const unsigned long long pid = static_cast<unsigned long long>(::getpid());
        ScopedAutoreleasePool pool;

        for (auto& kv : st.libs) {
            LibEntry& entry = kv.second;
            if (!entry.dirty || entry.archive == nullptr) continue;

            const uint64_t seq = ++st.tmp_seq;
            const std::string tmp_path = entry.archive_path + ".tmp." + std::to_string(pid) + "." +
                                         std::to_string(static_cast<unsigned long long>(seq));
            NS::String* ns_tmp = NS::String::string(tmp_path.c_str(), NS::UTF8StringEncoding);
            NS::URL* tmp_url = ns_tmp ? NS::URL::fileURLWithPath(ns_tmp) : nullptr;
            NS::Error* serr = nullptr;
            const bool serialized = (tmp_url != nullptr) && entry.archive->serializeToURL(tmp_url, &serr);
            if (serialized) {
                if (std::rename(tmp_path.c_str(), entry.archive_path.c_str()) == 0) {
                    entry.dirty = false;
                    ++st.stats.archives_saved;
                } else {
                    const int err_no = errno;
                    std::remove(tmp_path.c_str());
                    ++st.stats.save_errors;
                    if (!st.warned_save_error) {
                        st.warned_save_error = true;
                        std::fprintf(stderr, "strata-poly: failed to rename Metal binary archive %s: %s\n",
                                     entry.archive_path.c_str(), std::strerror(err_no));
                    }
                    if (err_no == EACCES || err_no == EROFS || err_no == EPERM) break;
                }
            } else {
                const int err_no = errno;
                std::remove(tmp_path.c_str());
                ++st.stats.save_errors;
                if (!st.warned_save_error) {
                    st.warned_save_error = true;
                    std::fprintf(stderr, "strata-poly: failed to save Metal binary archive %s: %s\n",
                                 entry.archive_path.c_str(), ns_error_str(serr, "serializeToURL failed"));
                }
                if (err_no == EACCES || err_no == EROFS || err_no == EPERM ||
                    ::access(archive_dir.c_str(), W_OK) != 0) {
                    break;
                }
            }
        }
    } catch (...) {
        try {
            CacheState& st = cache_state();
            std::lock_guard<std::mutex> lk(st.mu);
            ++st.stats.save_errors;
        } catch (...) {
        }
    }
}

}  // namespace strata::poly::metal_detail
