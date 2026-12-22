#pragma once

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif
#endif

namespace strata::poly {

struct CpuCoreDesc {
    uint8_t efficiency_class = 0;
    int logical_threads = 0;
    bool smt = false;
};

struct CpuTopologySummary {
    int total_logical = 0;
    int physical_cores = 0;
    int p_cores = 0;
    int p_threads = 0;
    int e_cores = 0;
    int e_threads = 0;
    bool is_hybrid = false;
};

inline CpuTopologySummary summarize_cpu_topology(const std::vector<CpuCoreDesc>& cores) {
    CpuTopologySummary out{};
    if (cores.empty()) return out;

    uint8_t min_eff = 255;
    uint8_t max_eff = 0;
    int valid_cores = 0;
    for (const CpuCoreDesc& c : cores) {
        if (c.logical_threads <= 0) continue;
        ++valid_cores;
        min_eff = std::min(min_eff, c.efficiency_class);
        max_eff = std::max(max_eff, c.efficiency_class);
        out.total_logical += c.logical_threads;
        ++out.physical_cores;
    }
    if (valid_cores == 0) return out;

    out.is_hybrid = (max_eff > min_eff);
    for (const CpuCoreDesc& c : cores) {
        if (c.logical_threads <= 0) continue;
        if (!out.is_hybrid || c.efficiency_class == max_eff) {
            ++out.p_cores;
            out.p_threads += c.logical_threads;
        } else {
            ++out.e_cores;
            out.e_threads += c.logical_threads;
        }
    }
    return out;
}

inline int recommend_poly_threads(const CpuTopologySummary& topo, bool quota_set = false, int quota_cpus = 0) {
    if (quota_set && quota_cpus > 0) return quota_cpus;
    if (topo.total_logical <= 0) return 1;

    const int base_70 = std::max(1, (topo.total_logical * 7 + 5) / 10);
    if (!topo.is_hybrid) return base_70;

    if (topo.e_cores > topo.p_cores) {
        const int hybrid_cap = std::max(1, topo.p_cores - 1 + topo.e_cores / 2);
        return std::min(base_70, hybrid_cap);
    }
    return std::min(base_70, std::max(topo.p_cores, topo.p_threads));
}

inline int recommend_linux_default_threads(int usable_cpus, bool quota_set, int single_node_cpus, bool stay_near) {
    const int n = std::max(1, usable_cpus);
    if (!stay_near || single_node_cpus <= 0 || single_node_cpus >= n) {
        return quota_set ? n : std::max(1, (n * 7 + 5) / 10);
    }
    if (quota_set) return std::min(n, single_node_cpus);
    return std::max(1, (single_node_cpus * 7 + 5) / 10);
}

inline bool parse_linux_id_list(const char* text, int max_id, size_t max_range, size_t max_total, bool strict,
                                std::vector<int>& out) {
    out.clear();
    if (!text) return false;

    auto parse_nonneg = [max_id](const char* s, const char* e, int& value) -> bool {
        if (s >= e) return false;
        long long v = 0;
        for (const char* p = s; p < e; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
            v = v * 10 + (*p - '0');
            if (v >= max_id) return false;
        }
        value = static_cast<int>(v);
        return true;
    };

    const char* p = text;
    if (strict) {
        while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p == '\0') return false;
    }

    while (true) {
        const char* tok_start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char* tok_end = p;
        const bool has_comma = (*p == ',');
        if (has_comma) ++p;

        while (tok_start < tok_end && std::isspace(static_cast<unsigned char>(*tok_start))) ++tok_start;
        while (tok_end > tok_start && std::isspace(static_cast<unsigned char>(*(tok_end - 1)))) --tok_end;
        if (tok_start == tok_end) {
            if (strict) {
                out.clear();
                return false;
            }
            if (!has_comma) break;
            continue;
        }

        const char* dash = nullptr;
        for (const char* q = tok_start; q < tok_end; ++q) {
            if (*q == '-') {
                dash = q;
                break;
            }
        }

        if (!dash) {
            int id = 0;
            if (parse_nonneg(tok_start, tok_end, id) && out.size() < max_total) {
                out.push_back(id);
            } else if (strict) {
                out.clear();
                return false;
            }
        } else {
            int a = 0;
            int b = 0;
            if (parse_nonneg(tok_start, dash, a) && parse_nonneg(dash + 1, tok_end, b) && a <= b &&
                static_cast<size_t>(b - a) < max_range &&
                (!strict || out.size() + static_cast<size_t>(b - a + 1) <= max_total)) {
                for (int id = a; id <= b && out.size() < max_total; ++id) {
                    out.push_back(id);
                }
            } else if (strict) {
                out.clear();
                return false;
            }
        }

        if (!has_comma) break;
    }
    return !out.empty();
}

inline std::vector<int> parse_linux_cpulist(const char* text) {
    std::vector<int> out;
    constexpr int kMaxCpuId = 1048576;
    constexpr size_t kMaxRangeLen = 65536;
    constexpr size_t kMaxTotalCpus = 65536;
    (void) parse_linux_id_list(text, kMaxCpuId, kMaxRangeLen, kMaxTotalCpus, /*strict=*/false, out);
    return out;
}

enum class LinuxNumaReason : int { kNone = 0, kPageCache = 1, kGpuNode = 2 };

struct LinuxNumaInput {
    bool stay_near = true;
    bool numa_card_off = false;
    int threads = 1;
    bool prefer_gpu_node = false;
    std::vector<long long> page_node_pages;
    std::vector<int> gpu_nodes;
    std::vector<std::vector<int>> node_allowed_cpus;
    bool mems_known = false;
    std::vector<int> mems_allowed;
};

struct LinuxNumaDecision {
    int node = -1;
    LinuxNumaReason reason = LinuxNumaReason::kNone;
    double page_share = 0.0;
};

inline bool is_explicit_pin_workers(const char* pin_workers) {
    if (!pin_workers || *pin_workers == '\0') return false;
    return std::strcmp(pin_workers, "off") != 0 && std::strcmp(pin_workers, "auto") != 0;
}

inline bool is_numa_card_switch_off(const char* env) {
    if (!env) return false;
    const char* start = env;
    while (*start != '\0' && std::isspace(static_cast<unsigned char>(*start))) ++start;
    const char* end = start + std::strlen(start);
    while (end > start && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
    if (start == end) return false;
    std::string s;
    s.reserve(static_cast<size_t>(end - start));
    for (const char* p = start; p < end; ++p) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return s == "0" || s == "off" || s == "false" || s == "no";
}

inline std::string normalize_pci_sysfs_bdf(const char* bus_id) {
    if (!bus_id) return {};
    const char* start = bus_id;
    while (*start != '\0' && std::isspace(static_cast<unsigned char>(*start))) ++start;
    const char* end = start + std::strlen(start);
    while (end > start && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
    if (start == end) return {};

    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };

    const char* c1 = nullptr;
    for (const char* p = start; p < end; ++p) {
        if (*p == ':') {
            c1 = p;
            break;
        }
    }
    if (!c1) return {};
    const char* c2 = nullptr;
    for (const char* p = c1 + 1; p < end; ++p) {
        if (*p == ':') {
            c2 = p;
            break;
        }
    }
    if (!c2) return {};
    const char* dot = nullptr;
    for (const char* p = c2 + 1; p < end; ++p) {
        if (*p == '.') {
            dot = p;
            break;
        }
    }
    if (!dot) return {};

    const size_t dom_len = static_cast<size_t>(c1 - start);
    const size_t bus_len = static_cast<size_t>(c2 - (c1 + 1));
    const size_t dev_len = static_cast<size_t>(dot - (c2 + 1));
    const size_t fn_len = static_cast<size_t>(end - (dot + 1));
    if (dom_len == 0 || dom_len > 8 || bus_len != 2 || dev_len != 2 || fn_len != 1) return {};

    std::string dom;
    dom.reserve(std::max<size_t>(4, dom_len));
    for (const char* p = start; p < c1; ++p) {
        if (hex_val(*p) < 0) return {};
        dom.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    while (dom.size() > 4 && dom.front() == '0') dom.erase(dom.begin());
    if (dom.size() < 4) dom.insert(dom.begin(), 4 - dom.size(), '0');

    const int b0 = hex_val(c1[1]);
    const int b1 = hex_val(c1[2]);
    const int d0 = hex_val(c2[1]);
    const int d1 = hex_val(c2[2]);
    const int fn = hex_val(dot[1]);
    if (b0 < 0 || b1 < 0 || d0 < 0 || d1 < 0 || fn < 0) return {};
    const int dev_val = (d0 << 4) | d1;
    if (dev_val > 0x1f || fn > 7) return {};

    std::string out;
    out.reserve(dom.size() + 8);
    out += dom;
    out.push_back(':');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c1[1]))));
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c1[2]))));
    out.push_back(':');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c2[1]))));
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c2[2]))));
    out.push_back('.');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(dot[1]))));
    return out;
}

inline int parse_linux_numa_node(const char* text) {
    if (!text) return -1;
    const char* p = text;
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0') return -1;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    } else if (*p == '+') {
        ++p;
    }
    if (!std::isdigit(static_cast<unsigned char>(*p))) return -1;
    long long v = 0;
    while (std::isdigit(static_cast<unsigned char>(*p))) {
        if (v < 4096) v = v * 10 + (*p - '0');
        ++p;
    }
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p != '\0') return -1;
    if (neg || v < 0 || v >= 4096) return -1;
    return static_cast<int>(v);
}

inline bool parse_proc_status_mems_allowed(const char* status_text, std::vector<int>& out) {
    out.clear();
    if (!status_text) return false;
    constexpr const char kKey[] = "Mems_allowed_list:";
    constexpr size_t kKeyLen = sizeof(kKey) - 1;
    const char* p = status_text;
    while (*p != '\0') {
        const char* line_start = p;
        while (*p != '\0' && *p != '\n') ++p;
        const char* line_end = p;
        if (*p == '\n') ++p;
        const size_t line_len = static_cast<size_t>(line_end - line_start);
        if (line_len >= kKeyLen && std::strncmp(line_start, kKey, kKeyLen) == 0) {
            const std::string val(line_start + kKeyLen, line_end);
            return parse_linux_id_list(val.c_str(), 4096, 4096, 4096, /*strict=*/true, out);
        }
    }
    return false;
}

inline LinuxNumaDecision decide_linux_numa_node(const LinuxNumaInput& in) {
    if (!in.stay_near) return {};

    size_t active_nodes = 0;
    for (const auto& cpus : in.node_allowed_cpus) {
        if (!cpus.empty()) ++active_nodes;
    }
    if (in.node_allowed_cpus.size() < 2 || active_nodes < 2) return {};

    long long all = 0;
    int best_page_node = -1;
    long long best_pages = 0;
    for (size_t i = 0; i < in.page_node_pages.size(); ++i) {
        const long long pages = in.page_node_pages[i];
        if (pages <= 0) continue;
        if (all > std::numeric_limits<long long>::max() - pages) {
            all = std::numeric_limits<long long>::max();
        } else {
            all += pages;
        }
        if (pages > best_pages) {
            best_pages = pages;
            best_page_node = static_cast<int>(i);
        }
    }
    const double page_share = (all > 0 && best_page_node >= 0) ? (double) best_pages / (double) all : 0.0;

    const int min_threads = std::max(1, in.threads);
    const auto node_eligible = [&](int n) -> bool {
        if (n < 0 || static_cast<size_t>(n) >= in.node_allowed_cpus.size()) return false;
        if (static_cast<int>(in.node_allowed_cpus[static_cast<size_t>(n)].size()) < min_threads) return false;
        if (in.mems_known) {
            return std::find(in.mems_allowed.begin(), in.mems_allowed.end(), n) != in.mems_allowed.end();
        }
        return true;
    };

    const auto common_gpu_node = [&]() -> int {
        if (in.numa_card_off || in.gpu_nodes.empty()) return -1;
        const int g = in.gpu_nodes[0];
        if (g < 0) return -1;
        for (int x : in.gpu_nodes) {
            if (x < 0 || x != g) return -1;
        }
        return g;
    };

    if (!in.prefer_gpu_node) {
        if (all > 0 && page_share >= 0.6) {
            if (node_eligible(best_page_node)) {
                return {best_page_node, LinuxNumaReason::kPageCache, page_share};
            }
            return {-1, LinuxNumaReason::kNone, page_share};
        }
        const int g = common_gpu_node();
        if (node_eligible(g)) {
            return {g, LinuxNumaReason::kGpuNode, page_share};
        }
        return {-1, LinuxNumaReason::kNone, page_share};
    }

    const int g = common_gpu_node();
    if (node_eligible(g)) {
        return {g, LinuxNumaReason::kGpuNode, 0.0};
    }
    if (all > 0 && page_share >= 0.6 && node_eligible(best_page_node)) {
        return {best_page_node, LinuxNumaReason::kPageCache, page_share};
    }
    return {-1, LinuxNumaReason::kNone, page_share};
}

#if defined(_WIN32)
inline CpuTopologySummary parse_win32_processor_info_ex(const void* buf, size_t bytes,
                                                        uint64_t single_group_affinity_mask = 0) {
    if (!buf || bytes < sizeof(DWORD) * 2) return {};
    const auto* raw = static_cast<const uint8_t*>(buf);
    std::vector<CpuCoreDesc> cores;
    const size_t proc_off = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    const size_t min_core_rec = proc_off + offsetof(PROCESSOR_RELATIONSHIP, GroupMask);

    for (size_t off = 0; off + sizeof(DWORD) * 2 <= bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(raw + off);
        if (info->Size < sizeof(DWORD) * 2 || off + info->Size > bytes) break;
        if (info->Relationship == RelationProcessorCore && info->Size >= min_core_rec) {
            const WORD group_count = info->Processor.GroupCount;
            const size_t needed = min_core_rec + (size_t) group_count * sizeof(GROUP_AFFINITY);
            if (group_count > 0 && needed <= info->Size) {
                int logical = 0;
                for (WORD g = 0; g < group_count; ++g) {
                    uint64_t mask = (uint64_t) info->Processor.GroupMask[g].Mask;
                    if (group_count == 1 && info->Processor.GroupMask[g].Group == 0 && single_group_affinity_mask != 0) {
                        mask &= single_group_affinity_mask;
                    }
                    logical += std::popcount(mask);
                }
                if (logical > 0) {
                    const bool smt = (info->Processor.Flags & LTP_PC_SMT) != 0 || logical > 1;
                    cores.push_back(CpuCoreDesc{info->Processor.EfficiencyClass, logical, smt});
                }
            }
        }
        off += info->Size;
    }
    return summarize_cpu_topology(cores);
}

inline CpuTopologySummary detect_win32_cpu_topology() {
    DWORD needed = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &needed) &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER && needed > 0) {
        std::vector<uint8_t> buf(needed);
        auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, ptr, &needed)) {
            uint64_t aff_mask = 0;
            if (GetActiveProcessorGroupCount() == 1) {
                DWORD_PTR proc_mask = 0, sys_mask = 0;
                if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0) {
                    aff_mask = (uint64_t) proc_mask;
                }
            }
            const CpuTopologySummary topo = parse_win32_processor_info_ex(buf.data(), (size_t) needed, aff_mask);
            if (topo.total_logical > 0) return topo;
        }
    }
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    return summarize_cpu_topology({CpuCoreDesc{0, hw, false}});
}

inline void lower_background_thread_priority() {
    // Use THREAD_PRIORITY_BELOW_NORMAL (not EcoQoS EXECUTION_SPEED) so OS/server control threads preempt cleanly
    // while keeping active P-core turbo clocks intact.
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
}
#else
inline void lower_background_thread_priority() {}
#endif

}  // namespace strata::poly
