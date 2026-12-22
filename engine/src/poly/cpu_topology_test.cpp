#include "strata/poly/cpu_topology.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

void test_synthetic_hybrid_and_uniform_topologies() {
    // 8P/16T + 12E (28 logical CPUs) -> 13 threads (matches optimal P-core sweet spot without E-core barrier lag).
    std::vector<CpuCoreDesc> h14700;
    for (int i = 0; i < 8; ++i) h14700.push_back({1, 2, true});
    for (int i = 0; i < 12; ++i) h14700.push_back({0, 1, false});
    const CpuTopologySummary s1 = summarize_cpu_topology(h14700);
    CHECK(s1.is_hybrid);
    CHECK(s1.total_logical == 28);
    CHECK(s1.p_cores == 8 && s1.p_threads == 16);
    CHECK(s1.e_cores == 12 && s1.e_threads == 12);
    CHECK(recommend_poly_threads(s1) == 13);

    // 8P/8T + 12E (20 logical CPUs, no P-SMT) -> min(14, 13) = 13.
    std::vector<CpuCoreDesc> u265;
    for (int i = 0; i < 8; ++i) u265.push_back({1, 1, false});
    for (int i = 0; i < 12; ++i) u265.push_back({0, 1, false});
    const CpuTopologySummary s2 = summarize_cpu_topology(u265);
    CHECK(s2.is_hybrid);
    CHECK(s2.total_logical == 20);
    CHECK(recommend_poly_threads(s2) == 13);

    // 8P/16T + 16E (32 logical CPUs) -> min(22, 15) = 15.
    std::vector<CpuCoreDesc> h14900;
    for (int i = 0; i < 8; ++i) h14900.push_back({1, 2, true});
    for (int i = 0; i < 16; ++i) h14900.push_back({0, 1, false});
    const CpuTopologySummary s3 = summarize_cpu_topology(h14900);
    CHECK(recommend_poly_threads(s3) == 15);

    // 8P/16T + 8E (24 logical CPUs, e_cores <= p_cores) -> min(17, 16) = 16.
    std::vector<CpuCoreDesc> h13700;
    for (int i = 0; i < 8; ++i) h13700.push_back({1, 2, true});
    for (int i = 0; i < 8; ++i) h13700.push_back({0, 1, false});
    const CpuTopologySummary s4 = summarize_cpu_topology(h13700);
    CHECK(recommend_poly_threads(s4) == 16);

    // 3-tier hybrid (P=2, E=1, LP-E=0): only max efficiency class counts as P-cores.
    std::vector<CpuCoreDesc> three_tier;
    for (int i = 0; i < 6; ++i) three_tier.push_back({2, 2, true});
    for (int i = 0; i < 8; ++i) three_tier.push_back({1, 1, false});
    for (int i = 0; i < 2; ++i) three_tier.push_back({0, 1, false});
    const CpuTopologySummary s5 = summarize_cpu_topology(three_tier);
    CHECK(s5.is_hybrid);
    CHECK(s5.p_cores == 6 && s5.p_threads == 12);
    CHECK(s5.e_cores == 10 && s5.e_threads == 10);
    CHECK(recommend_poly_threads(s5) == 10);

    // Uniform 16C/32T CPU -> !is_hybrid, 70% rule = 22.
    std::vector<CpuCoreDesc> uniform32(16, CpuCoreDesc{0, 2, true});
    const CpuTopologySummary su = summarize_cpu_topology(uniform32);
    CHECK(!su.is_hybrid);
    CHECK(su.p_cores == 16 && su.e_cores == 0);
    CHECK(recommend_poly_threads(su) == 22);

    // Quota override always wins.
    CHECK(recommend_poly_threads(s1, true, 12) == 12);
    // Empty topology falls back safely to 1.
    CHECK(recommend_poly_threads(CpuTopologySummary{}) == 1);
}

void test_linux_numa_default_threads() {
    // Single-NUMA / unknown (single_node_cpus == 0 or >= usable_cpus): preserve existing 70% / quota behavior.
    CHECK(recommend_linux_default_threads(32, false, 0, true) == 22);
    CHECK(recommend_linux_default_threads(32, false, 32, true) == 22);
    CHECK(recommend_linux_default_threads(32, true, 0, true) == 32);
    CHECK(recommend_linux_default_threads(32, true, 32, true) == 32);
    CHECK(recommend_linux_default_threads(8, false, 0, true) == 6);

    // 2-socket Xeon (208 CPUs, 104 per node).
    CHECK(recommend_linux_default_threads(208, false, 104, true) == 73);
    CHECK(recommend_linux_default_threads(208, false, 104, false) == 146);
    CHECK(recommend_linux_default_threads(24, true, 104, true) == 24);
    CHECK(recommend_linux_default_threads(160, true, 104, true) == 104);
    CHECK(recommend_linux_default_threads(160, true, 104, false) == 160);

    // 4-socket server (256 CPUs, 64 per node).
    CHECK(recommend_linux_default_threads(256, false, 64, true) == 45);

    // Edge cases.
    CHECK(recommend_linux_default_threads(0, false, 0, true) == 1);
    CHECK(recommend_linux_default_threads(-4, true, 104, true) == 1);
    CHECK(recommend_linux_default_threads(4, false, 1, true) == 1);
    CHECK(recommend_linux_default_threads(4, true, 1, true) == 1);
}

void test_parse_linux_cpulist() {
    CHECK(parse_linux_cpulist(nullptr).empty());
    CHECK(parse_linux_cpulist("").empty());
    CHECK(parse_linux_cpulist(" \n\t ").empty());

    const std::vector<int> n0 = parse_linux_cpulist("0-51,104-155\n");
    CHECK(n0.size() == 104);
    if (n0.size() == 104) {
        CHECK(n0.front() == 0 && n0[51] == 51 && n0[52] == 104 && n0.back() == 155);
    }

    const std::vector<int> n1 = parse_linux_cpulist("52-103,156-207");
    CHECK(n1.size() == 104);
    if (n1.size() == 104) {
        CHECK(n1.front() == 52 && n1[51] == 103 && n1[52] == 156 && n1.back() == 207);
    }

    const std::vector<int> mixed = parse_linux_cpulist("0,2,4-6");
    CHECK((mixed == std::vector<int>{0, 2, 4, 5, 6}));

    // Malformed / reversed / negative / empty-token inputs handled safely without crashing.
    CHECK(parse_linux_cpulist("abc").empty());
    CHECK(parse_linux_cpulist("10-5").empty());
    CHECK(parse_linux_cpulist("-1").empty());
    CHECK((parse_linux_cpulist("1,,2") == std::vector<int>{1, 2}));
    CHECK(parse_linux_cpulist("999999999999999999999").empty());
    CHECK(parse_linux_cpulist("0-1048575").empty());
}

void test_linux_numa_helpers() {
    // normalize_pci_sysfs_bdf: 8-digit/4-digit/>16-bit domains, lowercase hex, real function preserved, strict validation.
    CHECK(normalize_pci_sysfs_bdf("00000000:B8:00.0") == "0000:b8:00.0");
    CHECK(normalize_pci_sysfs_bdf("0000:3b:00.1") == "0000:3b:00.1");
    CHECK(normalize_pci_sysfs_bdf("00010000:00:00.2") == "10000:00:00.2");
    CHECK(normalize_pci_sysfs_bdf("0:AF:1F.7") == "0000:af:1f.7");
    CHECK(normalize_pci_sysfs_bdf("1a:01:02.3") == "001a:01:02.3");
    CHECK(normalize_pci_sysfs_bdf("  000012AB:3C:1F.7 \n") == "12ab:3c:1f.7");
    for (const char* bad : {
             static_cast<const char*>(nullptr),
             "",
             "   ",
             "0000:00:00",
             "0000:0:00.0",
             "0000:00:0.0",
             "0000:00:00.00",
             ":00:00.0",
             "000000000:00:00.0",
             "0000:GG:00.0",
             "000g:00:00.0",
             "0000:00:20.0",
             "0000:00:ff.0",
             "0000:00:00.8",
             "0000:00:00.a",
             "0000:00:00.0:1",
         }) {
        CHECK(normalize_pci_sysfs_bdf(bad).empty());
    }

    // is_explicit_pin_workers: empty / "off" / "auto" allow stay_near(); explicit CPU lists suppress it.
    CHECK(!is_explicit_pin_workers(nullptr));
    CHECK(!is_explicit_pin_workers(""));
    CHECK(!is_explicit_pin_workers("off"));
    CHECK(!is_explicit_pin_workers("auto"));
    CHECK(is_explicit_pin_workers("0"));
    CHECK(is_explicit_pin_workers("2,4,6-9"));
    CHECK(is_explicit_pin_workers("0-15"));

    // parse_linux_numa_node: non-negative in [0, 4096) with optional surrounding whitespace only.
    CHECK(parse_linux_numa_node("0\n") == 0);
    CHECK(parse_linux_numa_node("1") == 1);
    CHECK(parse_linux_numa_node(" 2 \n") == 2);
    CHECK(parse_linux_numa_node("4095\r\n") == 4095);
    CHECK(parse_linux_numa_node("4096") == -1);
    CHECK(parse_linux_numa_node("-1\n") == -1);
    CHECK(parse_linux_numa_node("") == -1);
    CHECK(parse_linux_numa_node(nullptr) == -1);
    CHECK(parse_linux_numa_node(" \t\n") == -1);
    CHECK(parse_linux_numa_node("abc") == -1);
    CHECK(parse_linux_numa_node("1abc") == -1);
    CHECK(parse_linux_numa_node("0 1") == -1);
    CHECK(parse_linux_numa_node("99999") == -1);
    CHECK(parse_linux_numa_node("99999999999999999999999") == -1);

    // parse_proc_status_mems_allowed: strict parsing of Mems_allowed_list.
    std::vector<int> mems = {99};
    CHECK(parse_proc_status_mems_allowed("Name:\tstrata-poly\nMems_allowed:\t00000003\nMems_allowed_list:\t0-1\n", mems));
    CHECK((mems == std::vector<int>{0, 1}));

    CHECK(parse_proc_status_mems_allowed("Mems_allowed_list:\t1\n", mems));
    CHECK((mems == std::vector<int>{1}));

    CHECK(parse_proc_status_mems_allowed("Name:\tapp\nMems_allowed_list: 0,2\r\nThreads:\t8\n", mems));
    CHECK((mems == std::vector<int>{0, 2}));

    // Missing line clears out and returns false.
    mems = {0, 1};
    CHECK(!parse_proc_status_mems_allowed("Name:\tstrata-poly\nCpus_allowed_list:\t0-207\n", mems));
    CHECK(mems.empty());

    // Prefix must match start of line.
    CHECK(!parse_proc_status_mems_allowed("OtherMems_allowed_list:\t0-1\n", mems));
    CHECK(mems.empty());

    // Malformed / hostile values return false and clear out.
    for (const char* bad : {
             "Mems_allowed_list:\t\n",
             "Mems_allowed_list:\tabc\n",
             "Mems_allowed_list:\t0,abc\n",
             "Mems_allowed_list:\t0-1-2\n",
             "Mems_allowed_list:\t5-2\n",
             "Mems_allowed_list:\t-1\n",
             "Mems_allowed_list:\t0,,1\n",
             "Mems_allowed_list:\t0,1,\n",
             "Mems_allowed_list:\t4096\n",
         }) {
        mems = {0};
        CHECK(!parse_proc_status_mems_allowed(bad, mems));
        CHECK(mems.empty());
    }
    CHECK(!parse_proc_status_mems_allowed(nullptr, mems));
    CHECK(mems.empty());

    // is_numa_card_switch_off: case-insensitive match for 0 / off / false / no.
    CHECK(!is_numa_card_switch_off(nullptr));
    CHECK(!is_numa_card_switch_off(""));
    CHECK(!is_numa_card_switch_off("   "));
    CHECK(!is_numa_card_switch_off("1"));
    CHECK(!is_numa_card_switch_off("on"));
    CHECK(!is_numa_card_switch_off("o f f"));
    CHECK(is_numa_card_switch_off("0"));
    CHECK(is_numa_card_switch_off("off"));
    CHECK(is_numa_card_switch_off("OFF"));
    CHECK(is_numa_card_switch_off("False"));
    CHECK(is_numa_card_switch_off("NO"));
    CHECK(is_numa_card_switch_off(" off "));
}

void test_decide_linux_numa_node() {
    auto make_cpus = [](int base, int count) {
        std::vector<int> v;
        v.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) v.push_back(base + i);
        return v;
    };
    auto base_two_node = [&]() {
        LinuxNumaInput in{};
        in.stay_near = true;
        in.numa_card_off = false;
        in.threads = 8;
        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 16)};
        in.mems_known = true;
        in.mems_allowed = {0, 1};
        return in;
    };
    auto approx = [](double a, double b) { return std::fabs(a - b) < 1e-9; };

    // 1. Single NUMA node -> kNone.
    {
        LinuxNumaInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16)};
        in.gpu_nodes = {0};
        in.prefer_gpu_node = true;
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == -1 && d.reason == LinuxNumaReason::kNone);
    }

    // 2. stay_near = false (--any-node or explicit --pin-workers <list>) -> kNone.
    {
        LinuxNumaInput in = base_two_node();
        in.stay_near = !is_explicit_pin_workers("2,4,6-9");
        in.gpu_nodes = {1};
        in.prefer_gpu_node = true;
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(!in.stay_near && d.node == -1 && d.reason == LinuxNumaReason::kNone);
    }

    // 3. Already constrained to 1 node (external taskset/numactl/cpuset) -> kNone (do not override).
    {
        LinuxNumaInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16), {}};
        in.gpu_nodes = {0};
        in.prefer_gpu_node = true;
        in.page_node_pages = {100, 0};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == -1 && d.reason == LinuxNumaReason::kNone);
    }

    // 4. Full-VRAM (prefer_gpu_node=true) with remote 95% page cache on node 0, GPU on node 1 -> {1, kGpuNode}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.page_node_pages = {95, 5};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 1 && d.reason == LinuxNumaReason::kGpuNode && approx(d.page_share, 0.0));
    }

    // 5. Full-VRAM with split page cache / empty page cache, GPU on node 1 -> {1, kGpuNode}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.page_node_pages = {50, 50};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == 1 && d1.reason == LinuxNumaReason::kGpuNode && approx(d1.page_share, 0.0));

        in.page_node_pages.clear();
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == 1 && d2.reason == LinuxNumaReason::kGpuNode && approx(d2.page_share, 0.0));
    }

    // 6. Partial-VRAM (prefer_gpu_node=false) with 80% page cache on node 0, GPU on node 1 -> {0, kPageCache, 0.8}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = false;
        in.page_node_pages = {80, 20};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 0 && d.reason == LinuxNumaReason::kPageCache && approx(d.page_share, 0.8));
    }

    // 7. Partial-VRAM with 57%/43% split page cache, GPU on node 1 -> {1, kGpuNode, 0.57}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = false;
        in.page_node_pages = {57, 43};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 1 && d.reason == LinuxNumaReason::kGpuNode && approx(d.page_share, 0.57));
    }

    // 8. Partial-VRAM cold start (0 pages), GPU on node 1 -> {1, kGpuNode, 0.0}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = false;
        in.page_node_pages = {};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == 1 && d1.reason == LinuxNumaReason::kGpuNode && approx(d1.page_share, 0.0));

        in.page_node_pages = {0, 0};
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == 1 && d2.reason == LinuxNumaReason::kGpuNode && approx(d2.page_share, 0.0));
    }

    // 9. Self-allocated cold buffers (prefer_gpu_node=true), GPU on node 1 -> {1, kGpuNode}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 1 && d.reason == LinuxNumaReason::kGpuNode && approx(d.page_share, 0.0));
    }

    // 10. Multi-GPU same node {0, 0} -> {0, kGpuNode}.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.gpu_nodes = {0, 0};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 0 && d.reason == LinuxNumaReason::kGpuNode);
    }

    // 11. Multi-GPU cross-NUMA {0, 1}: refuses GPU bind; still allows page-cache fallback when >= 60%.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.gpu_nodes = {0, 1};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == -1 && d1.reason == LinuxNumaReason::kNone);

        in.prefer_gpu_node = false;
        in.page_node_pages = {80, 20};
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == 0 && d2.reason == LinuxNumaReason::kPageCache && approx(d2.page_share, 0.8));

        in.prefer_gpu_node = true;
        const LinuxNumaDecision d3 = decide_linux_numa_node(in);
        CHECK(d3.node == 0 && d3.reason == LinuxNumaReason::kPageCache && approx(d3.page_share, 0.8));
    }

    // 12. Unknown GPU node {-1} or {1, -1} -> refuses GPU bind, falls back cleanly.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.gpu_nodes = {-1};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == -1 && d1.reason == LinuxNumaReason::kNone);

        in.gpu_nodes = {1, -1};
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == -1 && d2.reason == LinuxNumaReason::kNone);

        in.page_node_pages = {10, 90};
        const LinuxNumaDecision d3 = decide_linux_numa_node(in);
        CHECK(d3.node == 1 && d3.reason == LinuxNumaReason::kPageCache && approx(d3.page_share, 0.9));
    }

    // 13. STRATA_NUMA_CARD=0 (numa_card_off=true) -> skips GPU bind, still allows page-cache bind >= 60%.
    {
        LinuxNumaInput in = base_two_node();
        in.numa_card_off = true;
        in.prefer_gpu_node = true;
        in.gpu_nodes = {1};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == -1 && d1.reason == LinuxNumaReason::kNone);

        in.prefer_gpu_node = false;
        in.page_node_pages = {75, 25};
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == 0 && d2.reason == LinuxNumaReason::kPageCache && approx(d2.page_share, 0.75));
    }

    // 14. Mems_allowed_list enforced consistently for BOTH kGpuNode and kPageCache.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = true;
        in.gpu_nodes = {1};
        in.mems_known = true;
        in.mems_allowed = {0};
        const LinuxNumaDecision d1 = decide_linux_numa_node(in);
        CHECK(d1.node == -1 && d1.reason == LinuxNumaReason::kNone);

        // Even with 90% page cache on disallowed node 1, MUST NOT bypass mems_allowed via kPageCache.
        in.page_node_pages = {10, 90};
        const LinuxNumaDecision d2 = decide_linux_numa_node(in);
        CHECK(d2.node == -1 && d2.reason == LinuxNumaReason::kNone && approx(d2.page_share, 0.9));

        // !prefer_gpu_node with 90% page cache on disallowed node 1 and GPU on allowed node 0 -> kNone
        // (neither bypass mems_allowed nor pin CPU threads onto remote GPU node).
        in.prefer_gpu_node = false;
        in.gpu_nodes = {0};
        const LinuxNumaDecision d3 = decide_linux_numa_node(in);
        CHECK(d3.node == -1 && d3.reason == LinuxNumaReason::kNone && approx(d3.page_share, 0.9));

        // When mems_known is false (unavailable), GPU bind is still permitted.
        in.prefer_gpu_node = true;
        in.gpu_nodes = {1};
        in.mems_known = false;
        const LinuxNumaDecision d4 = decide_linux_numa_node(in);
        CHECK(d4.node == 1 && d4.reason == LinuxNumaReason::kGpuNode);
    }

    // 15. Insufficient CPUs on GPU node -> refuses GPU bind.
    {
        LinuxNumaInput in = base_two_node();
        in.threads = 8;
        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 4)};
        in.prefer_gpu_node = true;
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == -1 && d.reason == LinuxNumaReason::kNone);
    }

    // 15b. !prefer_gpu_node with hot >= 60% page cache on ineligible node (16 CPUs < 22 threads)
    // and eligible remote GPU node (32 CPUs) -> MUST return kNone, NOT remote GPU node!
    {
        LinuxNumaInput in = base_two_node();
        in.threads = 22;
        in.node_allowed_cpus = {make_cpus(0, 16), make_cpus(16, 32)};
        in.prefer_gpu_node = false;
        in.page_node_pages = {95, 5};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == -1 && d.reason == LinuxNumaReason::kNone && approx(d.page_share, 0.95));
    }

    // 16. Sparse NUMA node IDs (node 0 and node 2 populated, node 1 empty) -> picks node 2 properly.
    {
        LinuxNumaInput in = base_two_node();
        in.node_allowed_cpus = {make_cpus(0, 16), {}, make_cpus(16, 16)};
        in.mems_known = true;
        in.mems_allowed = {0, 2};
        in.prefer_gpu_node = true;
        in.gpu_nodes = {2};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 2 && d.reason == LinuxNumaReason::kGpuNode);
    }

    // Extra edge case: negative page counts ignored and huge counts do not overflow.
    {
        LinuxNumaInput in = base_two_node();
        in.prefer_gpu_node = false;
        in.page_node_pages = {-100, std::numeric_limits<long long>::max() / 2 + 10,
                              std::numeric_limits<long long>::max() / 2 + 10};
        in.gpu_nodes = {1};
        const LinuxNumaDecision d = decide_linux_numa_node(in);
        CHECK(d.node == 1 && d.reason == LinuxNumaReason::kGpuNode);
    }
}

#if defined(_WIN32)
void append_core_record(std::vector<uint8_t>& buf, uint8_t eff_class, uint8_t flags,
                        const std::vector<std::pair<WORD, KAFFINITY>>& groups) {
    const size_t proc_off = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    const size_t gm_off = proc_off + offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
    const size_t rec_size = gm_off + groups.size() * sizeof(GROUP_AFFINITY);
    const size_t base = buf.size();
    buf.resize(base + rec_size, 0);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + base);
    info->Relationship = RelationProcessorCore;
    info->Size = (DWORD) rec_size;
    info->Processor.Flags = flags;
    info->Processor.EfficiencyClass = eff_class;
    info->Processor.GroupCount = (WORD) groups.size();
    for (size_t i = 0; i < groups.size(); ++i) {
        info->Processor.GroupMask[i].Group = groups[i].first;
        info->Processor.GroupMask[i].Mask = groups[i].second;
    }
}

void test_win32_parser_and_priority() {
    std::vector<uint8_t> buf;
    for (int i = 0; i < 8; ++i) {
        const KAFFINITY mask = (KAFFINITY) (0x3ULL << (i * 2));
        append_core_record(buf, 1, LTP_PC_SMT, {{0, mask}});
    }
    for (int i = 0; i < 12; ++i) {
        const KAFFINITY mask = (KAFFINITY) (1ULL << (16 + i));
        append_core_record(buf, 0, 0, {{0, mask}});
    }
    const CpuTopologySummary parsed = parse_win32_processor_info_ex(buf.data(), buf.size(), 0);
    CHECK(parsed.is_hybrid && parsed.total_logical == 28);
    CHECK(parsed.p_cores == 8 && parsed.p_threads == 16);
    CHECK(parsed.e_cores == 12 && parsed.e_threads == 12);
    CHECK(recommend_poly_threads(parsed) == 13);

    // Single-group process affinity mask restricting to first 8 P-core CPUs (bits 0..15).
    const CpuTopologySummary clamped = parse_win32_processor_info_ex(buf.data(), buf.size(), 0xFFFFULL);
    CHECK(!clamped.is_hybrid);
    CHECK(clamped.total_logical == 16 && clamped.p_cores == 8);

    // Malformed / truncated buffers must not crash or over-read.
    uint8_t zero_size[16] = {};
    CHECK(parse_win32_processor_info_ex(zero_size, sizeof(zero_size)).total_logical == 0);
    CHECK(parse_win32_processor_info_ex(buf.data(), 4).total_logical == 0);

    // Live Windows topology check.
    const CpuTopologySummary live = detect_win32_cpu_topology();
    CHECK(live.total_logical >= 1);
    CHECK(live.p_cores >= 1);
    CHECK(recommend_poly_threads(live) >= 1 && recommend_poly_threads(live) <= live.total_logical);

    // Verify lower_background_thread_priority() sets THREAD_PRIORITY_BELOW_NORMAL on worker thread.
    int got_prio = THREAD_PRIORITY_ERROR_RETURN;
    std::thread th([&] {
        lower_background_thread_priority();
        got_prio = GetThreadPriority(GetCurrentThread());
    });
    th.join();
    CHECK(got_prio == THREAD_PRIORITY_BELOW_NORMAL);
}
#endif

}  // namespace

int main() {
    test_synthetic_hybrid_and_uniform_topologies();
    test_linux_numa_default_threads();
    test_parse_linux_cpulist();
    test_linux_numa_helpers();
    test_decide_linux_numa_node();
#if defined(_WIN32)
    test_win32_parser_and_priority();
#endif
    if (failed) {
        std::fprintf(stderr, "poly_cpu_topology_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_cpu_topology_test: ok\n");
    return 0;
}
