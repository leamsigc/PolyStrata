// Real Metal engine + synthetic nonzero looped Inkling 2 GGUF. No model download.
#include "inkling2_bell_test.hpp"

int main() try {
    using namespace strata::poly;
    test::TempDir dir;
    const auto path = dir.path / "inkling2_nonzero_iq3s.gguf";
    test::write_synthetic_inkling2_nonzero_iq3s(path);
    for (int cached : {10, 8})
        for (int rank : {-1, 2})
            test::inkling_bell::check(path.string(), KvFmt::kFp16, cached, rank);
    std::puts("PASS Inkling2 Metal multi-row doorbell, host fallback, graph replay and cold pool");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL Inkling2 Metal: %s\n", e.what());
    return 1;
}
