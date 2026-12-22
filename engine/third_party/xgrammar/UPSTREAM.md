# third_party/xgrammar: frozen C++17 core of XGrammar for strata-poly constrained decoding

- Upstream: https://github.com/mlc-ai/xgrammar
- Tag / Commit: `v0.2.9` (`8f9a1279fdbed47739bd75b4099d1d059a1ce3e0`)
- License: Apache-2.0 (`LICENSE`, `NOTICE`)
- Bundled header-only dependencies (from XGrammar's `3rdparty/`):
  - `3rdparty/dlpack/include/dlpack/dlpack.h` (`bbd2f4d32427e548797929af08cfe2a9cbb3cf12`, Apache-2.0)
  - `3rdparty/picojson/picojson.h` (BSD-2-Clause, from `mlc-ai/xgrammar` `v0.2.9`)

## Trimmed content

To keep the repository compact and offline-buildable across CUDA, HIP, SYCL, Metal, and Windows MSVC
without Python or test dependencies, the following upstream directories are omitted:
`python/`, `cpp/tvm_ffi/`, `tests/`, `docs/`, `examples/`, `web/`, `site/`, `3rdparty/googletest/`,
and `3rdparty/cpptrace/`.

`CMakeLists.txt` is replaced with a minimal static-library definition (`strata_poly_xgrammar`, C++17,
`XGRAMMAR_ENABLE_CPPTRACE=0`, `XGRAMMAR_ENABLE_INTERNAL_CHECK=0`).
