poly.12 package check on a physical RX 6700 XT (gfx1031), Linux, container with ROCm from the package (upstream did not run poly.12's HIP packages on real hardware).
- source.txt: tag v0.2.20-poly.12, commit (shallow checkout; setup.py and tools from it).
- asset-sha256.txt: the downloaded rdna2 tarball's sha256 equals the GitHub release asset digest.
- setup-console-*.txt: setup.py says '[!] could not get a SHA-256 for strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz from GitHub (offline, rate limited, or not a
  release URL), so it was NOT verified.' That is because setup was pointed at the local, already verified copy (STRATA_POLY_PREBUILT_URL=<poly12-dir>/pkg), which is a
  folder, not a release URL (as in #505). engine-vs-asset.txt shows the installed engine-poly/ is file-for-file identical to the verified tarball (462 files).
- package-check.txt: BUILD.json, strata-poly --help exit 2 (setup's poly_will_not_start() accepts 0 or 2; that function covers the CUDA tarball, so the same check was
  run by hand for HIP), 0 missing libraries (ldd), glibc, no strata-vision (BUILD.json vision none).
- card-check.txt: first load on the card: /health, the engine's load lines, a short chat at temperature 0 (answer 'ready'), error scan of the engine log (empty).
  Its last line ('vision:') is empty only because the check's grep expected no space after the colon; BUILD.json says "vision": "none".
- model-sha256.txt: sha256 of the model files used by both versions, equal to setup's pinned hashes (.done).
- setup-diff-poly11-poly12.txt: diff of the two setup.py files (no argument or default changes for these configs).
