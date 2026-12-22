#!/usr/bin/env bash
# Pre-upload Linux x64 CUDA 13 artifact verification for PolyStrata releases.
#
# Checks:
#   1. strata-poly and strata-vision exist and are executable x86-64 ELF binaries.
#   2. cuobjdump --list-elf confirms all 5 required CUDA SM targets (75, 80, 86, 89, 120).
#   3. readelf -V confirms max GLIBC <= 2.34 and max GLIBCXX <= 3.4.30 (Ubuntu 22.04 / GCC 12).
#   4. readelf -d confirms DT_NEEDED stays within the expected OS + CUDA 13 allowlist, and ldd
#      confirms no unexpected unresolved libraries (runtime-supplied CUDA 13 / driver libs allowed).
#   5. BUILD.json matches terminal/setup.py's get_poly_prebuilt() contract (source, version,
#      archs=[75,80,86,89,120], cuda, optional toolkit=13, src, vision, vision_src, platform,
#      commit, polystrata).
#   6. Optional RUN_SMOKE=1 runs `strata-poly --help` (exit 0 or 2) and `strata-vision --version`
#      (exit 0) using LD_LIBRARY_PATH (prepending /usr/local/cuda/lib64 if present, plus a temporary
#      libcuda.so.1 -> CUDA_STUB_LIB symlink in GPU-less build containers where libcuda.so.1 is absent).
#   7. Optional archive path verifies tar members (required BUILD.json, strata-poly, strata-vision;
#      optional profiles/*.prof) and writes <archive>.sha256.
#   8. Optional --emit-attestation <path> writes a machine-readable polystrata.g0-attestation/v1
#      JSON sidecar, and --verify-attestation <path> validates an existing sidecar against measured
#      binary, BUILD.json, and archive facts.
#
# Usage:
#   bash tools/packaging/verify_poly_linux_artifact.sh [options] <stage-dir> [archive-path]
#
# Options:
#   --emit-attestation <path>    Write polystrata.g0-attestation/v1 JSON (requires archive-path)
#   --verify-attestation <path>  Validate existing polystrata.g0-attestation/v1 JSON (requires archive-path)
#   -h, --help                   Show this usage message

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: verify_poly_linux_artifact.sh [options] <stage-dir> [archive-path]

Options:
  --emit-attestation <path>    Emit polystrata.g0-attestation/v1 JSON sidecar (requires archive-path)
  --verify-attestation <path>  Verify polystrata.g0-attestation/v1 JSON sidecar (requires archive-path)
  -h, --help                   Show this help message

Environment overrides:
  MAX_GLIBC           Maximum allowed GLIBC symbol version (default: 2.34)
  MAX_GLIBCXX         Maximum allowed GLIBCXX symbol version (default: 3.4.30)
  RUN_SMOKE           Set to 1 to run strata-poly --help and strata-vision --version (default: 0)
  CUDA_STUB_LIB       Path to stub libcuda.so used during RUN_SMOKE=1 when host libcuda.so.1 is absent
                      (default: /usr/local/cuda/lib64/stubs/libcuda.so; set empty to disable)
  EXPECTED_SRC        Require BUILD.json src to match this 16-hex hash
  EXPECTED_VISION_SRC Require BUILD.json vision_src to match this 16-hex hash
  EXPECTED_TAG        Require BUILD.json polystrata tag to match this value
  REQUIRE_TOOLKIT     Set to 1 to require BUILD.json toolkit == 13 (default: 0; invalid values always fail)
  ATTESTATION_OUT     Same as --emit-attestation <path>
  ATTESTATION_VERIFY  Same as --verify-attestation <path>
  CUOBJDUMP           Override path to cuobjdump binary
  READELF             Override path to readelf binary
  LDD                 Override path to ldd binary
  PYTHON3             Override path to python3 binary
EOF
}

ATTESTATION_OUT="${ATTESTATION_OUT:-}"
ATTESTATION_VERIFY="${ATTESTATION_VERIFY:-}"
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --emit-attestation)
      [[ $# -ge 2 ]] || { printf 'FAIL: --emit-attestation requires a path\n' >&2; exit 2; }
      ATTESTATION_OUT="$2"
      shift 2
      ;;
    --emit-attestation=*)
      ATTESTATION_OUT="${1#*=}"
      shift
      ;;
    --verify-attestation)
      [[ $# -ge 2 ]] || { printf 'FAIL: --verify-attestation requires a path\n' >&2; exit 2; }
      ATTESTATION_VERIFY="$2"
      shift 2
      ;;
    --verify-attestation=*)
      ATTESTATION_VERIFY="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POSITIONAL+=("$1")
        shift
      done
      ;;
    -*)
      printf 'FAIL: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -lt 1 || ${#POSITIONAL[@]} -gt 2 ]]; then
  usage >&2
  exit 2
fi

STAGE_DIR="${POSITIONAL[0]}"
ARCHIVE_PATH="${POSITIONAL[1]:-}"
MAX_GLIBC="${MAX_GLIBC:-2.34}"
MAX_GLIBCXX="${MAX_GLIBCXX:-3.4.30}"
RUN_SMOKE="${RUN_SMOKE:-0}"
CUDA_STUB_LIB="${CUDA_STUB_LIB-/usr/local/cuda/lib64/stubs/libcuda.so}"
EXPECTED_SRC="${EXPECTED_SRC:-}"
EXPECTED_VISION_SRC="${EXPECTED_VISION_SRC:-}"
EXPECTED_TAG="${EXPECTED_TAG:-}"
REQUIRE_TOOLKIT="${REQUIRE_TOOLKIT:-0}"
CUOBJDUMP="${CUOBJDUMP:-$(command -v cuobjdump || true)}"
READELF="${READELF:-$(command -v readelf || true)}"
LDD="${LDD:-$(command -v ldd || true)}"
PYTHON3="${PYTHON3:-$(command -v python3 || true)}"

REQUIRED_ARCHS=(sm_75 sm_80 sm_86 sm_89 sm_120)
REQUIRED_BINS=(strata-poly strata-vision)
ALLOWED_NEEDED_RE='^(libcublas\.so\.13|libcublasLt\.so\.13|libcudart\.so\.13|libcuda\.so\.1|libstdc\+\+\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libc\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-x86-64\.so\.2)$'
RUNTIME_CUDA_LIBS_RE='lib(cuda\.so\.1|cudart\.so\.13|cublas\.so\.13|cublasLt\.so\.13)'

if [[ -z "${CUOBJDUMP}" || ! -x "${CUOBJDUMP}" ]]; then
  printf 'FAIL: cuobjdump not found (add CUDA bin to PATH or set CUOBJDUMP)\n' >&2
  exit 1
fi
if [[ -z "${READELF}" || ! -x "${READELF}" ]]; then
  printf 'FAIL: readelf not found (install binutils or set READELF)\n' >&2
  exit 1
fi
if [[ -z "${LDD}" || ! -x "${LDD}" ]]; then
  printf 'FAIL: ldd not found (set LDD)\n' >&2
  exit 1
fi
if [[ -z "${PYTHON3}" || ! -x "${PYTHON3}" ]]; then
  printf 'FAIL: python3 not found (set PYTHON3)\n' >&2
  exit 1
fi
if [[ ( -n "${ATTESTATION_OUT}" || -n "${ATTESTATION_VERIFY}" ) && -z "${ARCHIVE_PATH}" ]]; then
  printf 'FAIL: --emit-attestation and --verify-attestation require <archive-path>\n' >&2
  exit 1
fi

version_le() {
  local actual="$1"
  local limit="$2"
  [[ "$(printf '%s\n%s\n' "${actual}" "${limit}" | sort -V | tail -n 1)" == "${limit}" ]]
}

OVERALL_MAX_GLIBC="0.0"
OVERALL_MAX_GLIBCXX="0.0"
ALL_SM_ARCHES=()
ALL_PTX_ARCHES=()
ALL_NEEDED_LIBS=()

check_binary() {
  local bin_path="$1"
  if [[ ! -x "${bin_path}" ]]; then
    printf 'FAIL: missing or non-executable binary: %s\n' "${bin_path}" >&2
    exit 1
  fi
  if ! "${READELF}" -h "${bin_path}" >/dev/null 2>&1; then
    printf 'FAIL: not a valid ELF binary: %s\n' "${bin_path}" >&2
    exit 1
  fi

  local elf_list
  elf_list="$("${CUOBJDUMP}" --list-elf "${bin_path}")"
  local arch
  for arch in "${REQUIRED_ARCHS[@]}"; do
    if ! grep -qE "${arch}(a|[^0-9]|$)" <<< "${elf_list}"; then
      printf 'FAIL: %s missing CUDA architecture %s in cuobjdump --list-elf\n' "${bin_path}" "${arch}" >&2
      exit 1
    fi
  done
  local found_sm
  while IFS= read -r found_sm; do
    [[ -z "${found_sm}" ]] && continue
    ALL_SM_ARCHES+=("${found_sm}")
  done < <(grep -oE 'sm_[0-9]+a?' <<< "${elf_list}" | sort -u || true)

  local ptx_list found_ptx
  ptx_list="$("${CUOBJDUMP}" --list-ptx "${bin_path}" 2>/dev/null || true)"
  while IFS= read -r found_ptx; do
    [[ -z "${found_ptx}" ]] && continue
    ALL_PTX_ARCHES+=("${found_ptx}")
  done < <(grep -oE 'compute_[0-9]+a?' <<< "${ptx_list}" | sort -u || true)

  local ver_output
  ver_output="$("${READELF}" -V "${bin_path}")"

  local max_glibc="0.0"
  local ver
  while IFS= read -r ver; do
    [[ -z "${ver}" ]] && continue
    if ! version_le "${ver}" "${MAX_GLIBC}"; then
      printf 'FAIL: %s requires GLIBC_%s > %s\n' "${bin_path}" "${ver}" "${MAX_GLIBC}" >&2
      exit 1
    fi
    if ! version_le "${ver}" "${max_glibc}"; then
      max_glibc="${ver}"
    fi
    if ! version_le "${ver}" "${OVERALL_MAX_GLIBC}"; then
      OVERALL_MAX_GLIBC="${ver}"
    fi
  done < <(grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' <<< "${ver_output}" | sed 's/^GLIBC_//' | sort -u || true)

  local max_glibcxx="0.0"
  while IFS= read -r ver; do
    [[ -z "${ver}" ]] && continue
    if ! version_le "${ver}" "${MAX_GLIBCXX}"; then
      printf 'FAIL: %s requires GLIBCXX_%s > %s\n' "${bin_path}" "${ver}" "${MAX_GLIBCXX}" >&2
      exit 1
    fi
    if ! version_le "${ver}" "${max_glibcxx}"; then
      max_glibcxx="${ver}"
    fi
    if ! version_le "${ver}" "${OVERALL_MAX_GLIBCXX}"; then
      OVERALL_MAX_GLIBCXX="${ver}"
    fi
  done < <(grep -oE 'GLIBCXX_[0-9]+\.[0-9]+(\.[0-9]+)?' <<< "${ver_output}" | sed 's/^GLIBCXX_//' | sort -u || true)

  local dyn_output needed
  dyn_output="$("${READELF}" -d "${bin_path}")"
  while IFS= read -r needed; do
    [[ -z "${needed}" ]] && continue
    if [[ ! "${needed}" =~ ${ALLOWED_NEEDED_RE} ]]; then
      printf 'FAIL: %s imports unexpected shared library: %s\n' "${bin_path}" "${needed}" >&2
      exit 1
    fi
    ALL_NEEDED_LIBS+=("${needed}")
  done < <(sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p' <<< "${dyn_output}")

  local missing_libs
  missing_libs="$("${LDD}" "${bin_path}" | grep 'not found' | grep -Ev "${RUNTIME_CUDA_LIBS_RE}" || true)"
  if [[ -n "${missing_libs}" ]]; then
    printf 'FAIL: %s has unresolved shared library dependencies:\n%s\n' "${bin_path}" "${missing_libs}" >&2
    exit 1
  fi

  printf 'PASS: %s (archs=%s, max_glibc=%s, max_glibcxx=%s)\n' \
    "${bin_path}" "${REQUIRED_ARCHS[*]}" "${max_glibc}" "${max_glibcxx}"
}

for bin_name in "${REQUIRED_BINS[@]}"; do
  check_binary "${STAGE_DIR}/${bin_name}"
done

smoke_stub_dir=""
cleanup_smoke_stub() {
  if [[ -n "${smoke_stub_dir}" && -d "${smoke_stub_dir}" ]]; then
    rm -rf "${smoke_stub_dir}"
  fi
}
trap cleanup_smoke_stub EXIT

if [[ "${RUN_SMOKE}" == "1" ]]; then
  smoke_ld_path="${LD_LIBRARY_PATH:-}"
  if [[ -d /usr/local/cuda/lib64 ]]; then
    smoke_ld_path="/usr/local/cuda/lib64${smoke_ld_path:+:${smoke_ld_path}}"
  fi
  if [[ -n "${CUDA_STUB_LIB}" && -f "${CUDA_STUB_LIB}" ]]; then
    poly_ldd="$("${LDD}" "${STAGE_DIR}/strata-poly" || true)"
    if grep -qE 'libcuda\.so\.1[[:space:]]*=>[[:space:]]*not found' <<< "${poly_ldd}"; then
      cuda_stub_lib="${CUDA_STUB_LIB}"
      if [[ "${cuda_stub_lib}" != /* ]]; then
        cuda_stub_lib="$(cd -- "$(dirname -- "${cuda_stub_lib}")" && pwd)/$(basename -- "${cuda_stub_lib}")"
      fi
      smoke_stub_dir="$(mktemp -d "${TMPDIR:-/tmp}/polystrata-cuda-stub.XXXXXX")"
      ln -s "${cuda_stub_lib}" "${smoke_stub_dir}/libcuda.so.1"
      smoke_ld_path="${smoke_stub_dir}${smoke_ld_path:+:${smoke_ld_path}}"
    fi
  fi

  set +e
  poly_err="$(LD_LIBRARY_PATH="${smoke_ld_path}" "${STAGE_DIR}/strata-poly" --help 2>&1 >/dev/null)"
  poly_rc=$?
  set -e
  if [[ "${poly_rc}" -ne 0 && "${poly_rc}" -ne 2 ]]; then
    printf 'FAIL: strata-poly --help exited with unexpected status %s\n' "${poly_rc}" >&2
    if [[ -n "${poly_err}" ]]; then
      printf '%s\n' "${poly_err}" >&2
    fi
    exit 1
  fi

  set +e
  vision_err="$(LD_LIBRARY_PATH="${smoke_ld_path}" "${STAGE_DIR}/strata-vision" --version 2>&1 >/dev/null)"
  vision_rc=$?
  set -e
  if [[ "${vision_rc}" -ne 0 ]]; then
    printf 'FAIL: strata-vision --version exited with unexpected status %s\n' "${vision_rc}" >&2
    if [[ -n "${vision_err}" ]]; then
      printf '%s\n' "${vision_err}" >&2
    fi
    exit 1
  fi

  cleanup_smoke_stub
  smoke_stub_dir=""
  printf 'PASS: runtime smoke checks (strata-poly --help rc=%s, strata-vision --version rc=0)\n' "${poly_rc}"
fi

BUILD_JSON="${STAGE_DIR}/BUILD.json"
if [[ ! -f "${BUILD_JSON}" ]]; then
  printf 'FAIL: missing provenance metadata file %s\n' "${BUILD_JSON}" >&2
  exit 1
fi

"${PYTHON3}" - "${BUILD_JSON}" "${EXPECTED_SRC}" "${EXPECTED_VISION_SRC}" "${EXPECTED_TAG}" "${REQUIRE_TOOLKIT}" <<'PY'
import json
import re
import sys
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_src, expected_vsrc, expected_tag, require_toolkit = sys.argv[2:6]
hex16 = re.compile(r"^[0-9a-f]{16}$")

errors = []
if doc.get("source") != "release":
    errors.append(f"source must be 'release', got {doc.get('source')!r}")
if not isinstance(doc.get("version"), str) or not doc["version"].strip():
    errors.append("missing/empty version")
archs = doc.get("archs")
required_archs = {75, 80, 86, 89, 120}
if not isinstance(archs, list) or not all(isinstance(a, int) and not isinstance(a, bool) for a in archs):
    errors.append(f"archs must be a list of ints, got {archs!r}")
elif not required_archs.issubset(set(archs)):
    errors.append(f"archs missing {sorted(required_archs - set(archs))}")
cuda = doc.get("cuda")
if not isinstance(cuda, str) or not cuda.startswith("13."):
    errors.append(f"cuda must be a '13.x' string, got {cuda!r}")
if "toolkit" in doc:
    tk = doc.get("toolkit")
    if isinstance(tk, bool) or tk != 13:
        errors.append(f"toolkit must be integer 13, got {tk!r}")
elif require_toolkit == "1":
    errors.append("missing required toolkit field (expected 13)")
if doc.get("vision") != "gpu":
    errors.append(f"vision must be 'gpu', got {doc.get('vision')!r}")
if doc.get("platform") != "linux-x64":
    errors.append(f"platform must be 'linux-x64', got {doc.get('platform')!r}")
for field in ("src", "vision_src"):
    val = doc.get(field)
    if not isinstance(val, str) or not hex16.fullmatch(val):
        errors.append(f"{field} must be a 16-hex source_hash, got {val!r}")
if "engine_source_hash" in doc and doc.get("engine_source_hash") != doc.get("src"):
    errors.append(f"engine_source_hash {doc.get('engine_source_hash')!r} != src {doc.get('src')!r}")
if "vision_source_hash" in doc and doc.get("vision_source_hash") != doc.get("vision_src"):
    errors.append(f"vision_source_hash {doc.get('vision_source_hash')!r} != vision_src {doc.get('vision_src')!r}")
if not isinstance(doc.get("commit"), str) or len(doc["commit"]) < 7:
    errors.append(f"commit must be a git SHA, got {doc.get('commit')!r}")
if not isinstance(doc.get("polystrata"), str) or not doc["polystrata"].strip():
    errors.append("missing/empty polystrata release tag")
if expected_src and doc.get("src") != expected_src:
    errors.append(f"src mismatch: {doc.get('src')!r} != {expected_src!r}")
if expected_vsrc and doc.get("vision_src") != expected_vsrc:
    errors.append(f"vision_src mismatch: {doc.get('vision_src')!r} != {expected_vsrc!r}")
if expected_tag and doc.get("polystrata") != expected_tag:
    errors.append(f"polystrata tag mismatch: {doc.get('polystrata')!r} != {expected_tag!r}")

if errors:
    raise SystemExit("FAIL: BUILD.json invalid:\n  - " + "\n  - ".join(errors))
print(
    f"PASS: BUILD.json valid (polystrata={doc['polystrata']}, version={doc['version']}, "
    f"archs={doc['archs']}, src={doc['src']}, vision_src={doc['vision_src']})"
)
PY

if [[ -n "${ARCHIVE_PATH}" ]]; then
  if [[ ! -f "${ARCHIVE_PATH}" ]]; then
    printf 'FAIL: archive not found: %s\n' "${ARCHIVE_PATH}" >&2
    exit 1
  fi
  "${PYTHON3}" - "${ARCHIVE_PATH}" <<'PY'
import re
import sys
import tarfile

archive = sys.argv[1]
required = {"BUILD.json", "strata-poly", "strata-vision"}
optional_re = re.compile(r"^profiles/[A-Za-z0-9._-]+\.prof$")

members = []
with tarfile.open(archive, "r:gz") as tf:
    for m in tf.getmembers():
        name = m.name
        while name.startswith("./"):
            name = name[2:]
        if not name or name == ".":
            continue
        if name.startswith("/") or ".." in name.split("/"):
            raise SystemExit(f"FAIL: unsafe archive member path: {m.name}")
        if m.isdir():
            if name != "profiles":
                raise SystemExit(f"FAIL: unexpected archive directory member: {m.name}")
            continue
        if not m.isfile():
            raise SystemExit(f"FAIL: non-regular archive member: {m.name}")
        members.append(name)

member_set = set(members)
missing = sorted(required - member_set)
unexpected = sorted(x for x in member_set - required if not optional_re.fullmatch(x))
if missing or unexpected:
    msg = ["FAIL: archive members mismatch."]
    if missing:
        msg.append(f"  Missing: {missing}")
    if unexpected:
        msg.append(f"  Unexpected: {unexpected}")
    raise SystemExit("\n".join(msg))
PY

  archive_dir="$(dirname -- "${ARCHIVE_PATH}")"
  archive_name="$(basename -- "${ARCHIVE_PATH}")"
  if command -v sha256sum >/dev/null 2>&1; then
    (cd -- "${archive_dir}" && sha256sum "${archive_name}") > "${ARCHIVE_PATH}.sha256"
  elif command -v shasum >/dev/null 2>&1; then
    (cd -- "${archive_dir}" && shasum -a 256 "${archive_name}") > "${ARCHIVE_PATH}.sha256"
  else
    "${PYTHON3}" - "${ARCHIVE_PATH}" > "${ARCHIVE_PATH}.sha256" <<'PY'
import hashlib
import sys
from pathlib import Path

p = Path(sys.argv[1])
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(f"{h.hexdigest()}  {p.name}")
PY
  fi
  cat "${ARCHIVE_PATH}.sha256"
fi

if [[ -n "${ATTESTATION_OUT}" || -n "${ATTESTATION_VERIFY}" ]]; then
  BUNDLED_LIBS=()
  while IFS= read -r lib_file; do
    [[ -z "${lib_file}" ]] && continue
    BUNDLED_LIBS+=("$(basename -- "${lib_file}")")
  done < <(find "${STAGE_DIR}" -type f \( -name '*.so' -o -name '*.so.*' \) | sort)

  sm_joined=""
  if [[ ${#ALL_SM_ARCHES[@]} -gt 0 ]]; then
    sm_joined="$(printf '%s\n' "${ALL_SM_ARCHES[@]}")"
  fi
  ptx_joined=""
  if [[ ${#ALL_PTX_ARCHES[@]} -gt 0 ]]; then
    ptx_joined="$(printf '%s\n' "${ALL_PTX_ARCHES[@]}")"
  fi
  needed_joined=""
  if [[ ${#ALL_NEEDED_LIBS[@]} -gt 0 ]]; then
    needed_joined="$(printf '%s\n' "${ALL_NEEDED_LIBS[@]}")"
  fi
  bundled_joined=""
  if [[ ${#BUNDLED_LIBS[@]} -gt 0 ]]; then
    bundled_joined="$(printf '%s\n' "${BUNDLED_LIBS[@]}")"
  fi
  bins_joined="$(printf '%s\n' "${REQUIRED_BINS[@]}")"

  "${PYTHON3}" - \
    "${BUILD_JSON}" \
    "${ARCHIVE_PATH}" \
    "${OVERALL_MAX_GLIBC}" \
    "${OVERALL_MAX_GLIBCXX}" \
    "${sm_joined}" \
    "${ptx_joined}" \
    "${needed_joined}" \
    "${bundled_joined}" \
    "${bins_joined}" \
    "${ATTESTATION_OUT}" \
    "${ATTESTATION_VERIFY}" <<'PY'
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

(
    build_json_path,
    archive_path,
    max_glibc,
    max_glibcxx,
    sm_raw,
    ptx_raw,
    needed_raw,
    bundled_raw,
    bins_raw,
    att_out,
    att_verify,
) = sys.argv[1:12]


def arch_sort_key(tok: str) -> tuple[int, str]:
    m = re.search(r"(\d+)(a?)$", tok)
    return (int(m.group(1)), m.group(2)) if m else (0, tok)


def split_unique(raw: str, *, arch: bool = False) -> list[str]:
    vals = sorted({line.strip() for line in raw.splitlines() if line.strip()})
    return sorted(vals, key=arch_sort_key) if arch else vals


build_doc = json.loads(Path(build_json_path).read_text(encoding="utf-8"))
arc = Path(archive_path)
h = hashlib.sha256()
with arc.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
sha256_hex = h.hexdigest()
size_bytes = arc.stat().st_size

measured = {
    "schema": "polystrata.g0-attestation/v1",
    "tag": str(build_doc.get("polystrata") or ""),
    "commit": str(build_doc.get("commit") or ""),
    "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "asset": {
        "name": arc.name,
        "sha256": sha256_hex,
        "size_bytes": size_bytes,
        "platform": "linux-x64",
        "backend": "cuda",
    },
    "build_json": build_doc,
    "linux_elf": {
        "max_glibc": max_glibc,
        "max_glibcxx": max_glibcxx,
        "cuobjdump_sm_arches": split_unique(sm_raw, arch=True),
        "cuobjdump_ptx_arches": split_unique(ptx_raw, arch=True),
        "needed_libs": split_unique(needed_raw),
        "bundled_libs": split_unique(bundled_raw),
        "binaries": split_unique(bins_raw),
    },
}

if att_out:
    out_p = Path(att_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: wrote G0 attestation: {out_p}")

if att_verify:
    ver_p = Path(att_verify)
    if not ver_p.is_file():
        raise SystemExit(f"FAIL: attestation file not found: {ver_p}")
    actual = json.loads(ver_p.read_text(encoding="utf-8"))
    errs = []
    if actual.get("schema") != "polystrata.g0-attestation/v1":
        errs.append(f"schema must be 'polystrata.g0-attestation/v1', got {actual.get('schema')!r}")
    for forbidden in ("windows_pe", "macos_metal"):
        if forbidden in actual:
            errs.append(f"linux attestation must not include '{forbidden}' block")
    if actual.get("tag") != measured["tag"]:
        errs.append(f"tag mismatch: {actual.get('tag')!r} != {measured['tag']!r}")
    if actual.get("commit") != measured["commit"]:
        errs.append(f"commit mismatch: {actual.get('commit')!r} != {measured['commit']!r}")
    if not isinstance(actual.get("generated_at"), str) or not actual["generated_at"].endswith("Z"):
        errs.append(f"generated_at must be ISO-8601 UTC string, got {actual.get('generated_at')!r}")
    if actual.get("asset") != measured["asset"]:
        errs.append(f"asset mismatch: {actual.get('asset')!r} != {measured['asset']!r}")
    if actual.get("build_json") != measured["build_json"]:
        errs.append("build_json does not match staged BUILD.json")
    if actual.get("linux_elf") != measured["linux_elf"]:
        errs.append(f"linux_elf mismatch: {actual.get('linux_elf')!r} != {measured['linux_elf']!r}")
    if errs:
        raise SystemExit("FAIL: G0 attestation verification failed:\n  - " + "\n  - ".join(errs))
    print(f"PASS: verified G0 attestation: {ver_p}")
PY
fi
