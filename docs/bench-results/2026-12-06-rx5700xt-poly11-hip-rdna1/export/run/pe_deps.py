"""Windows "ldd": list each PE file's imported DLLs and report the ones that cannot be found.
Search order checked: the importing file's folder, the engine's lib_dirs (args), System32, then PATH.
API-set names (api-ms-*, ext-ms-*) are resolved by the OS loader and counted as present.
Usage: python -I pe_deps.py ENGINE_DIR [LIB_DIR ...]"""
import os
import struct
import sys
from pathlib import Path


def imports(path: Path) -> list[str]:
    b = path.read_bytes()
    if b[:2] != b"MZ":
        return []
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        return []
    nsec = struct.unpack_from("<H", b, pe + 6)[0]
    optsz = struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", b, opt)[0]
    dd = opt + (112 if magic == 0x20B else 96)
    secs = []
    for i in range(nsec):
        s = opt + optsz + 40 * i
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", b, s + 8)
        secs.append((va, max(vsz, rsz), rptr))

    def off(rva):
        for va, sz, rp in secs:
            if va <= rva < va + sz:
                return rva - va + rp
        return None

    names = []
    for idx in (1, 13):                       # import table, delay-load import table
        rva, size = struct.unpack_from("<II", b, dd + 8 * idx)
        if not rva:
            continue
        p = off(rva)
        step = 20 if idx == 1 else 32
        name_field = 12 if idx == 1 else 4
        while p is not None and p + step <= len(b):
            nrva = struct.unpack_from("<I", b, p + name_field)[0]
            if nrva == 0:
                break
            o = off(nrva)
            if o is None:
                break
            names.append(b[o:b.index(b"\0", o)].decode("ascii", "replace"))
            p += step
    return names


def main():
    eng = Path(sys.argv[1])
    libs = [Path(x) for x in sys.argv[2:]]
    sysdir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    path_dirs = [Path(x) for x in os.environ.get("PATH", "").split(os.pathsep) if x]
    files = [f for f in eng.rglob("*") if f.suffix.lower() in (".exe", ".dll")]
    missing = {}
    for f in files:
        for d in imports(f):
            low = d.lower()
            if low.startswith(("api-ms-", "ext-ms-")):
                continue
            cands = [f.parent, eng, *libs, sysdir, *path_dirs]
            if not any((c / d).exists() for c in cands):
                missing.setdefault(d, []).append(str(f.relative_to(eng)))
    top = imports(eng / "strata-poly.exe")
    print(f"PE files scanned: {len(files)}")
    print("strata-poly.exe imports: " + ", ".join(top))
    print(f"missing DLLs: {len(missing)}")
    for d, users in sorted(missing.items()):
        print(f"  MISSING {d} (needed by {', '.join(users[:3])}{' ...' if len(users) > 3 else ''})")


if __name__ == "__main__":
    main()
