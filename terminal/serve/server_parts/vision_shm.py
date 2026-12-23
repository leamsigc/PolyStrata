"""Cross-platform zero-copy shared-memory helpers for vision embeddings (SVE1) and input staging.

Python NEVER creates POSIX shared memory (avoiding macOS arm64 variadic shm_open(O_CREAT, mode) ABI traps
and multiprocessing.shared_memory resource_tracker issues). Instead, C++ (strata-vision) creates segments,
and Python opens them read-only / read-write, manages refcounted cache lifetimes, and unlinks POSIX segments
on eviction or process exit.
"""
from __future__ import annotations

import atexit
import ctypes
import itertools
import mmap
import os
import secrets
import struct
import sys
import threading
import urllib.parse
from pathlib import Path

_SEQ_LOCK = threading.Lock()
_SEQ = itertools.count(1)
_LIVE_LOCK = threading.Lock()
_LIVE_POSIX_SHM: set[str] = set()


def shm_enabled() -> bool:
    return os.environ.get("STRATA_VISION_SHM", "1") != "0"


def next_shm_name(prefix: str = "sv") -> str:
    with _SEQ_LOCK:
        seq = next(_SEQ)
    pid_x = f"{os.getpid():x}"
    seq_x = f"{seq:x}"
    rand_x = secrets.token_hex(8)
    if os.name == "nt":
        return f"Local\\{prefix}_{pid_x}_{seq_x}_{rand_x}"
    name = f"/{prefix}_{pid_x}_{seq_x}_{rand_x}"
    if len(name) > 30:
        # Keep strictly under macOS PSHMNAMLEN (31 bytes including null terminator)
        # while retaining hex PID prefix for orphan sweep and random entropy suffix.
        name = f"/{prefix}_{pid_x[-4:]}_{seq_x}_{rand_x}"
    return name[:30]


if os.name == "nt":
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _OpenFileMappingW = _k32.OpenFileMappingW
    _OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _OpenFileMappingW.restype = wintypes.HANDLE

    _MapViewOfFile = _k32.MapViewOfFile
    _MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
    _MapViewOfFile.restype = ctypes.c_void_p

    _UnmapViewOfFile = _k32.UnmapViewOfFile
    _UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _UnmapViewOfFile.restype = wintypes.BOOL

    _CloseHandle = _k32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL

    _FILE_MAP_WRITE = 0x0002
    _FILE_MAP_READ = 0x0004
else:
    def _load_posix_shm_lib():
        candidates = [None]
        if sys.platform == "darwin":
            candidates.insert(0, "libSystem.B.dylib")
        elif sys.platform.startswith("linux"):
            candidates.append("librt.so.1")
        for lib_name in candidates:
            try:
                lib = ctypes.CDLL(lib_name, use_errno=True)
                if hasattr(lib, "shm_open") and hasattr(lib, "shm_unlink"):
                    lib.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
                    lib.shm_open.restype = ctypes.c_int
                    lib.shm_unlink.argtypes = [ctypes.c_char_p]
                    lib.shm_unlink.restype = ctypes.c_int
                    return lib
            except OSError:
                continue
        return None

    _posix_lib = _load_posix_shm_lib()


def _posix_unlink(name: str) -> None:
    if os.name == "nt" or _posix_lib is None:
        return
    try:
        _posix_lib.shm_unlink(name.encode("utf-8"))
    except Exception:  # noqa: BLE001
        pass


def _cleanup_all_posix_shm() -> None:
    with _LIVE_LOCK:
        names = list(_LIVE_POSIX_SHM)
        _LIVE_POSIX_SHM.clear()
    for name in names:
        _posix_unlink(name)


atexit.register(_cleanup_all_posix_shm)


def _sweep_orphan_linux_shm() -> None:
    if not sys.platform.startswith("linux"):
        return
    shm_dir = Path("/dev/shm")
    if not shm_dir.is_dir():
        return
    try:
        entries = list(shm_dir.iterdir())
    except OSError:
        return
    for p in entries:
        fn = p.name
        if not (fn.startswith("sv_") or fn.startswith("sv_in_")):
            continue
        parts = fn.split("_")
        # sv_<pid_hex>_<seq_hex> or sv_in_<pid_hex>_<seq_hex>
        pid_part = parts[2] if fn.startswith("sv_in_") and len(parts) >= 4 else (parts[1] if len(parts) >= 3 else "")
        if not pid_part:
            continue
        try:
            pid = int(pid_part, 16)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        except PermissionError:
            pass
        except OSError:
            pass


_sweep_orphan_linux_shm()


def shm_available() -> bool:
    return os.name == "nt" or _posix_lib is not None


class VisionShmIn:
    """Reusable input staging shared-memory buffer written by Python and read by strata-vision."""

    def __init__(self, name: str, capacity: int):
        self.name = name
        self.capacity = capacity
        self._closed = False
        self._handle = None
        self._ptr = None
        self._mm = None

        if os.name == "nt":
            h = _OpenFileMappingW(_FILE_MAP_WRITE, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise OSError(f"OpenFileMappingW({name}) failed ({err})")
            try:
                p = _MapViewOfFile(h, _FILE_MAP_WRITE, 0, 0, capacity)
                if not p:
                    err = ctypes.get_last_error()
                    raise OSError(f"MapViewOfFile({name}) failed ({err})")
            except BaseException:
                _CloseHandle(h)
                raise
            self._handle = h
            self._ptr = p
        else:
            if _posix_lib is None:
                raise OSError("POSIX shm_open unavailable")
            fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDWR)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), name)
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.add(name)
            try:
                self._mm = mmap.mmap(fd, capacity, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            except BaseException:
                with _LIVE_LOCK:
                    _LIVE_POSIX_SHM.discard(name)
                _posix_unlink(name)
                raise
            finally:
                os.close(fd)

    def write(self, data: bytes) -> None:
        if self._closed:
            raise RuntimeError("VisionShmIn is closed")
        n = len(data)
        if n > self.capacity:
            raise ValueError(f"input image ({n} B) exceeds SHM capacity ({self.capacity} B)")
        if os.name == "nt":
            if n > 0:
                ctypes.memmove(self._ptr, data, n)
        else:
            if n > 0:
                self._mm[:n] = data

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if os.name == "nt":
            if self._ptr is not None:
                _UnmapViewOfFile(self._ptr)
                self._ptr = None
            if self._handle is not None:
                _CloseHandle(self._handle)
                self._handle = None
        else:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.discard(self.name)
            _posix_unlink(self.name)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


class VisionShmEntry:
    """Refcounted cached SVE1 shared-memory segment owned by Vision.cache."""

    def __init__(self, name: str, nbytes: int, key16: str, tokens: int):
        self.name = name
        self.nbytes = nbytes
        self.key16 = key16
        self.tokens = tokens
        self.meta: tuple[int, int, int] | None = None
        self.refcount = 0
        self.evicted = False
        self._closed = False
        self._lock = threading.Lock()
        self._handle = None

        if os.name == "nt":
            h = _OpenFileMappingW(_FILE_MAP_READ, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise OSError(f"OpenFileMappingW({name}) failed ({err})")
            self._handle = h
        else:
            if _posix_lib is None:
                raise OSError("POSIX shm_open unavailable")
            fd = _posix_lib.shm_open(name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), name)
            os.close(fd)
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.add(name)

    def retain(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            self.refcount += 1

    def release(self) -> None:
        should_close = False
        with self._lock:
            if self.refcount > 0:
                self.refcount -= 1
            if self.evicted and self.refcount == 0 and not self._closed:
                should_close = True
        if should_close:
            self.close()

    def mark_evicted(self) -> None:
        should_close = False
        with self._lock:
            self.evicted = True
            if self.refcount == 0 and not self._closed:
                should_close = True
        if should_close:
            self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._handle
            self._handle = None
        if os.name == "nt":
            if handle is not None:
                _CloseHandle(handle)
        else:
            with _LIVE_LOCK:
                _LIVE_POSIX_SHM.discard(self.name)
            _posix_unlink(self.name)

    def read_header(self) -> bytes:
        want = min(20, int(self.nbytes))
        if want <= 0:
            return b""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            handle = self._handle
        if os.name == "nt":
            ptr = _MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, want)
            if not ptr:
                err = ctypes.get_last_error()
                raise OSError(f"MapViewOfFile({self.name}) failed ({err})")
            try:
                return ctypes.string_at(ptr, want)
            finally:
                _UnmapViewOfFile(ptr)
        else:
            fd = _posix_lib.shm_open(self.name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), self.name)
            try:
                mm = mmap.mmap(fd, want, mmap.MAP_SHARED, mmap.PROT_READ)
            finally:
                os.close(fd)
            try:
                return mm[:want]
            finally:
                mm.close()

    def read_bytes(self) -> bytes:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"VisionShmEntry {self.name} already closed")
            handle = self._handle
        if os.name == "nt":
            ptr = _MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, self.nbytes)
            if not ptr:
                err = ctypes.get_last_error()
                raise OSError(f"MapViewOfFile({self.name}) failed ({err})")
            try:
                return ctypes.string_at(ptr, self.nbytes)
            finally:
                _UnmapViewOfFile(ptr)
        else:
            fd = _posix_lib.shm_open(self.name.encode("utf-8"), os.O_RDONLY)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), self.name)
            try:
                mm = mmap.mmap(fd, self.nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
            finally:
                os.close(fd)
            try:
                return mm[:self.nbytes]
            finally:
                mm.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


_SVE1_MAGIC = 0x31455653


def read_sve1_single_header(obj) -> tuple[int, int, int] | None:
    """Read `(n, nx, ny)` from a single-record SVE1 VisionShmEntry or `.sve` file (20-byte header only).

    Returns None for unreadable, malformed, or multi-record sliced embeddings.
    """
    try:
        if isinstance(obj, VisionShmEntry):
            if obj.meta is not None:
                return obj.meta
            total_bytes = int(obj.nbytes)
            if total_bytes < 20:
                return None
            hdr = obj.read_header()
        else:
            p = Path(obj)
            total_bytes = p.stat().st_size
            if total_bytes < 20:
                return None
            with open(p, "rb") as f:
                hdr = f.read(20)
    except (OSError, RuntimeError, ValueError):
        return None
    if len(hdr) != 20:
        return None
    magic, n, nx, ny, n_embd = struct.unpack("<5i", hdr)
    if (magic != _SVE1_MAGIC or n < 1 or nx < 1 or ny < 1 or nx * ny != n or n_embd < 1
            or 20 + n * n_embd * 4 != total_bytes):
        return None
    return (int(n), int(nx), int(ny))


class VisionMetaRef:
    """Metadata-only reference to a KV-cached image (zero embeddings transfer or GPU encoding)."""

    def __init__(self, key16: str, tokens: int, nx: int, ny: int = 0):
        self.key16 = str(key16)
        self.tokens = int(tokens)
        self.nx = int(nx)
        self.ny = int(ny) if ny > 0 else (self.tokens // self.nx if self.nx > 0 else 0)

    def segment_spec(self) -> str:
        return f"meta:{self.tokens}:{self.nx}"


class VisionShmRef:
    """Per-request retained view of one or more VisionShmEntry objects passed to GENI/BGENI."""

    def __init__(self, entries: list[VisionShmEntry]):
        self.entries: list[VisionShmEntry] = []
        self._lock = threading.Lock()
        self._released = False
        try:
            for e in entries:
                e.retain()
                self.entries.append(e)
        except BaseException:
            for e in self.entries:
                e.release()
            self.entries.clear()
            self._released = True
            raise
        self.spec = "shm:" + ",".join(f"{e.name}:{e.nbytes}" for e in self.entries)

    def __str__(self) -> str:
        return self.spec

    def __repr__(self) -> str:
        return f"VisionShmRef({self.spec!r})"

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            entries = list(self.entries)
            self.entries.clear()
        for e in entries:
            e.release()

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


class VisionMixedRef:
    """Per-request embeddings spec combining meta:<n>:<nx>, SHM segments, and/or file:<encoded_path> segments."""

    def __init__(self, items: list, temp_files: list[Path] | None = None):
        self.items = list(items)
        self.shm_entries: list[VisionShmEntry] = []
        self.temp_files: list[Path] = list(temp_files or [])
        self._lock = threading.Lock()
        self._released = False
        segs: list[str] = []
        try:
            for it in self.items:
                if isinstance(it, VisionMetaRef):
                    segs.append(it.segment_spec())
                elif isinstance(it, VisionShmEntry):
                    it.retain()
                    self.shm_entries.append(it)
                    segs.append(f"{it.name}:{it.nbytes}")
                else:
                    p = Path(it)
                    segs.append("file:" + urllib.parse.quote(str(p), safe="/\\.-_~"))
        except BaseException:
            for e in self.shm_entries:
                e.release()
            self.shm_entries.clear()
            for p in self.temp_files:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass
            self.temp_files.clear()
            self._released = True
            raise
        self.spec = "mix:" + ",".join(segs)

    def __str__(self) -> str:
        return self.spec

    def __repr__(self) -> str:
        return f"VisionMixedRef({self.spec!r})"

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            entries = list(self.shm_entries)
            temps = list(self.temp_files)
            self.shm_entries.clear()
            self.temp_files.clear()
        for e in entries:
            e.release()
        for p in temps:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


def write_mixed_temporary(path: Path, parts: list) -> None:
    """Fallback writer combining VisionShmEntry and/or Path embeddings into a temporary .sve file."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            if isinstance(part, VisionShmEntry):
                f.write(part.read_bytes())
            else:
                f.write(Path(part).read_bytes())
