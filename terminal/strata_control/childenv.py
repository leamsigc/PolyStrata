"""The product never starts a debugger on a user's machine.

When ggml aborts (a failed GGML_ASSERT, an uncaught C++ exception in a program that links ggml) it prints a backtrace first: on Linux it forks
`gdb --batch -ex attach <pid>` (then lldb, then backtrace_symbols), on macOS it prints frames and three WARNING lines, on Windows nothing.  A
debugger that attaches to a process the server is about to end writes its own errors into the log ("Couldn't get registers: No such process")
and, because it inherits the reader's stdout, into the pipe the server reads the reader's READY line from.  `GGML_NO_BACKTRACE` (any value)
switches it all off.  Every child Strata starts gets it, unless a developer asks for the backtrace with STRATA_BACKTRACE=1 (then nothing is
set here, and the environment is left as the developer made it).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Mapping

# Windows process creation flags (WinBase.h). Defined as plain ints so they remain available on all platforms
# and never depend on optional subprocess attributes or lose caller flags when combined via bitwise OR.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000
_CONFLICTING_CONSOLE_FLAGS = 0x00000008 | 0x00000010  # DETACHED_PROCESS | CREATE_NEW_CONSOLE

NO_BACKTRACE = "GGML_NO_BACKTRACE"
DEVELOPER_SWITCH = "STRATA_BACKTRACE"

#: glibc gives every thread that allocates its own memory arena, up to eight per core; a server that starts a thread per request keeps a
#: little of each. Measured on the serve soak (l620, 120 min, same head, engine and schedule): server RSS 312 MiB and +4.5 %/h by default,
#: 252 MiB and +0.69 %/h with MALLOC_ARENA_MAX=2. A person never sets environment variables, so Control sets it where it starts the server
#: and the engine. An explicit value (the person's, a service file's) always wins. Linux only: no other C library reads it.
ARENA_VAR = "MALLOC_ARENA_MAX"
ARENA_VALUE = "2"
M_ARENA_MAX = -8                                    # glibc's mallopt(3) parameter number


def arena_env(env: dict | None = None) -> dict:
    """`env` (this process's own environment when None) with MALLOC_ARENA_MAX=2 on Linux unless it is already there. Changes the dict it is
    given and returns it, so it fits where a child's environment is built. It acts on the CHILDREN: a process reads the variable once, at start."""
    target = os.environ if env is None else env
    if sys.platform.startswith("linux") and ARENA_VAR not in target:
        target[ARENA_VAR] = ARENA_VALUE
    return target


def limit_own_arenas() -> bool:
    """The same limit for THIS process, for a server that was started by hand (nothing set the variable before it began): glibc's
    mallopt(M_ARENA_MAX, 2) works while the process runs. False (and nothing done) when the variable was set at start, off Linux, or when the
    C library has no such call (musl)."""
    if not sys.platform.startswith("linux") or ARENA_VAR in os.environ:
        return False
    try:
        import ctypes
        return bool(ctypes.CDLL(None).mallopt(M_ARENA_MAX, int(ARENA_VALUE)))
    except (OSError, AttributeError, ValueError):
        return False


def developer_wants_backtrace(env=None) -> bool:
    """STRATA_BACKTRACE is set to anything but empty / 0 / no / off / false, in `env` or in this process's environment."""
    for source in (env, os.environ):
        value = str((source or {}).get(DEVELOPER_SWITCH, "")).strip().lower()
        if value and value not in ("0", "no", "off", "false"):
            return True
    return False


def quiet_crash_env(env: dict | None = None) -> dict:
    """`env` (this process's own environment when None) with GGML_NO_BACKTRACE=1 set unless it is already there or the developer switch is on.
    Changes the dict it is given and returns it, so it fits where an environment is built: `env = quiet_crash_env(dict(os.environ))`."""
    target = os.environ if env is None else env
    if NO_BACKTRACE not in target and not developer_wants_backtrace(target):
        target[NO_BACKTRACE] = "1"
    return target


def _is_windows(platform: str | None = None) -> bool:
    if platform is not None:
        return platform in ("nt", "win32")
    return os.name == "nt" or sys.platform == "win32"


def windows_no_window_flags(flags: int = 0, platform: str | None = None) -> int:
    """Windows ``creationflags`` with ``CREATE_NO_WINDOW`` OR'd in; ``0`` off Windows.

    Preserves compatible caller-supplied flags (such as ``CREATE_NEW_PROCESS_GROUP``,
    ``CREATE_BREAKAWAY_FROM_JOB``, or ``CREATE_SUSPENDED``) via bitwise OR, and clears
    mutually exclusive console-creation bits (``DETACHED_PROCESS``, ``CREATE_NEW_CONSOLE``)
    that would otherwise cause Windows to ignore ``CREATE_NO_WINDOW``.
    """
    return ((int(flags) & ~_CONFLICTING_CONSOLE_FLAGS) | CREATE_NO_WINDOW) if _is_windows(platform) else 0


def windows_no_window_kwargs(flags: int = 0, platform: str | None = None) -> dict[str, int]:
    """Optional ``{"creationflags": ...}`` kwargs dict for ``subprocess.run`` / ``Popen`` / ``call``.

    Returns ``{}`` off Windows so POSIX calls never inject ``creationflags``.
    """
    resolved = windows_no_window_flags(flags, platform)
    return {"creationflags": resolved} if resolved else {}


def merge_windows_no_window_kwargs(
    kwargs: Mapping[str, Any] | None = None,
    flags: int = 0,
    platform: str | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of ``kwargs`` with ``CREATE_NO_WINDOW`` (and optional ``flags``)
    OR'd into ``creationflags`` on Windows, preserving any existing caller ``creationflags``.

    Off Windows, returns a shallow copy of ``kwargs`` without injecting ``creationflags``.
    """
    merged = dict(kwargs) if kwargs else {}
    if _is_windows(platform):
        existing = merged.get("creationflags") or 0
        merged["creationflags"] = windows_no_window_flags(int(existing) | int(flags), platform=platform)
    return merged


def windows_stdio_kwargs(platform: str | None = None) -> dict[str, Any]:
    """Explicit valid OS stdio handle kwargs for passthrough ``subprocess.call``/``Popen`` calls
    paired with ``CREATE_NO_WINDOW`` on Windows.

    When ``stdin``/``stdout``/``stderr`` are all ``None``, CPython omits ``STARTF_USESTDHANDLES``
    and ``CREATE_NO_WINDOW`` drops the child's inherited stdout/stderr even when redirected to
    pipes. Forwarding valid OS handles preserves piped and console output while skipping replaced
    ``StringIO`` streams or invalid windowless handles. Returns ``{}`` off Windows.
    """
    if not _is_windows(platform):
        return {}
    try:
        import msvcrt
    except ImportError:
        return {}
    out: dict[str, Any] = {}
    for name, stream in (("stdin", sys.stdin), ("stdout", sys.stdout), ("stderr", sys.stderr)):
        if stream is None:
            continue
        try:
            fd = stream.fileno()
            if msvcrt.get_osfhandle(fd) >= 0:
                out[name] = stream
        except (OSError, ValueError, AttributeError):
            continue
    return out


def has_attached_console(platform: str | None = None) -> bool:
    """Whether this Windows process is attached to an existing console session.

    Returns ``False`` off Windows, when running windowless (GUI host, ``pythonw``, service, or a
    parent spawned with ``CREATE_NO_WINDOW``), or when kernel32 cannot be queried.
    """
    if not _is_windows(platform):
        return False
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_cw = k32.GetConsoleWindow
        get_cw.argtypes = ()
        get_cw.restype = wintypes.HWND
        return bool(get_cw())
    except (AttributeError, OSError):
        return False


def windows_passthrough_kwargs(flags: int = 0, platform: str | None = None) -> dict[str, Any]:
    """Subprocess kwargs for foreground passthrough CLI wrappers (``strata`` handover, ``strata install``).

    When the parent already has an attached Windows console, sharing it opens no new window and
    preserves Ctrl+C / ``CTRL_CLOSE_EVENT`` delivery and interactive console APIs (TUI / prompts).
    When the parent is windowless (e.g., desktop host or ``CREATE_NO_WINDOW`` parent), applies
    ``CREATE_NO_WINDOW`` and forwards valid OS stdio handles so redirected pipes stay intact and
    no black console window flashes. Returns ``{}`` off Windows.
    """
    if not _is_windows(platform):
        return {}
    if has_attached_console(platform):
        resolved = int(flags)
        return {"creationflags": resolved} if resolved else {}
    return {**windows_stdio_kwargs(platform), **windows_no_window_kwargs(flags, platform)}
