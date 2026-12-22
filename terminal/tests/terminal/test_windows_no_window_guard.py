"""Static AST regression guard for Windows CREATE_NO_WINDOW.

Ensures every Windows-reachable subprocess or process-pool launch under:
- ``terminal/serve/**/*.py`` (excluding test files)
- ``terminal/strata_control/**/*.py``
- ``terminal/strata_cli/**/*.py``
- ``terminal/polystrata.py``
- ``terminal/strata.py``

passes ``CREATE_NO_WINDOW`` (``0x08000000``) through the resolved helpers in
``strata_control.childenv`` (while preserving compatible combined flags such as
``CREATE_NEW_PROCESS_GROUP``, ``CREATE_BREAKAWAY_FROM_JOB``, and
``CREATE_SUSPENDED``), preventing flashing black console windows on Windows.

Key invariants enforced:
1. Flow-sensitive, alias-aware scanning with two-pass module-import pre-seeding,
   conservative ``try``/``except`` mutation propagation, and loop back-edge
   fixed-point invalidation.
2. Conflicting Windows console flags (``DETACHED_PROCESS``, ``CREATE_NEW_CONSOLE``)
   tracked through literals, variables, named dictionaries, dict aliases, and
   mutations — rejected both directly and when passed into merge helpers.
3. Foreground passthrough helper ``windows_passthrough_kwargs`` restricted strictly
   to explicitly approved foreground CLI wrapper scopes (``handover.maybe_hand_over``
   and ``cli._install``).
4. Branch-bound AST-node allowlist: every cross-platform exemption applies ONLY to
   the exact ``ast.Call`` node inside its verified POSIX/Linux/macOS branch, so
   moving a helper from a Windows branch to a POSIX branch fails CI immediately.
"""

from __future__ import annotations

import ast
import unittest
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TERMINAL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TERMINAL_DIR.parent

# Independent literal Windows creation flag bitmasks (never derived from production symbols).
_MASK_NO_WINDOW = 0x08000000
_MASK_DETACHED = 0x00000008
_MASK_NEW_CONSOLE = 0x00000010
_MASK_CONFLICTING = _MASK_DETACHED | _MASK_NEW_CONSOLE
_MAX_MASK_SET = 64

_SUBPROCESS_CALL_ATTRS = frozenset(
    {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
)
_OS_SPAWN_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "startfile",
    }
)
_ASYNCIO_SPAWN_ATTRS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
_MP_SPAWN_ATTRS = frozenset({"Process"})
_FUTURES_SPAWN_ATTRS = frozenset({"ProcessPoolExecutor"})
_SPAWN_MODULES = frozenset({"subprocess", "os", "asyncio", "multiprocessing", "concurrent.futures"})

# Approved helper functions resolved strictly to their defining (module, original_name).
_APPROVED_KWARGS_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("strata_control.childenv", "windows_no_window_kwargs"),
    }
)
_APPROVED_MERGE_KWARGS_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("strata_control.childenv", "merge_windows_no_window_kwargs"),
    }
)
_APPROVED_PASSTHROUGH_KWARGS_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("strata_control.childenv", "windows_passthrough_kwargs"),
    }
)
_APPROVED_FLAGS_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("strata_control.childenv", "windows_no_window_flags"),
    }
)

# Foreground CLI passthrough wrappers that share an attached console when present (preserving Ctrl+C,
# CTRL_CLOSE_EVENT, and TUI/prompts) and apply CREATE_NO_WINDOW + stdio forwarding when windowless.
_APPROVED_PASSTHROUGH_SCOPES: frozenset[tuple[str, str]] = frozenset(
    {
        ("terminal/strata_cli/cli.py", "_install"),
        ("terminal/strata_cli/handover.py", "maybe_hand_over"),
    }
)

# Known bitmask values resolved strictly by defining module + attribute name.
_KNOWN_MODULE_FLAG_INTS: dict[tuple[str, str], int] = {
    ("strata_control.childenv", "CREATE_NO_WINDOW"): 0x08000000,
    ("strata_control.childenv", "CREATE_NEW_PROCESS_GROUP"): 0x00000200,
    ("strata_control.childenv", "CREATE_BREAKAWAY_FROM_JOB"): 0x01000000,
    ("serve.winjob", "CREATE_SUSPENDED"): 0x00000004,
    ("subprocess", "CREATE_NO_WINDOW"): 0x08000000,
    ("subprocess", "CREATE_NEW_PROCESS_GROUP"): 0x00000200,
    ("subprocess", "DETACHED_PROCESS"): 0x00000008,
    ("subprocess", "CREATE_NEW_CONSOLE"): 0x00000010,
}
_APPROVED_MODULES = _SPAWN_MODULES | frozenset(
    {
        "strata_control.childenv",
        "serve.winjob",
    }
)

# Strictly POSIX-only, macOS-only, Linux-only, Windows-guarded, or intentional interactive editor spawns.
# Keyed by (repo-relative path, enclosing qualname, spawn attr) -> (uncovered_count, reason).
# Each entry is ALSO bound to exact AST nodes inside its verified platform branch by _allowed_nodes_for_file().
POSIX_OR_GUI_SUBPROCESS_ALLOWLIST: dict[tuple[str, str, str], tuple[int, str]] = {
    ("terminal/serve/lastrun.py", "oomd_killed_since", "run"): (
        1,
        "Linux-only (journalctl --user; begin() guards sys.platform.startswith('linux'))",
    ),
    ("terminal/serve/lifeline.py", "_start_token", "run"): (
        1,
        "POSIX-only (ps -o lstart= -p; guarded by early return on os.name == 'nt')",
    ),
    ("terminal/serve/telemetry.py", "_Metal._ioreg", "run"): (
        1,
        "macOS-only (ioreg AGXAccelerator inside Apple Metal telemetry reader)",
    ),
    ("terminal/serve/telemetry.py", "_cpu_topology", "run"): (
        1,
        "macOS-only (sysctl -n hw.packages, guarded by sys.platform == 'darwin')",
    ),
    ("terminal/serve/winjob.py", "start_contained", "Popen"): (
        1,
        "POSIX-only early return branch (if os.name != 'nt':); Windows branch uses merge_windows_no_window_kwargs",
    ),
    ("terminal/strata_control/engine_component.py", "hip_archs_from_pci", "run"): (
        1,
        "Linux/POSIX-only (lspci -nn, guarded by os.name != 'nt')",
    ),
    ("terminal/strata_control/mac_fit.py", "_sysctl", "run"): (
        1,
        "macOS-only module (sysctl)",
    ),
    ("terminal/strata_control/mac_fit.py", "mac_info", "run"): (
        2,
        "macOS-only module (sw_vers, xcode-select)",
    ),
    ("terminal/strata_control/mac_fit.py", "mac_info", "alias:run"): (
        5,
        "macOS-only module forwarding default run=subprocess.run to _sysctl",
    ),
    ("terminal/strata_control/mac_fit.py", "probe_gpu_cores", "run"): (
        1,
        "macOS-only module (ioreg)",
    ),
    ("terminal/strata_control/procs.py", "start_token", "run"): (
        1,
        "POSIX-only fallback (ps); Windows returns early via winproc.process_started()",
    ),
    ("terminal/strata_control/procs.py", "command_line", "run"): (
        1,
        "POSIX-only branch (ps, guarded by if not WINDOWS:)",
    ),
    ("terminal/strata_control/profiles.py", "edit", "run"): (
        1,
        "Intentional interactive user editor ($VISUAL / $EDITOR)",
    ),
    ("terminal/strata_control/recipes.py", "edit", "run"): (
        1,
        "Intentional interactive user editor ($VISUAL / $EDITOR)",
    ),
    ("terminal/strata_control/runtime.py", "Host._launch", "Popen"): (
        1,
        "POSIX-only else branch of if WINDOWS: (pass_fds + start_new_session); Windows branch uses windows_no_window_kwargs",
    ),
    ("terminal/strata_control/time_skip.py", "_run_shell", "run"): (
        1,
        "POSIX-only early return branch (if os.name != 'nt':); Windows branch uses windows_no_window_kwargs",
    ),
    ("terminal/strata_control/tune_engine.py", "process_tree_peak_mib", "run"): (
        1,
        "POSIX-only (ps); Windows returns early via _windows_tree_peak_mib()",
    ),
    ("terminal/strata_control/tune_machine.py", "memory", "run"): (
        2,
        "macOS-only (sysctl + vm_stat, guarded by elif sys.platform == 'darwin':)",
    ),
    ("terminal/strata_cli/handover.py", "maybe_hand_over", "os.execve"): (
        1,
        "POSIX-only branch (if os.name != 'nt': os.execve); Windows branch uses subprocess.call with windows_passthrough_kwargs",
    ),
    ("terminal/strata_cli/launch/access.py", "cloudflared_procs", "run"): (
        1,
        "POSIX-only else branch of if WINDOWS: (ps); Windows branch uses windows_no_window_kwargs",
    ),
}

_TRY_STAR: type[ast.stmt] | None = getattr(ast, "TryStar", None)
_Binding = tuple[str, Any]
_Env = dict[str, _Binding]
_UNKNOWN: _Binding = ("unknown", None)
_CONFLICT: _Binding = ("conflict_flag", True)
_UNSAFE_DICT_ID = 0


@dataclass(frozen=True)
class _DictInfo:
    safe: bool = False
    conflict: bool = False


@dataclass
class _State:
    env: _Env = field(default_factory=dict)
    dicts: dict[int, _DictInfo] = field(default_factory=dict)

    def copy(self) -> _State:
        return _State(dict(self.env), dict(self.dicts))


def _canonical_module(name: str) -> str | None:
    return name if name in _APPROVED_MODULES else None


def _is_spawn_target_binding(binding: _Binding) -> bool:
    if binding[0] in ("subproc_fn", "other_spawn"):
        return True
    return binding[0] == "mod" and str(binding[1]) in _SPAWN_MODULES


def _binding_for_mod_attr(mod: str, attr: str) -> _Binding:
    if mod == "subprocess" and attr in _SUBPROCESS_CALL_ATTRS:
        return ("subproc_fn", attr)
    if mod == "os" and attr in _OS_SPAWN_ATTRS:
        return ("other_spawn", f"os.{attr}")
    if mod == "asyncio" and attr in _ASYNCIO_SPAWN_ATTRS:
        return ("other_spawn", f"asyncio.{attr}")
    if mod == "multiprocessing" and attr in _MP_SPAWN_ATTRS:
        return ("other_spawn", f"multiprocessing.{attr}")
    if mod == "concurrent.futures" and attr in _FUTURES_SPAWN_ATTRS:
        return ("other_spawn", attr)
    if (mod, attr) in _APPROVED_KWARGS_HELPERS:
        return ("kwargs_helper", (mod, attr))
    if (mod, attr) in _APPROVED_MERGE_KWARGS_HELPERS:
        return ("merge_kwargs_helper", (mod, attr))
    if (mod, attr) in _APPROVED_PASSTHROUGH_KWARGS_HELPERS:
        return ("passthrough_kwargs_helper", (mod, attr))
    if (mod, attr) in _APPROVED_FLAGS_HELPERS:
        return ("flags_helper", (mod, attr))
    if (mod, attr) in _KNOWN_MODULE_FLAG_INTS:
        return ("flag_masks", frozenset({_KNOWN_MODULE_FLAG_INTS[(mod, attr)]}))
    return _UNKNOWN


def _binding_may_conflict(binding: _Binding) -> bool:
    if binding[0] == "conflict_flag":
        return True
    if binding[0] == "flag_masks":
        return any((m & _MASK_CONFLICTING) != 0 for m in binding[1])
    return False


def _merge_candidates(cands: list[_Binding]) -> _Binding:
    for cand in cands:
        if _is_spawn_target_binding(cand):
            return cand
    dict_ids: set[int] = set()
    has_non_dict = False
    for cand in cands:
        if cand[0] == "dict_refs":
            dict_ids.update(cand[1])
        else:
            has_non_dict = True
    if dict_ids:
        if has_non_dict:
            dict_ids.add(_UNSAFE_DICT_ID)
        return ("dict_refs", frozenset(dict_ids))
    return cands[0] if cands and all(v == cands[0] for v in cands) else _UNKNOWN


def _resolve_expr_binding(node: ast.AST, st: _State) -> _Binding:
    if isinstance(node, ast.Name):
        return st.env.get(node.id, _UNKNOWN)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        base = st.env.get(node.value.id, _UNKNOWN)
        if base[0] == "mod":
            return _binding_for_mod_attr(str(base[1]), node.attr)
    if isinstance(node, ast.IfExp):
        return _merge_candidates(
            [_resolve_expr_binding(node.body, st), _resolve_expr_binding(node.orelse, st)]
        )
    if isinstance(node, ast.BoolOp):
        return _merge_candidates([_resolve_expr_binding(v, st) for v in node.values])
    return _UNKNOWN


def _combine_mask_sets(
    left: frozenset[int], right: frozenset[int], op: ast.operator
) -> frozenset[int] | None:
    out: set[int] = set()
    for a in left:
        for b in right:
            if isinstance(op, ast.BitOr):
                out.add(a | b)
            elif isinstance(op, ast.BitAnd):
                out.add(a & b)
            elif isinstance(op, ast.LShift) and 0 <= b <= 32:
                out.add(a << b)
            elif isinstance(op, ast.RShift) and 0 <= b <= 32:
                out.add(a >> b)
            else:
                return None
            if len(out) > _MAX_MASK_SET:
                return None
    return frozenset(out)


def _eval_int_masks(node: ast.AST, st: _State) -> frozenset[int] | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return frozenset({node.value})
    if isinstance(node, (ast.Name, ast.Attribute)):
        b = _resolve_expr_binding(node, st)
        return b[1] if b[0] == "flag_masks" else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        inner = _eval_int_masks(node.operand, st)
        return frozenset(~m for m in inner) if inner is not None else None
    if isinstance(node, ast.BinOp):
        left = _eval_int_masks(node.left, st)
        right = _eval_int_masks(node.right, st)
        if left is None or right is None:
            return None
        return _combine_mask_sets(left, right, node.op)
    if isinstance(node, ast.IfExp):
        left = _eval_int_masks(node.body, st)
        right = _eval_int_masks(node.orelse, st)
        if left is None or right is None or len(left | right) > _MAX_MASK_SET:
            return None
        return left | right
    if isinstance(node, ast.BoolOp):
        acc: set[int] = set()
        for val in node.values:
            part = _eval_int_masks(val, st)
            if part is None:
                return None
            acc.update(part)
            if len(acc) > _MAX_MASK_SET:
                return None
        return frozenset(acc)
    return None


def _possible_int_masks(node: ast.AST, st: _State) -> frozenset[int]:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return frozenset({node.value})
    if isinstance(node, (ast.Name, ast.Attribute)):
        b = _resolve_expr_binding(node, st)
        return b[1] if b[0] == "flag_masks" else frozenset()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return frozenset(~m for m in _possible_int_masks(node.operand, st))
    if isinstance(node, ast.BinOp):
        left = _possible_int_masks(node.left, st)
        right = _possible_int_masks(node.right, st)
        if not left or not right:
            return frozenset()
        return _combine_mask_sets(left, right, node.op) or frozenset()
    if isinstance(node, ast.IfExp):
        joined = _possible_int_masks(node.body, st) | _possible_int_masks(node.orelse, st)
        return joined if len(joined) <= _MAX_MASK_SET else frozenset()
    if isinstance(node, ast.BoolOp):
        acc: set[int] = set()
        for val in node.values:
            acc.update(_possible_int_masks(val, st))
            if len(acc) > _MAX_MASK_SET:
                return frozenset()
        return frozenset(acc)
    return frozenset()


def _is_builtin_dict_call(node: ast.AST, st: _State) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and "dict" not in st.env
    )


def _has_conflicting_flag_value(node: ast.AST, st: _State) -> bool:
    if any((m & _MASK_CONFLICTING) != 0 for m in _possible_int_masks(node, st)):
        return True
    if isinstance(node, (ast.Name, ast.Attribute)):
        return _binding_may_conflict(_resolve_expr_binding(node, st))
    if isinstance(node, ast.Subscript):
        return _dict_expr_has_conflict(node.value, st)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
    ):
        if _dict_expr_has_conflict(node.func.value, st):
            return True
        if len(node.args) >= 2 and _has_conflicting_flag_value(node.args[1], st):
            return True
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _has_conflicting_flag_value(node.left, st) or _has_conflicting_flag_value(
            node.right, st
        )
    if isinstance(node, ast.IfExp):
        return _has_conflicting_flag_value(node.body, st) or _has_conflicting_flag_value(
            node.orelse, st
        )
    if isinstance(node, ast.BoolOp):
        return any(_has_conflicting_flag_value(v, st) for v in node.values)
    return False


def _helper_call_overrides_platform(call: ast.Call, kind: str) -> bool:
    if any(isinstance(a, ast.Starred) for a in call.args):
        return True
    if any(kw.arg is None or kw.arg == "platform" for kw in call.keywords):
        return True
    if kind == "merge_kwargs_helper":
        return len(call.args) >= 3
    return len(call.args) >= 2


def _helper_call_flags_arg(call: ast.Call, kind: str) -> ast.AST | None:
    if kind == "merge_kwargs_helper":
        if len(call.args) >= 2:
            return call.args[1]
    elif call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "flags":
            return kw.value
    return None


def _merge_call_base_kwargs_arg(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "kwargs":
            return kw.value
    return None


def _dict_expr_has_conflict(node: ast.AST, st: _State) -> bool:
    """True when a dict literal, tracked dict variable/alias, or conditional dict may carry conflicting flags."""
    if isinstance(node, ast.Name):
        b = st.env.get(node.id, _UNKNOWN)
        if b[0] == "dict_refs":
            return any(st.dicts.get(did, _DictInfo()).conflict for did in b[1])
        return False
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if key is None:
                if _dict_expr_has_conflict(value, st):
                    return True
            elif isinstance(key, ast.Constant) and key.value == "creationflags":
                if _has_conflicting_flag_value(value, st):
                    return True
        return False
    if isinstance(node, ast.IfExp):
        return _dict_expr_has_conflict(node.body, st) or _dict_expr_has_conflict(node.orelse, st)
    if isinstance(node, ast.BoolOp):
        return any(_dict_expr_has_conflict(v, st) for v in node.values)
    if isinstance(node, ast.Call):
        if _is_builtin_dict_call(node, st):
            if node.args and _dict_expr_has_conflict(node.args[0], st):
                return True
            for kw in node.keywords:
                if kw.arg is None:
                    if _dict_expr_has_conflict(kw.value, st):
                        return True
                elif kw.arg == "creationflags":
                    if _has_conflicting_flag_value(kw.value, st):
                        return True
            return False
        callee = _resolve_expr_binding(node.func, st)
        if callee[0] in ("kwargs_helper", "merge_kwargs_helper", "passthrough_kwargs_helper"):
            flags_arg = _helper_call_flags_arg(node, callee[0])
            if flags_arg is not None and _has_conflicting_flag_value(flags_arg, st):
                return True
            if callee[0] == "merge_kwargs_helper":
                base_arg = _merge_call_base_kwargs_arg(node)
                if base_arg is not None and _dict_expr_has_conflict(base_arg, st):
                    return True
    return False


def _expr_is_compatible_flags(node: ast.AST, st: _State) -> bool:
    """True only when a bitmask operand OR'd with safe flags is provably free of conflicting console bits."""
    if _has_conflicting_flag_value(node, st):
        return False
    masks = _eval_int_masks(node, st)
    if masks is not None:
        return bool(masks) and all((m & _MASK_CONFLICTING) == 0 for m in masks)
    if isinstance(node, ast.Name):
        return st.env.get(node.id) == ("safe_flags", True)
    if isinstance(node, ast.Call):
        return _expr_is_safe_flags(node, st)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _expr_is_compatible_flags(node.left, st) and _expr_is_compatible_flags(node.right, st)
    if isinstance(node, ast.IfExp):
        return _expr_is_compatible_flags(node.body, st) and _expr_is_compatible_flags(node.orelse, st)
    return False


def _expr_is_safe_flags(node: ast.AST, st: _State) -> bool:
    masks = _eval_int_masks(node, st)
    if masks is not None:
        return bool(masks) and all(
            (m & _MASK_NO_WINDOW) == _MASK_NO_WINDOW and (m & _MASK_CONFLICTING) == 0 for m in masks
        )
    if isinstance(node, ast.Name):
        return st.env.get(node.id) == ("safe_flags", True)
    if isinstance(node, ast.Call):
        callee = _resolve_expr_binding(node.func, st)
        if callee[0] != "flags_helper":
            return False
        if _helper_call_overrides_platform(node, "flags_helper"):
            return False
        flags_arg = _helper_call_flags_arg(node, "flags_helper")
        if flags_arg is not None and _has_conflicting_flag_value(flags_arg, st):
            return False
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        if _has_conflicting_flag_value(node.left, st) or _has_conflicting_flag_value(
            node.right, st
        ):
            return False
        left_safe = _expr_is_safe_flags(node.left, st)
        right_safe = _expr_is_safe_flags(node.right, st)
        return (left_safe and _expr_is_compatible_flags(node.right, st)) or (
            right_safe and _expr_is_compatible_flags(node.left, st)
        )
    if isinstance(node, ast.IfExp):
        return _expr_is_safe_flags(node.body, st) and _expr_is_safe_flags(node.orelse, st)
    return False


def _expr_is_safe_kwargs(
    node: ast.AST, st: _State, *, rel_path: str = "", scope: str = ""
) -> bool:
    if isinstance(node, ast.Name):
        b = st.env.get(node.id, _UNKNOWN)
        return (
            b[0] == "dict_refs"
            and bool(b[1])
            and all(
                st.dicts.get(did, _DictInfo()).safe and not st.dicts.get(did, _DictInfo()).conflict
                for did in b[1]
            )
        )
    if isinstance(node, ast.Call):
        if _is_builtin_dict_call(node, st):
            if _dict_expr_has_conflict(node, st):
                return False
            safe = False
            if len(node.args) == 1:
                safe = _expr_is_safe_kwargs(node.args[0], st, rel_path=rel_path, scope=scope)
            elif len(node.args) > 1:
                return False
            for kw in node.keywords:
                if kw.arg is None:
                    safe = _expr_is_safe_kwargs(kw.value, st, rel_path=rel_path, scope=scope)
                elif kw.arg == "creationflags":
                    safe = _expr_is_safe_flags(kw.value, st)
            return safe
        callee = _resolve_expr_binding(node.func, st)
        if callee[0] not in ("kwargs_helper", "merge_kwargs_helper", "passthrough_kwargs_helper"):
            return False
        if callee[0] == "passthrough_kwargs_helper" and (rel_path, scope) not in _APPROVED_PASSTHROUGH_SCOPES:
            return False
        if _helper_call_overrides_platform(node, callee[0]):
            return False
        flags_arg = _helper_call_flags_arg(node, callee[0])
        if flags_arg is not None and _has_conflicting_flag_value(flags_arg, st):
            return False
        if callee[0] == "merge_kwargs_helper":
            base_arg = _merge_call_base_kwargs_arg(node)
            if base_arg is not None and _dict_expr_has_conflict(base_arg, st):
                return False
        return True
    if isinstance(node, ast.Dict):
        safe = False
        for key, value in zip(node.keys, node.values):
            if key is None:
                if _dict_expr_has_conflict(value, st):
                    return False
                safe = _expr_is_safe_kwargs(value, st, rel_path=rel_path, scope=scope)
            elif isinstance(key, ast.Constant) and key.value == "creationflags":
                if _has_conflicting_flag_value(value, st):
                    return False
                safe = _expr_is_safe_flags(value, st)
            elif not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                safe = False
        return safe
    if isinstance(node, ast.IfExp):
        return _expr_is_safe_kwargs(
            node.body, st, rel_path=rel_path, scope=scope
        ) and _expr_is_safe_kwargs(node.orelse, st, rel_path=rel_path, scope=scope)
    return False


def _call_sets_no_window(
    call: ast.Call, st: _State, *, rel_path: str = "", scope: str = ""
) -> bool:
    for kw in call.keywords:
        if kw.arg == "creationflags":
            return _expr_is_safe_flags(kw.value, st)
    return any(
        kw.arg is None and _expr_is_safe_kwargs(kw.value, st, rel_path=rel_path, scope=scope)
        for kw in call.keywords
    )


def _merge_binding(va: _Binding, vb: _Binding) -> _Binding:
    if _is_spawn_target_binding(va):
        return va
    if _is_spawn_target_binding(vb):
        return vb
    if va[0] == "dict_refs" and vb[0] == "dict_refs":
        return ("dict_refs", va[1] | vb[1])
    if va[0] == "dict_refs":
        return ("dict_refs", va[1] | {_UNSAFE_DICT_ID})
    if vb[0] == "dict_refs":
        return ("dict_refs", vb[1] | {_UNSAFE_DICT_ID})
    if va[0] == "flag_masks" and vb[0] == "flag_masks":
        joined = va[1] | vb[1]
        if len(joined) <= _MAX_MASK_SET:
            return ("flag_masks", joined)
        return _CONFLICT if any((m & _MASK_CONFLICTING) != 0 for m in joined) else _UNKNOWN
    if _binding_may_conflict(va) or _binding_may_conflict(vb):
        return _CONFLICT
    return va if va == vb else _UNKNOWN


def _merge_states(a: _State, b: _State) -> _State:
    env: _Env = {}
    for k in a.env.keys() | b.env.keys():
        merged = _merge_binding(a.env.get(k, _UNKNOWN), b.env.get(k, _UNKNOWN))
        if merged != _UNKNOWN:
            env[k] = merged
    dicts: dict[int, _DictInfo] = {}
    for did in a.dicts.keys() | b.dicts.keys():
        da = a.dicts.get(did, _DictInfo())
        db = b.dicts.get(did, _DictInfo())
        dicts[did] = _DictInfo(safe=da.safe and db.safe, conflict=da.conflict or db.conflict)
    return _State(env, dicts)


def _stmts_terminate(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return True
    if isinstance(last, ast.If) and last.orelse:
        return _stmts_terminate(last.body) and _stmts_terminate(last.orelse)
    return False


def _match_is_exhaustive(stmt: ast.Match) -> bool:
    for case in stmt.cases:
        if (
            case.guard is None
            and isinstance(case.pattern, ast.MatchAs)
            and case.pattern.pattern is None
        ):
            return True
    return False


def _bind_target_unknown(target: ast.AST, env: _Env) -> None:
    if isinstance(target, ast.Name):
        env[target.id] = _UNKNOWN
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _bind_target_unknown(elt, env)
    elif isinstance(target, ast.Starred):
        _bind_target_unknown(target.value, env)


def _arg_names(args: ast.arguments) -> list[str]:
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _param_defaults_map(args: ast.arguments) -> dict[str, ast.expr]:
    pos = [*args.posonlyargs, *args.args]
    mapping: dict[str, ast.expr] = {}
    if args.defaults:
        for arg, default in zip(pos[-len(args.defaults) :], args.defaults):
            mapping[arg.arg] = default
    for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        if kw_default is not None:
            mapping[arg.arg] = kw_default
    return mapping


def _is_non_cf_const_str(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value != "creationflags"
    )


def _collect_deferred_spawn_imports(stmts: list[ast.stmt], env: _Env) -> None:
    """Pre-seed spawn-module and spawn-callable imports visible later in module scope.

    Prevents false negatives when a function references ``sp.run(...)`` defined above
    ``import subprocess as sp`` at module level. Never pre-seeds safety helpers or flags.
    """
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                target = alias.asname or alias.name.split(".")[0]
                canon = _canonical_module(alias.name)
                if canon in _SPAWN_MODULES and target not in env:
                    env[target] = ("mod", canon)
        elif isinstance(stmt, ast.ImportFrom):
            canon = _canonical_module(stmt.module or "")
            if canon in _SPAWN_MODULES:
                for alias in stmt.names:
                    target = alias.asname or alias.name
                    binding = _binding_for_mod_attr(canon, alias.name)
                    if _is_spawn_target_binding(binding) and target not in env:
                        env[target] = binding
        elif isinstance(stmt, ast.If):
            _collect_deferred_spawn_imports(stmt.body, env)
            _collect_deferred_spawn_imports(stmt.orelse, env)
        elif isinstance(stmt, ast.Try) or (_TRY_STAR is not None and isinstance(stmt, _TRY_STAR)):
            _collect_deferred_spawn_imports(stmt.body, env)
            _collect_deferred_spawn_imports(stmt.orelse, env)
            for handler in stmt.handlers:
                _collect_deferred_spawn_imports(handler.body, env)
            _collect_deferred_spawn_imports(stmt.finalbody, env)


def _merge_all_states(states: list[_State]) -> _State:
    merged = states[0].copy()
    for other in states[1:]:
        merged = _merge_states(merged, other)
    return merged


def _state_signature(st: _State) -> tuple[Any, ...]:
    """Semantic equivalence key for loop fixed-point convergence (independent of fresh dict IDs)."""
    items: list[tuple[str, Any]] = []
    dict_vars: list[tuple[str, frozenset[int]]] = []
    for k in sorted(st.env):
        b = st.env[k]
        if b[0] == "dict_refs":
            ids: frozenset[int] = b[1]
            safe = bool(ids) and all(
                st.dicts.get(did, _DictInfo()).safe and not st.dicts.get(did, _DictInfo()).conflict
                for did in ids
            )
            conflict = any(st.dicts.get(did, _DictInfo()).conflict for did in ids)
            items.append((k, ("dict_summary", safe, conflict)))
            dict_vars.append((k, ids))
        else:
            items.append((k, b))
    aliases = tuple(
        (k1, k2)
        for i, (k1, ids1) in enumerate(dict_vars)
        for k2, ids2 in dict_vars[i + 1 :]
        if ids1 & ids2
    )
    return (tuple(items), aliases)


class _FlowSpawnScanner:
    """Flow-sensitive, alias-aware, lexically scoped AST scanner for uncovered Windows spawns."""

    def __init__(self, module_name: str, rel_path: str = "") -> None:
        self.module_name = module_name
        self.rel_path = rel_path
        self.uncovered: list[tuple[int, str, str, ast.Call]] = []
        self._dict_seq = 0
        self._deferred_spawns: _Env = {}
        self._exc_stack: list[list[_State]] = []
        self._continue_stack: list[list[_State]] = []
        self._break_stack: list[list[_State]] = []

    def _record_exc_state(self, st: _State) -> None:
        if self._exc_stack:
            self._exc_stack[-1].append(st.copy())

    def _alloc_dict(self, st: _State, *, safe: bool, conflict: bool = False) -> _Binding:
        self._dict_seq += 1
        st.dicts[self._dict_seq] = _DictInfo(safe=safe and not conflict, conflict=conflict)
        return ("dict_refs", frozenset({self._dict_seq}))

    def _update_dict_state(
        self, recv: str, st: _State, *, safe: bool, conflict: bool | None = None
    ) -> None:
        cur = st.env.get(recv, _UNKNOWN)
        if cur[0] == "dict_refs":
            ids = cur[1]
            if safe and not conflict and len(ids) == 1 and _UNSAFE_DICT_ID not in ids:
                did = next(iter(ids))
                prev = st.dicts.get(did, _DictInfo())
                next_conflict = prev.conflict if conflict is None else conflict
                st.dicts[did] = _DictInfo(safe=not next_conflict, conflict=next_conflict)
            else:
                for did in ids:
                    if did != _UNSAFE_DICT_ID:
                        prev = st.dicts.get(did, _DictInfo())
                        next_conflict = prev.conflict or bool(conflict)
                        st.dicts[did] = _DictInfo(safe=False, conflict=next_conflict)
        elif safe and not conflict:
            st.env[recv] = self._alloc_dict(st, safe=True, conflict=False)
        elif conflict:
            st.env[recv] = self._alloc_dict(st, safe=False, conflict=True)
        else:
            st.env[recv] = _UNKNOWN

    def _eval_rhs_binding(self, node: ast.AST, st: _State, scope: str) -> _Binding:
        direct = _resolve_expr_binding(node, st)
        if direct[0] == "dict_refs":
            if _dict_expr_has_conflict(node, st):
                conflict_ref = self._alloc_dict(st, safe=False, conflict=True)
                return ("dict_refs", direct[1] | conflict_ref[1])
            return direct
        if direct[0] in (
            "mod",
            "subproc_fn",
            "other_spawn",
            "kwargs_helper",
            "merge_kwargs_helper",
            "passthrough_kwargs_helper",
            "flags_helper",
        ):
            return direct
        if (
            isinstance(node, ast.Dict)
            or _is_builtin_dict_call(node, st)
            or (
                isinstance(node, ast.Call)
                and _resolve_expr_binding(node.func, st)[0]
                in ("kwargs_helper", "merge_kwargs_helper", "passthrough_kwargs_helper")
            )
            or (isinstance(node, (ast.IfExp, ast.BoolOp)) and _dict_expr_has_conflict(node, st))
        ):
            conflict = _dict_expr_has_conflict(node, st)
            safe = (not conflict) and _expr_is_safe_kwargs(
                node, st, rel_path=self.rel_path, scope=scope
            )
            return self._alloc_dict(st, safe=safe, conflict=conflict)
        if _expr_is_safe_kwargs(node, st, rel_path=self.rel_path, scope=scope):
            return self._alloc_dict(st, safe=True, conflict=False)
        masks = _eval_int_masks(node, st)
        if masks is not None:
            return ("flag_masks", masks)
        if _has_conflicting_flag_value(node, st):
            return _CONFLICT
        if _expr_is_safe_flags(node, st):
            return ("safe_flags", True)
        return _UNKNOWN

    def scan_module(self, tree: ast.Module) -> list[tuple[int, str, str, ast.Call]]:
        st = _State()
        for mod, attr in _APPROVED_KWARGS_HELPERS:
            if mod == self.module_name:
                st.env[attr] = ("kwargs_helper", (mod, attr))
        for mod, attr in _APPROVED_MERGE_KWARGS_HELPERS:
            if mod == self.module_name:
                st.env[attr] = ("merge_kwargs_helper", (mod, attr))
        for mod, attr in _APPROVED_PASSTHROUGH_KWARGS_HELPERS:
            if mod == self.module_name:
                st.env[attr] = ("passthrough_kwargs_helper", (mod, attr))
        for mod, attr in _APPROVED_FLAGS_HELPERS:
            if mod == self.module_name:
                st.env[attr] = ("flags_helper", (mod, attr))
        for (mod, attr), val in _KNOWN_MODULE_FLAG_INTS.items():
            if mod == self.module_name:
                st.env[attr] = ("flag_masks", frozenset({val}))
        self._deferred_spawns = {}
        _collect_deferred_spawn_imports(tree.body, self._deferred_spawns)
        for name, binding in self._deferred_spawns.items():
            if name not in st.env:
                st.env[name] = binding
        self._visit_block(tree.body, st, "<module>")
        return sorted(self.uncovered, key=lambda item: (item[0], item[1], item[2], item[3].col_offset))

    def _apply_import(self, node: ast.Import, st: _State) -> None:
        for alias in node.names:
            target = alias.asname or alias.name.split(".")[0]
            canon = _canonical_module(alias.name)
            st.env[target] = ("mod", canon) if canon is not None else _UNKNOWN

    def _apply_import_from(self, node: ast.ImportFrom, st: _State) -> None:
        mod = node.module or ""
        if mod in ("strata_control", "serve"):
            for alias in node.names:
                target = alias.asname or alias.name
                canon = _canonical_module(f"{mod}.{alias.name}")
                st.env[target] = ("mod", canon) if canon is not None else _UNKNOWN
            return
        canon = _canonical_module(mod)
        for alias in node.names:
            target = alias.asname or alias.name
            st.env[target] = _binding_for_mod_attr(canon, alias.name) if canon else _UNKNOWN

    def _visit_comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        st: _State,
        scope: str,
        fn_st: _State | None = None,
    ) -> None:
        comp_st = (fn_st or st).copy()
        for idx, gen in enumerate(node.generators):
            self._visit_expr(gen.iter, st if idx == 0 else comp_st, scope, fn_st=fn_st)
            _bind_target_unknown(gen.target, comp_st.env)
            for cond in gen.ifs:
                self._visit_expr(cond, comp_st, scope)
        if isinstance(node, ast.DictComp):
            self._visit_expr(node.key, comp_st, scope)
            self._visit_expr(node.value, comp_st, scope)
        else:
            self._visit_expr(node.elt, comp_st, scope)
        for did in st.dicts:
            prev = st.dicts[did]
            after = comp_st.dicts.get(did, _DictInfo())
            st.dicts[did] = _DictInfo(
                safe=prev.safe and after.safe, conflict=prev.conflict or after.conflict
            )

    def _visit_expr(
        self, node: ast.AST, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        if isinstance(node, ast.NamedExpr):
            self._visit_expr(node.value, st, scope, fn_st=fn_st)
            st.env[node.target.id] = self._eval_rhs_binding(node.value, st, scope)
            return
        if isinstance(node, ast.Call):
            self._visit_call(node, st, scope, fn_st=fn_st)
            return
        if isinstance(node, ast.Lambda):
            for default in (
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d is not None),
            ):
                self._visit_expr(default, st, scope, fn_st=fn_st)
            child = (fn_st or st).copy()
            defaults_map = _param_defaults_map(node.args)
            for name in _arg_names(node.args):
                if name in defaults_map:
                    default_b = _resolve_expr_binding(defaults_map[name], st)
                    child.env[name] = default_b if _is_spawn_target_binding(default_b) else _UNKNOWN
                else:
                    child.env[name] = _UNKNOWN
            self._visit_expr(node.body, child, scope)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self._visit_comprehension(node, st, scope, fn_st=fn_st)
            return
        for child_node in ast.iter_child_nodes(node):
            self._visit_expr(child_node, st, scope, fn_st=fn_st)

    def _handle_dict_update(self, recv: str, call: ast.Call, st: _State, scope: str) -> None:
        if len(call.args) == 1 and not call.keywords:
            arg = call.args[0]
            if _dict_expr_has_conflict(arg, st):
                self._update_dict_state(recv, st, safe=False, conflict=True)
                return
            if _expr_is_safe_kwargs(arg, st, rel_path=self.rel_path, scope=scope):
                self._update_dict_state(recv, st, safe=True)
                return
            if isinstance(arg, ast.Dict) and all(
                k is not None and _is_non_cf_const_str(k) for k in arg.keys
            ):
                return
            self._update_dict_state(recv, st, safe=False)
            return
        if not call.args:
            for kw in call.keywords:
                if kw.arg == "creationflags":
                    if _has_conflicting_flag_value(kw.value, st):
                        self._update_dict_state(recv, st, safe=False, conflict=True)
                        return
                    self._update_dict_state(
                        recv, st, safe=_expr_is_safe_flags(kw.value, st), conflict=False
                    )
                    return
            if all(kw.arg is not None and kw.arg != "creationflags" for kw in call.keywords):
                return
        self._update_dict_state(recv, st, safe=False)

    def _handle_dict_mutation(
        self, call: ast.Call, st: _State, scope: str, fn_st: _State | None = None
    ) -> bool:
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)):
            return False
        recv, attr = call.func.value.id, call.func.attr
        if attr not in ("update", "pop", "popitem", "clear", "setdefault"):
            return False
        for expr in (*call.args, *(kw.value for kw in call.keywords)):
            self._visit_expr(expr, st, scope, fn_st=fn_st)
        if attr == "update":
            self._handle_dict_update(recv, call, st, scope)
        elif attr in ("clear", "popitem"):
            self._update_dict_state(recv, st, safe=False)
        elif attr == "setdefault" and call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == "creationflags":
            conflict = len(call.args) >= 2 and _has_conflicting_flag_value(call.args[1], st)
            self._update_dict_state(recv, st, safe=False, conflict=conflict)
        elif not (call.args and _is_non_cf_const_str(call.args[0])):
            self._update_dict_state(recv, st, safe=False)
        return True

    def _visit_call(
        self, call: ast.Call, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        if self._handle_dict_mutation(call, st, scope, fn_st=fn_st):
            return

        if isinstance(call.func, ast.Attribute):
            self._visit_expr(call.func.value, st, scope, fn_st=fn_st)
        elif not isinstance(call.func, ast.Name):
            self._visit_expr(call.func, st, scope, fn_st=fn_st)

        callee = _resolve_expr_binding(call.func, st)
        is_subproc = callee[0] == "subproc_fn"
        is_type_check = (
            isinstance(call.func, ast.Name)
            and call.func.id in ("isinstance", "issubclass")
            and call.func.id not in st.env
        )
        is_merge_helper = callee[0] == "merge_kwargs_helper"

        for expr in (*call.args, *(kw.value for kw in call.keywords)):
            self._visit_expr(expr, st, scope, fn_st=fn_st)
            arg_binding = _resolve_expr_binding(expr, st)
            if not is_type_check and arg_binding[0] in ("subproc_fn", "other_spawn"):
                self.uncovered.append((call.lineno, scope, f"alias:{arg_binding[1]}", call))
            elif not is_subproc and not is_merge_helper and arg_binding[0] == "dict_refs":
                for did in arg_binding[1]:
                    prev = st.dicts.get(did, _DictInfo())
                    st.dicts[did] = _DictInfo(safe=False, conflict=prev.conflict)

        if is_subproc:
            attr = str(callee[1])
            if attr in ("getoutput", "getstatusoutput") or not _call_sets_no_window(
                call, st, rel_path=self.rel_path, scope=scope
            ):
                self.uncovered.append((call.lineno, scope, attr, call))
        elif callee[0] == "other_spawn":
            self.uncovered.append((call.lineno, scope, str(callee[1]), call))

    def _bind_assign_target(
        self, tgt: ast.AST, value: ast.AST, st: _State, scope: str, *, evaluated: _Binding | None = None
    ) -> None:
        if isinstance(tgt, ast.Name):
            st.env[tgt.id] = (
                evaluated if evaluated is not None else self._eval_rhs_binding(value, st, scope)
            )
        elif (
            isinstance(tgt, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(tgt.elts) == len(value.elts)
            and not any(isinstance(e, ast.Starred) for e in tgt.elts)
        ):
            for sub_tgt, sub_val in zip(tgt.elts, value.elts):
                self._bind_assign_target(sub_tgt, sub_val, st, scope)
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            if isinstance(tgt.slice, ast.Constant) and tgt.slice.value == "creationflags":
                conflict = _has_conflicting_flag_value(value, st)
                safe = (not conflict) and _expr_is_safe_flags(value, st)
                self._update_dict_state(tgt.value.id, st, safe=safe, conflict=conflict)
            elif not _is_non_cf_const_str(tgt.slice):
                self._update_dict_state(tgt.value.id, st, safe=False)
        else:
            _bind_target_unknown(tgt, st.env)

    def _visit_assign(
        self, node: ast.Assign, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        self._visit_expr(node.value, st, scope, fn_st=fn_st)
        shared_rhs = (
            self._eval_rhs_binding(node.value, st, scope)
            if any(isinstance(t, ast.Name) for t in node.targets)
            else None
        )
        for tgt in node.targets:
            if isinstance(tgt, ast.Subscript):
                self._visit_expr(tgt.slice, st, scope, fn_st=fn_st)
            self._bind_assign_target(tgt, node.value, st, scope, evaluated=shared_rhs)

    def _visit_aug_assign(
        self, stmt: ast.AugAssign, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        self._visit_expr(stmt.value, st, scope, fn_st=fn_st)
        if isinstance(stmt.target, ast.Name):
            cur_b = st.env.get(stmt.target.id, _UNKNOWN)
            if isinstance(stmt.op, ast.BitOr) and cur_b[0] == "dict_refs":
                if _dict_expr_has_conflict(stmt.value, st):
                    self._update_dict_state(stmt.target.id, st, safe=False, conflict=True)
                elif _expr_is_safe_kwargs(stmt.value, st, rel_path=self.rel_path, scope=scope):
                    self._update_dict_state(stmt.target.id, st, safe=True)
                elif not (
                    isinstance(stmt.value, ast.Dict)
                    and all(k is not None and _is_non_cf_const_str(k) for k in stmt.value.keys)
                ):
                    self._update_dict_state(stmt.target.id, st, safe=False)
            elif isinstance(stmt.op, ast.BitOr):
                cur = ast.Name(id=stmt.target.id, ctx=ast.Load())
                combined = ast.BinOp(left=cur, op=ast.BitOr(), right=stmt.value)
                st.env[stmt.target.id] = self._eval_rhs_binding(combined, st, scope)
            else:
                st.env[stmt.target.id] = _UNKNOWN
        elif isinstance(stmt.target, ast.Subscript):
            self._visit_expr(stmt.target.slice, st, scope, fn_st=fn_st)
            if isinstance(stmt.target.value, ast.Name):
                if isinstance(stmt.target.slice, ast.Constant) and stmt.target.slice.value == "creationflags":
                    conflict = _has_conflicting_flag_value(stmt.value, st)
                    self._update_dict_state(stmt.target.value.id, st, safe=False, conflict=conflict)
                elif not _is_non_cf_const_str(stmt.target.slice):
                    self._update_dict_state(stmt.target.value.id, st, safe=False)
        else:
            self._visit_expr(stmt.target, st, scope, fn_st=fn_st)

    def _visit_if(
        self, node: ast.If, st: _State, scope: str, fn_st: _State | None = None
    ) -> _State:
        self._visit_expr(node.test, st, scope, fn_st=fn_st)
        then_st = self._visit_block(node.body, st.copy(), scope, fn_st=fn_st)
        else_st = self._visit_block(node.orelse, st.copy(), scope, fn_st=fn_st)
        then_term = _stmts_terminate(node.body)
        else_term = _stmts_terminate(node.orelse)
        if then_term and not else_term:
            return else_st
        if else_term and not then_term:
            return then_st
        return _merge_states(then_st, else_st)

    def _visit_try(self, node: Any, st: _State, scope: str, fn_st: _State | None = None) -> _State:
        # Track every state reachable inside node.body (including inside terminating `if` branches
        # that mutate kwargs and raise!) so both except handlers and finally see all pre-exception states.
        # When `finally` is present, intercept `continue`/`break` edges so `finalbody` transforms them
        # before they reach any enclosing loop.
        has_finally = bool(node.finalbody)
        local_conts: list[_State] = []
        local_brks: list[_State] = []
        if has_finally:
            self._continue_stack.append(local_conts)
            self._break_stack.append(local_brks)
        try:
            body_exc: list[_State] = [st.copy()]
            self._exc_stack.append(body_exc)
            try:
                body_st = self._visit_block(node.body, st.copy(), scope, fn_st=fn_st)
                body_exc.append(body_st.copy())
            finally:
                self._exc_stack.pop()
            except_entry = _merge_all_states(body_exc)
            if not node.handlers:
                self._record_exc_state(except_entry)

            if node.orelse and not _stmts_terminate(node.body):
                orelse_exc: list[_State] = [body_st.copy()]
                self._exc_stack.append(orelse_exc)
                try:
                    body_st = self._visit_block(node.orelse, body_st, scope, fn_st=fn_st)
                    orelse_exc.append(body_st.copy())
                finally:
                    self._exc_stack.pop()
                orelse_merged = _merge_all_states(orelse_exc)
                self._record_exc_state(orelse_merged)
            else:
                orelse_merged = None

            live: list[_State] = []
            if not _stmts_terminate(node.body) and not _stmts_terminate(node.orelse):
                live.append(body_st)

            handler_excs: list[_State] = []
            for handler in node.handlers:
                h_st = except_entry.copy()
                if handler.name:
                    h_st.env[handler.name] = _UNKNOWN
                h_exc: list[_State] = [h_st.copy()]
                self._exc_stack.append(h_exc)
                try:
                    h_st = self._visit_block(handler.body, h_st, scope, fn_st=fn_st)
                    h_exc.append(h_st.copy())
                finally:
                    self._exc_stack.pop()
                h_merged = _merge_all_states(h_exc)
                handler_excs.append(h_merged)
                self._record_exc_state(h_merged)
                if not _stmts_terminate(handler.body):
                    live.append(h_st)
        finally:
            if has_finally:
                self._continue_stack.pop()
                self._break_stack.pop()

        merged = _merge_all_states(live) if live else except_entry.copy()
        if has_finally:
            # `finally` executes on normal completion, on any unhandled exception from try/else/except,
            # AND on any `continue`/`break` leaving the try/except/else blocks.
            fin_inputs = [merged, except_entry, *handler_excs]
            if orelse_merged is not None:
                fin_inputs.append(orelse_merged)
            if local_conts:
                fin_inputs.extend(local_conts)
            if local_brks:
                fin_inputs.extend(local_brks)
            fin_mark = len(self.uncovered)
            merged = self._visit_block(
                node.finalbody, _merge_all_states(fin_inputs), scope, fn_st=fn_st
            )
            self._record_exc_state(merged)
            if local_conts and self._continue_stack:
                cont_mark = len(self.uncovered)
                cont_after = self._visit_block(
                    node.finalbody, _merge_all_states(local_conts), scope, fn_st=fn_st
                )
                del self.uncovered[cont_mark:]
                self._continue_stack[-1].append(cont_after)
            if local_brks and self._break_stack:
                brk_mark = len(self.uncovered)
                brk_after = self._visit_block(
                    node.finalbody, _merge_all_states(local_brks), scope, fn_st=fn_st
                )
                del self.uncovered[brk_mark:]
                self._break_stack[-1].append(brk_after)
            _ = fin_mark
        return merged

    def _visit_func(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        st: _State,
        scope: str,
        fn_st: _State | None = None,
    ) -> None:
        for dec in node.decorator_list:
            self._visit_expr(dec, st, scope, fn_st=fn_st)
        for default in (
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ):
            self._visit_expr(default, st, scope, fn_st=fn_st)
        child = (fn_st or st).copy()
        for name, binding in self._deferred_spawns.items():
            child.env[name] = _merge_binding(child.env.get(name, _UNKNOWN), binding)
        defaults_map = _param_defaults_map(node.args)
        for name in _arg_names(node.args):
            if name in defaults_map:
                default_b = _resolve_expr_binding(defaults_map[name], st)
                child.env[name] = default_b if _is_spawn_target_binding(default_b) else _UNKNOWN
            else:
                child.env[name] = _UNKNOWN
        child_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
        saved_exc, saved_cont, saved_brk = self._exc_stack, self._continue_stack, self._break_stack
        self._exc_stack, self._continue_stack, self._break_stack = [], [], []
        try:
            self._visit_block(node.body, child, child_scope)
        finally:
            self._exc_stack, self._continue_stack, self._break_stack = saved_exc, saved_cont, saved_brk
        if (
            (self.module_name, node.name) not in _APPROVED_KWARGS_HELPERS
            and (self.module_name, node.name) not in _APPROVED_MERGE_KWARGS_HELPERS
            and (self.module_name, node.name) not in _APPROVED_PASSTHROUGH_KWARGS_HELPERS
            and (self.module_name, node.name) not in _APPROVED_FLAGS_HELPERS
        ):
            st.env[node.name] = _UNKNOWN

    def _visit_delete(self, stmt: ast.Delete, st: _State) -> None:
        for tgt in stmt.targets:
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                if not _is_non_cf_const_str(tgt.slice):
                    self._update_dict_state(tgt.value.id, st, safe=False)
            elif isinstance(tgt, ast.Name):
                st.env[tgt.id] = _UNKNOWN

    def _visit_loop(
        self,
        stmt: ast.For | ast.AsyncFor | ast.While,
        st: _State,
        scope: str,
        fn_st: _State | None = None,
    ) -> _State:
        def _run_iter(entry: _State) -> tuple[_State, list[_State], list[_State]]:
            conts: list[_State] = []
            brks: list[_State] = []
            self._continue_stack.append(conts)
            self._break_stack.append(brks)
            try:
                if isinstance(stmt, ast.While):
                    self._visit_expr(stmt.test, entry, scope, fn_st=fn_st)
                    end_st = self._visit_block(stmt.body, entry.copy(), scope, fn_st=fn_st)
                else:
                    self._visit_expr(stmt.iter, entry, scope, fn_st=fn_st)
                    b_st = entry.copy()
                    _bind_target_unknown(stmt.target, b_st.env)
                    end_st = self._visit_block(stmt.body, b_st, scope, fn_st=fn_st)
            finally:
                self._continue_stack.pop()
                self._break_stack.pop()
            return end_st, conts, brks

        mark = len(self.uncovered)
        loop_entry = st.copy()
        all_breaks: list[_State] = []
        # True fixed-point iteration over back-edge (normal fallthrough + all `continue` edges)
        # with dynamic limit covering variables introduced inside the loop body.
        iters = 0
        converged = False
        while iters < max(128, len(loop_entry.env) * 4 + 64):
            iters += 1
            del self.uncovered[mark:]
            body_end, conts, brks = _run_iter(loop_entry.copy())
            all_breaks = brks
            back_edges = [loop_entry]
            if not _stmts_terminate(stmt.body):
                back_edges.append(body_end)
            back_edges.extend(conts)
            next_entry = _merge_all_states(back_edges)
            if _state_signature(next_entry) == _state_signature(loop_entry):
                loop_entry = next_entry
                converged = True
                break
            loop_entry = next_entry
        if not converged:
            # Conservative widening fallback: collapse all dict aliases together and mark all
            # dicts unsafe so any in-loop mutation invalidates every potentially aliased dict.
            widened = loop_entry.copy()
            any_conflict = any(info.conflict for info in widened.dicts.values())
            for did in list(widened.dicts):
                widened.dicts[did] = _DictInfo(safe=False, conflict=any_conflict)
            collapsed_ids = frozenset(widened.dicts) | {_UNSAFE_DICT_ID}
            for k, b in list(widened.env.items()):
                if b[0] == "dict_refs":
                    widened.env[k] = ("dict_refs", collapsed_ids)
                elif not _is_spawn_target_binding(b):
                    widened.env[k] = _UNKNOWN
            del self.uncovered[mark:]
            _body_end, _conts, all_breaks = _run_iter(widened.copy())
            loop_entry = widened

        normal_exit = (
            self._visit_block(stmt.orelse, loop_entry.copy(), scope, fn_st=fn_st)
            if stmt.orelse
            else loop_entry
        )
        return _merge_all_states([normal_exit, *all_breaks]) if all_breaks else normal_exit

    def _visit_with(
        self,
        stmt: ast.With | ast.AsyncWith,
        st: _State,
        scope: str,
        fn_st: _State | None = None,
    ) -> _State:
        for item in stmt.items:
            self._visit_expr(item.context_expr, st, scope, fn_st=fn_st)
            if item.optional_vars is not None:
                _bind_target_unknown(item.optional_vars, st.env)
        return self._visit_block(stmt.body, st, scope, fn_st=fn_st)

    def _visit_match(
        self, stmt: ast.Match, st: _State, scope: str, fn_st: _State | None = None
    ) -> _State:
        self._visit_expr(stmt.subject, st, scope, fn_st=fn_st)
        live: list[_State] = []
        if not _match_is_exhaustive(stmt):
            live.append(st.copy())
        for case in stmt.cases:
            c_st = st.copy()
            for node in ast.walk(case.pattern):
                if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                    c_st.env[node.name] = _UNKNOWN
                elif isinstance(node, ast.MatchMapping) and node.rest:
                    c_st.env[node.rest] = _UNKNOWN
            if case.guard is not None:
                self._visit_expr(case.guard, c_st, scope, fn_st=fn_st)
            c_st = self._visit_block(case.body, c_st, scope, fn_st=fn_st)
            if not _stmts_terminate(case.body):
                live.append(c_st)
        if not live:
            return st.copy()
        merged = live[0]
        for other in live[1:]:
            merged = _merge_states(merged, other)
        return merged

    def _visit_ann_assign(
        self, stmt: ast.AnnAssign, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        if stmt.value is not None:
            self._visit_expr(stmt.value, st, scope, fn_st=fn_st)
            if isinstance(stmt.target, ast.Name):
                st.env[stmt.target.id] = self._eval_rhs_binding(stmt.value, st, scope)
        elif isinstance(stmt.target, ast.Name):
            st.env[stmt.target.id] = _UNKNOWN

    def _visit_class(
        self, stmt: ast.ClassDef, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        for expr in (*stmt.decorator_list, *stmt.bases, *(kw.value for kw in stmt.keywords)):
            self._visit_expr(expr, st, scope, fn_st=fn_st)
        child_scope = f"{scope}.{stmt.name}" if scope != "<module>" else stmt.name
        enclosing = fn_st or st
        self._visit_block(stmt.body, st.copy(), child_scope, fn_st=enclosing)
        st.env[stmt.name] = _UNKNOWN

    def _visit_stmt(
        self, stmt: ast.stmt, st: _State, scope: str, fn_st: _State | None = None
    ) -> _State:
        if isinstance(stmt, ast.If):
            return self._visit_if(stmt, st, scope, fn_st=fn_st)
        if isinstance(stmt, ast.Try) or (_TRY_STAR is not None and isinstance(stmt, _TRY_STAR)):
            return self._visit_try(stmt, st, scope, fn_st=fn_st)
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            return self._visit_loop(stmt, st, scope, fn_st=fn_st)
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return self._visit_with(stmt, st, scope, fn_st=fn_st)
        if isinstance(stmt, ast.Match):
            return self._visit_match(stmt, st, scope, fn_st=fn_st)
        if isinstance(stmt, ast.Break):
            if self._break_stack:
                self._break_stack[-1].append(st.copy())
            return st
        if isinstance(stmt, ast.Continue):
            if self._continue_stack:
                self._continue_stack[-1].append(st.copy())
            return st
        self._visit_simple_stmt(stmt, st, scope, fn_st=fn_st)
        self._record_exc_state(st)
        return st

    def _visit_simple_stmt(
        self, stmt: ast.stmt, st: _State, scope: str, fn_st: _State | None = None
    ) -> None:
        if isinstance(stmt, ast.Import):
            self._apply_import(stmt, st)
        elif isinstance(stmt, ast.ImportFrom):
            self._apply_import_from(stmt, st)
        elif isinstance(stmt, ast.Assign):
            self._visit_assign(stmt, st, scope, fn_st=fn_st)
        elif isinstance(stmt, ast.AugAssign):
            self._visit_aug_assign(stmt, st, scope, fn_st=fn_st)
        elif isinstance(stmt, ast.AnnAssign):
            self._visit_ann_assign(stmt, st, scope, fn_st=fn_st)
        elif isinstance(stmt, ast.Delete):
            self._visit_delete(stmt, st)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._visit_func(stmt, st, scope, fn_st=fn_st)
        elif isinstance(stmt, ast.ClassDef):
            self._visit_class(stmt, st, scope, fn_st=fn_st)
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    self._visit_expr(child, st, scope, fn_st=fn_st)

    def _visit_block(
        self, stmts: list[ast.stmt], st: _State, scope: str, fn_st: _State | None = None
    ) -> _State:
        for stmt in stmts:
            st = self._visit_stmt(stmt, st, scope, fn_st=fn_st)
        return st


def _guarded_source_files() -> list[Path]:
    files: list[Path] = []
    for subdir in ("serve", "strata_control", "strata_cli"):
        for path in sorted((TERMINAL_DIR / subdir).rglob("*.py")):
            if path.name.startswith(".") or path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            files.append(path)
    for top in ("polystrata.py", "strata.py"):
        candidate = TERMINAL_DIR / top
        if candidate.is_file():
            files.append(candidate)
    return files


def _module_name_for_path(path: Path) -> str:
    rel = path.relative_to(TERMINAL_DIR).with_suffix("")
    parts = rel.parts[:-1] if len(rel.parts) > 1 and rel.parts[-1] == "__init__" else rel.parts
    return ".".join(parts)


def _scan_tree_for_uncovered_spawns(
    tree: ast.Module, *, module_name: str = "strata_control._synthetic", rel_path: str = ""
) -> list[tuple[int, str, str]]:
    return [
        (lineno, scope, attr)
        for lineno, scope, attr, _node in _FlowSpawnScanner(module_name, rel_path).scan_module(tree)
    ]


def _find_func(tree: ast.Module, qualname: str) -> ast.FunctionDef:
    parts = qualname.split(".")
    container: list[ast.stmt] = tree.body
    for part in parts[:-1]:
        cls = next(n for n in container if isinstance(n, ast.ClassDef) and n.name == part)
        container = cls.body
    return next(n for n in container if isinstance(n, ast.FunctionDef) and n.name == parts[-1])


def _is_os_name_check(expr: ast.expr, op_type: type[ast.cmpop], value: str) -> bool:
    return (
        isinstance(expr, ast.Compare)
        and isinstance(expr.left, ast.Attribute)
        and isinstance(expr.left.value, ast.Name)
        and expr.left.value.id == "os"
        and expr.left.attr == "name"
        and len(expr.ops) == 1
        and isinstance(expr.ops[0], op_type)
        and len(expr.comparators) == 1
        and isinstance(expr.comparators[0], ast.Constant)
        and expr.comparators[0].value == value
    )


def _is_windows_name(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Name) and expr.id == "WINDOWS"


def _is_not_windows(expr: ast.expr) -> bool:
    return isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not) and _is_windows_name(expr.operand)


def _is_sys_platform_eq(expr: ast.expr, value: str) -> bool:
    return (
        isinstance(expr, ast.Compare)
        and isinstance(expr.left, ast.Attribute)
        and isinstance(expr.left.value, ast.Name)
        and expr.left.value.id == "sys"
        and expr.left.attr == "platform"
        and len(expr.ops) == 1
        and isinstance(expr.ops[0], ast.Eq)
        and len(expr.comparators) == 1
        and isinstance(expr.comparators[0], ast.Constant)
        and expr.comparators[0].value == value
    )


def _is_not_linux_startswith(expr: ast.expr) -> bool:
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        return any(_is_not_linux_startswith(v) for v in expr.values)
    if not (isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not)):
        return False
    inner = expr.operand
    return (
        isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Attribute)
        and inner.func.attr == "startswith"
        and isinstance(inner.func.value, ast.Attribute)
        and isinstance(inner.func.value.value, ast.Name)
        and inner.func.value.value.id == "sys"
        and inner.func.value.attr == "platform"
        and len(inner.args) == 1
        and isinstance(inner.args[0], ast.Constant)
        and inner.args[0].value == "linux"
    )


def _call_ids_in(stmts: list[ast.stmt]) -> set[int]:
    return {id(n) for stmt in stmts for n in ast.walk(stmt) if isinstance(n, ast.Call)}


def _allowed_nodes_for_file(rel: str, tree: ast.Module) -> dict[tuple[str, str], set[int]]:
    """Return exact AST Call node IDs exempted inside verified POSIX/macOS/Linux/editor branches.

    Because exemptions are bound to exact AST nodes inside the verified branch (not just counts per
    function), moving ``windows_no_window_kwargs()`` out of a Windows branch into a POSIX branch
    immediately triggers an offender failure.
    """
    out: dict[tuple[str, str], set[int]] = {}

    if rel == "terminal/serve/winjob.py":
        fn = _find_func(tree, "start_contained")
        guards = [s for s in fn.body if isinstance(s, ast.If) and _is_os_name_check(s.test, ast.NotEq, "nt") and _stmts_terminate(s.body)]
        assert len(guards) == 1, "serve/winjob.py:start_contained missing terminating `if os.name != 'nt':`"
        out[("start_contained", "Popen")] = _call_ids_in(guards[0].body)

    elif rel == "terminal/serve/lifeline.py":
        fn = _find_func(tree, "_start_token")
        idx = next(
            (i for i, s in enumerate(fn.body) if isinstance(s, ast.If) and _is_os_name_check(s.test, ast.Eq, "nt") and _stmts_terminate(s.body)),
            None,
        )
        assert idx is not None, "serve/lifeline.py:_start_token missing terminating `if os.name == 'nt':` guard"
        out[("_start_token", "run")] = _call_ids_in(fn.body[idx + 1 :])

    elif rel == "terminal/serve/lastrun.py":
        begin_fn = _find_func(tree, "begin")
        linux_guards = [
            s for s in ast.walk(begin_fn) if isinstance(s, ast.If) and _is_not_linux_startswith(s.test) and _stmts_terminate(s.body)
        ]
        assert len(linux_guards) == 1, "serve/lastrun.py:begin missing Linux-only guard"
        out[("oomd_killed_since", "run")] = _call_ids_in(_find_func(tree, "oomd_killed_since").body)

    elif rel == "terminal/serve/telemetry.py":
        # Verify _Metal(...) is only instantiated inside `if sys.platform == "darwin":`
        metal_calls_all = [
            n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_Metal"
        ]
        metal_calls_darwin = [
            n
            for s in ast.walk(tree)
            if isinstance(s, ast.If) and _is_sys_platform_eq(s.test, "darwin")
            for stmt in s.body
            for n in ast.walk(stmt)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_Metal"
        ]
        assert metal_calls_all and len(metal_calls_all) == len(metal_calls_darwin), "serve/telemetry.py:_Metal must only be instantiated under darwin"
        out[("_Metal._ioreg", "run")] = _call_ids_in(_find_func(tree, "_Metal._ioreg").body)

        topo_fn = _find_func(tree, "_cpu_topology")
        darwin_ifs = [s for s in ast.walk(topo_fn) if isinstance(s, ast.If) and _is_sys_platform_eq(s.test, "darwin")]
        assert len(darwin_ifs) == 1, "serve/telemetry.py:_cpu_topology missing darwin guard"
        out[("_cpu_topology", "run")] = _call_ids_in(darwin_ifs[0].body)

    elif rel == "terminal/strata_control/engine_component.py":
        fn = _find_func(tree, "hip_archs_from_pci")
        lspci_ifs = [
            s
            for s in fn.body
            if isinstance(s, ast.If)
            and isinstance(s.test, ast.BoolOp)
            and isinstance(s.test.op, ast.And)
            and any(_is_os_name_check(v, ast.NotEq, "nt") for v in s.test.values)
        ]
        assert len(lspci_ifs) == 1, "strata_control/engine_component.py:hip_archs_from_pci missing `os.name != 'nt'` guard"
        out[("hip_archs_from_pci", "run")] = _call_ids_in(lspci_ifs[0].body)

    elif rel == "terminal/strata_control/mac_fit.py":
        out[("_sysctl", "run")] = _call_ids_in(_find_func(tree, "_sysctl").body)
        mac_info_ids = _call_ids_in(_find_func(tree, "mac_info").body)
        out[("mac_info", "run")] = mac_info_ids
        out[("mac_info", "alias:run")] = mac_info_ids
        out[("probe_gpu_cores", "run")] = _call_ids_in(_find_func(tree, "probe_gpu_cores").body)

    elif rel == "terminal/strata_control/procs.py":
        fn = _find_func(tree, "start_token")
        idx = next(
            (i for i, s in enumerate(fn.body) if isinstance(s, ast.If) and _is_windows_name(s.test) and _stmts_terminate(s.body)),
            None,
        )
        assert idx is not None, "strata_control/procs.py:start_token missing terminating `if WINDOWS:` guard"
        out[("start_token", "run")] = _call_ids_in(fn.body[idx + 1 :])

        cmd_fn = _find_func(tree, "command_line")
        posix_ifs = [s for s in cmd_fn.body if isinstance(s, ast.If) and _is_not_windows(s.test)]
        assert len(posix_ifs) == 1, "strata_control/procs.py:command_line missing `if not WINDOWS:` guard"
        out[("command_line", "run")] = _call_ids_in(posix_ifs[0].body)

    elif rel == "terminal/strata_control/profiles.py":
        out[("edit", "run")] = _call_ids_in(_find_func(tree, "edit").body)

    elif rel == "terminal/strata_control/recipes.py":
        out[("edit", "run")] = _call_ids_in(_find_func(tree, "edit").body)

    elif rel == "terminal/strata_control/runtime.py":
        fn = _find_func(tree, "Host._launch")
        win_ifs = [
            s
            for s in ast.walk(fn)
            if isinstance(s, ast.If) and _is_windows_name(s.test) and s.orelse and _call_ids_in(s.orelse)
        ]
        assert len(win_ifs) == 1, "strata_control/runtime.py:Host._launch missing `if WINDOWS: ... else:` split"
        # ONLY the POSIX `orelse` branch is exempted; any uncovered call in `body` (Windows) fails!
        out[("Host._launch", "Popen")] = _call_ids_in(win_ifs[0].orelse)

    elif rel == "terminal/strata_control/time_skip.py":
        fn = _find_func(tree, "_run_shell")
        guards = [s for s in fn.body if isinstance(s, ast.If) and _is_os_name_check(s.test, ast.NotEq, "nt") and _stmts_terminate(s.body)]
        assert len(guards) == 1, "strata_control/time_skip.py:_run_shell missing terminating `if os.name != 'nt':`"
        # ONLY the POSIX `if os.name != "nt":` body is exempted; Windows Popen/taskkill below are never exempted!
        out[("_run_shell", "run")] = _call_ids_in(guards[0].body)

    elif rel == "terminal/strata_control/tune_engine.py":
        fn = _find_func(tree, "process_tree_peak_mib")
        idx = next(
            (i for i, s in enumerate(fn.body) if isinstance(s, ast.If) and _is_os_name_check(s.test, ast.Eq, "nt") and _stmts_terminate(s.body)),
            None,
        )
        assert idx is not None, "strata_control/tune_engine.py:process_tree_peak_mib missing terminating `if os.name == 'nt':`"
        out[("process_tree_peak_mib", "run")] = _call_ids_in(fn.body[idx + 1 :])

    elif rel == "terminal/strata_control/tune_machine.py":
        fn = _find_func(tree, "memory")
        darwin_ifs = [s for s in ast.walk(fn) if isinstance(s, ast.If) and _is_sys_platform_eq(s.test, "darwin")]
        assert len(darwin_ifs) == 1, "strata_control/tune_machine.py:memory missing `elif sys.platform == 'darwin':`"
        out[("memory", "run")] = _call_ids_in(darwin_ifs[0].body)

    elif rel == "terminal/strata_cli/handover.py":
        fn = _find_func(tree, "maybe_hand_over")
        posix_ifs = [
            s for s in fn.body if isinstance(s, ast.If) and _is_os_name_check(s.test, ast.NotEq, "nt") and _stmts_terminate(s.body)
        ]
        assert len(posix_ifs) == 1, "strata_cli/handover.py:maybe_hand_over missing terminating `if os.name != 'nt':`"
        out[("maybe_hand_over", "os.execve")] = _call_ids_in(posix_ifs[0].body)

    elif rel == "terminal/strata_cli/launch/access.py":
        fn = _find_func(tree, "cloudflared_procs")
        win_ifs = [s for s in ast.walk(fn) if isinstance(s, ast.If) and _is_windows_name(s.test) and s.orelse]
        assert len(win_ifs) == 1, "strata_cli/launch/access.py:cloudflared_procs missing `if WINDOWS: ... else:` split"
        # ONLY the POSIX `orelse` branch is exempted; Windows powershell call in `body` is never exempted!
        out[("cloudflared_procs", "run")] = _call_ids_in(win_ifs[0].orelse)

    return out


def _audit_source_tree(
    rel: str, tree: ast.Module, mod_name: str
) -> tuple[list[str], Counter[tuple[str, str, str]]]:
    """Audit one parsed module against branch-bound allowlist exemptions."""
    allowed_nodes = _allowed_nodes_for_file(rel, tree)
    counts: Counter[tuple[str, str, str]] = Counter()
    offenders: list[str] = []
    for lineno, scope, attr, call_node in _FlowSpawnScanner(mod_name, rel).scan_module(tree):
        key = (rel, scope, attr)
        exempt_ids = allowed_nodes.get((scope, attr), set())
        allowed = POSIX_OR_GUI_SUBPROCESS_ALLOWLIST.get(key)
        if allowed is not None and id(call_node) in exempt_ids:
            counts[key] += 1
            if counts[key] > allowed[0]:
                offenders.append(f"{rel}:{lineno} [{scope}] {attr} exceeds allowlist count {allowed[0]}")
        else:
            offenders.append(
                f"{rel}:{lineno} [{scope}] {attr} missing CREATE_NO_WINDOW "
                "(pass **windows_no_window_kwargs() or merge_windows_no_window_kwargs() "
                "from strata_control.childenv)"
            )
    return offenders, counts


class WindowsNoWindowGuardTest(unittest.TestCase):
    def test_all_windows_reachable_subprocess_calls_set_create_no_window(self) -> None:
        """Every Windows-reachable subprocess/pool call under terminal/ must pass CREATE_NO_WINDOW."""
        actual_counts: Counter[tuple[str, str, str]] = Counter()
        offenders: list[str] = []

        scanned = _guarded_source_files()
        self.assertGreater(len(scanned), 100)

        for path in scanned:
            rel = path.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            mod_name = _module_name_for_path(path)
            file_offenders, file_counts = _audit_source_tree(rel, tree, mod_name)
            offenders.extend(file_offenders)
            actual_counts.update(file_counts)

        stale: list[str] = []
        for key, (expected, _reason) in sorted(POSIX_OR_GUI_SUBPROCESS_ALLOWLIST.items()):
            seen = actual_counts.get(key, 0)
            if seen != expected:
                rel, scope, attr = key
                stale.append(
                    f"{rel} [{scope}] {attr}: allowlist expects {expected} uncovered call(s), saw {seen}"
                )

        self.assertEqual(
            offenders,
            [],
            "Windows-reachable subprocess/pool call(s) missing CREATE_NO_WINDOW:\n"
            + "\n".join(offenders),
        )
        self.assertEqual(
            stale,
            [],
            "Update POSIX_OR_GUI_SUBPROCESS_ALLOWLIST in test_windows_no_window_guard.py:\n"
            + "\n".join(stale),
        )

    def test_wrappers_never_use_setdefault_for_creationflags(self) -> None:
        """Wrappers (server.popen, lifeline.popen, winjob.start_contained) must OR flags, never setdefault."""
        for rel in ("serve/server.py", "serve/lifeline.py", "serve/winjob.py"):
            tree = ast.parse((TERMINAL_DIR / rel).read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setdefault"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "creationflags"
                ):
                    self.fail(f"{rel}:{node.lineno} uses setdefault('creationflags', ...), which drops CREATE_NO_WINDOW")

    def test_branch_swapped_windows_regressions_are_caught(self) -> None:
        """Moving windows_no_window_kwargs from the Windows branch to the POSIX branch must fail the guard."""
        cases = [
            (
                "terminal/strata_control/runtime.py",
                "strata_control.runtime",
                "stderr=subprocess.STDOUT, close_fds=True, env=child_env,\n                                                  **windows_no_window_kwargs())",
                "stderr=subprocess.STDOUT, close_fds=True, env=child_env)",
                "pass_fds=(reader,), start_new_session=True, env=child_env)",
                "pass_fds=(reader,), start_new_session=True, env=child_env, **windows_no_window_kwargs())",
            ),
            (
                "terminal/strata_cli/launch/access.py",
                "strata_cli.launch.access",
                'capture_output=True, text=True, errors="replace", timeout=15, **windows_no_window_kwargs()).stdout',
                'capture_output=True, text=True, errors="replace", timeout=15).stdout',
                'text = subprocess.run(["ps", "-axo", "pid=,comm=,args="], capture_output=True, text=True, errors="replace", timeout=5).stdout',
                'text = subprocess.run(["ps", "-axo", "pid=,comm=,args="], capture_output=True, text=True, errors="replace", timeout=5, **windows_no_window_kwargs()).stdout',
            ),
            (
                "terminal/strata_control/time_skip.py",
                "strata_control.time_skip",
                'text=True, errors="replace", env=env, **windows_no_window_kwargs()) as process:',
                'text=True, errors="replace", env=env) as process:',
                "timeout=timeout, env=env)",
                "timeout=timeout, env=env, **windows_no_window_kwargs())",
            ),
        ]
        for rel, mod_name, win_old, win_new, posix_old, posix_new in cases:
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(win_old, src, rel)
            self.assertIn(posix_old, src, rel)
            mutated = src.replace(win_old, win_new, 1).replace(posix_old, posix_new, 1)
            offenders, _counts = _audit_source_tree(rel, ast.parse(mutated, filename=rel), mod_name)
            self.assertTrue(
                offenders,
                f"Branch-swapped Windows regression in {rel} was not caught by branch-bound guard",
            )

    def test_ast_guard_catches_bypasses_and_accepts_approved_patterns(self) -> None:
        """Self-test flow sensitivity, dict aliasing, named-dict conflicts, try/loop paths, late imports, and idioms."""
        bad_source = """
import asyncio
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from subprocess import Popen as SPopen, call, check_call, check_output
from strata_control import childenv
from strata_control.childenv import (
    merge_windows_no_window_kwargs as merge_kw,
    windows_no_window_flags as win_flags,
    windows_no_window_kwargs as win_kw,
    windows_passthrough_kwargs as passthrough_kw,
)

def late_import_alias_bypass(cmd):
    return sp.check_output(cmd)

late_runner = None
def late_import_after_placeholder(cmd):
    return late_runner(cmd)

import subprocess as sp
from subprocess import run as late_runner

async def bad_calls(cond, fake_obj, injected_runner, key, mutator, mode):
    subprocess.run(["nvidia-smi"])
    subprocess.Popen(["python", "-m", "http.server"])
    sp.run(["cmd"], creationflags=0)
    SPopen(["cmd"], creationflags=0x00000200)
    call(["cmd"], creationflags=subprocess.DETACHED_PROCESS)
    check_call(["cmd"], creationflags=0x00000008 | 0x08000000)
    check_output(["cmd"])
    kw1 = {"timeout": 5}
    subprocess.run(["cmd"], **kw1)
    kw2 = {"creationflags": 0x00000200}
    subprocess.run(["cmd"], **kw2)
    os.system("echo hi")
    # Overwrite invalidation & dict key overwrite
    kw3 = childenv.windows_no_window_kwargs()
    kw3["creationflags"] = 0
    subprocess.run(["cmd"], **kw3)
    subprocess.run(["cmd"], **{**childenv.windows_no_window_kwargs(), "creationflags": 0})
    # Dict alias mutations: direct, chained, conditional, arg-eval-before-spawn, key/popitem/AugAssign
    kw_a = childenv.windows_no_window_kwargs()
    alias = kw_a
    alias.clear()
    subprocess.run(["cmd"], **kw_a)
    kw_chain = alias_chain = childenv.windows_no_window_kwargs()
    alias_chain.clear()
    subprocess.run(["cmd"], **kw_chain)
    kw_cond = childenv.windows_no_window_kwargs()
    alias_cond = kw_cond if cond else {}
    subprocess.run(["cmd"], **alias_cond)
    alias_cond.clear()
    subprocess.run(["cmd"], **kw_cond)
    kw_ior = alias_ior = childenv.windows_no_window_kwargs()
    alias_ior |= {"creationflags": 0}
    subprocess.run(["cmd"], **kw_ior)
    kw_match = fake_obj
    match mode:
        case "win":
            kw_match = childenv.windows_no_window_kwargs()
    subprocess.run(["cmd"], **kw_match)
    kw_arg = childenv.windows_no_window_kwargs()
    subprocess.run(mutator(kw_arg), **kw_arg)
    kw_b = childenv.windows_no_window_kwargs()
    kw_b["creationflags"] &= 0
    subprocess.run(["cmd"], **kw_b)
    kw_c = childenv.windows_no_window_kwargs()
    kw_c[key] = 0
    subprocess.run(["cmd"], **kw_c)
    kw_d = childenv.windows_no_window_kwargs()
    kw_d.popitem()
    subprocess.run(["cmd"], **kw_d)
    kw_e = childenv.windows_no_window_kwargs()
    mutator(kw_e)
    subprocess.run(["cmd"], **kw_e)
    # Conditional initialization (not safe in else branch)
    kw4 = {}
    if cond:
        kw4 = childenv.windows_no_window_kwargs()
    subprocess.run(["cmd"], **kw4)
    # Shadowed constant, fake helper, platform overrides (kw, positional, **kwargs)
    CREATE_NO_WINDOW = 0
    subprocess.run(["cmd"], creationflags=CREATE_NO_WINDOW)
    subprocess.run(["cmd"], **fake_obj.windows_no_window_kwargs())
    subprocess.run(["cmd"], **win_kw(platform="linux"))
    subprocess.Popen(["cmd"], creationflags=win_flags(0, "linux"))
    subprocess.Popen(["cmd"], creationflags=win_flags(**{"platform": "linux"}))
    subprocess.Popen(["cmd"], **merge_kw({}, 0, "linux"))
    subprocess.Popen(["cmd"], **merge_kw({"creationflags": subprocess.DETACHED_PROCESS}))
    # Named dictionary, aliased dict, and conditional dict smuggling conflicting flags into merge helper
    named_bad = {"creationflags": subprocess.CREATE_NEW_CONSOLE}
    subprocess.run(["cmd"], **merge_kw(named_bad))
    aliased_bad = {}
    aliased_ref = aliased_bad
    aliased_ref["creationflags"] = subprocess.DETACHED_PROCESS
    subprocess.run(["cmd"], **merge_kw(aliased_bad))
    cond_bad_dict = {}
    if cond:
        cond_bad_dict["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    subprocess.run(["cmd"], **merge_kw(cond_bad_dict))
    ctor_bad = dict(creationflags=subprocess.CREATE_NEW_CONSOLE)
    subprocess.run(["cmd"], **merge_kw(ctor_bad))
    cond_lit_bad = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if cond else {}
    subprocess.run(["cmd"], **merge_kw(cond_lit_bad))
    mixed_base = childenv.windows_no_window_kwargs()
    mixed_cond = mixed_base if cond else dict(creationflags=subprocess.CREATE_NEW_CONSOLE)
    subprocess.run(["cmd"], **merge_kw(mixed_cond))
    subprocess.run(["cmd"], creationflags=win_flags(mixed_cond["creationflags"]))
    subprocess.run(["cmd"], creationflags=win_flags() | named_bad["creationflags"])
    subprocess.run(["cmd"], creationflags=win_flags() | fake_obj)
    # windows_passthrough_kwargs used outside approved foreground CLI passthrough scopes
    subprocess.run(["cmd"], **passthrough_kw())
    # Exception handler using kwargs cleared inside try (direct, conditional raise, nested re-raise, and finally)
    kw_try = childenv.windows_no_window_kwargs()
    try:
        kw_try.pop("creationflags")
        raise OSError
    except OSError:
        subprocess.run(["cmd"], **kw_try)
    kw_cond_try = childenv.windows_no_window_kwargs()
    try:
        if cond:
            kw_cond_try.clear()
            raise OSError
    except OSError:
        subprocess.run(["cmd"], **kw_cond_try)
    kw_reraise = childenv.windows_no_window_kwargs()
    try:
        try:
            raise ValueError
        except ValueError:
            kw_reraise.clear()
            raise
    except ValueError:
        subprocess.run(["cmd"], **kw_reraise)
    kw_fin = childenv.windows_no_window_kwargs()
    try:
        kw_fin.clear()
        fake_obj()
        kw_fin = childenv.windows_no_window_kwargs()
    finally:
        subprocess.run(["cmd"], **kw_fin)
    # Loop reusing kwargs cleared on previous iteration, conditional continue, finally+continue/break, and 17-step chain
    kw_loop = childenv.windows_no_window_kwargs()
    for _ in range(2):
        subprocess.run(["cmd"], **kw_loop)
        kw_loop.clear()
    kw_cont = childenv.windows_no_window_kwargs()
    for i in range(2):
        subprocess.run(["cmd"], **kw_cont)
        if i == 0:
            kw_cont.clear()
            continue
    kw_fin_cont = childenv.windows_no_window_kwargs()
    for i in range(2):
        subprocess.run(["cmd"], **kw_fin_cont)
        try:
            if i == 0:
                continue
        finally:
            kw_fin_cont.clear()
        kw_fin_cont["creationflags"] = win_flags()
    kw_fin_brk = childenv.windows_no_window_kwargs()
    for i in range(2):
        try:
            if i == 0:
                break
        finally:
            kw_fin_brk.clear()
        kw_fin_brk["creationflags"] = win_flags()
    subprocess.run(["cmd"], **kw_fin_brk)
    kw_brk = childenv.windows_no_window_kwargs()
    for i in range(2):
        if i == 0:
            kw_brk.clear()
            break
    subprocess.run(["cmd"], **kw_brk)
    a_chain = childenv.windows_no_window_kwargs()
    b_chain = childenv.windows_no_window_kwargs()
    c_chain = {}
    for _ in range(3):
        subprocess.run(["cmd"], **a_chain)
        a_chain = b_chain
        b_chain = c_chain
    # Hidden, conditional, BoolOp+shift, and branch conflicting flags
    bad_flag = 0x00000008
    subprocess.run(["cmd"], creationflags=bad_flag | 0x08000000)
    cond_flag = subprocess.CREATE_NEW_CONSOLE if cond else 0
    subprocess.run(["cmd"], **childenv.windows_no_window_kwargs(cond_flag))
    subprocess.run(["cmd"], **childenv.windows_no_window_kwargs((cond and 1 or 0) << 4))
    branch_flag = 0
    if cond:
        branch_flag = subprocess.CREATE_NEW_CONSOLE
    subprocess.run(["cmd"], **childenv.windows_no_window_kwargs(branch_flag))
    # Chained method call & AugAssign invalidation
    subprocess.run(["cmd"]).stdout.strip()
    fl = 0x08000000
    fl |= 0x00000008
    subprocess.run(["cmd"], creationflags=fl)
    fl2 = 0x08000000
    fl2 &= 0
    subprocess.run(["cmd"], creationflags=fl2)
    # Callable & module aliases: direct, tuple-unpacked, BoolOp, conditional, non-exhaustive match
    runner = subprocess.run
    runner(["cmd"])
    runner2, _ = subprocess.Popen, None
    runner2(["cmd"])
    runner3 = injected_runner or subprocess.run
    runner3(["cmd"])
    runner4 = injected_runner
    if cond:
        runner4 = subprocess.run
    runner4(["cmd"])
    sp_alias = injected_runner or subprocess
    sp_alias.run(["cmd"])
    match_runner = subprocess.run
    match mode:
        case "dry":
            match_runner = injected_runner
    match_runner(["cmd"])
    # Comprehension shadowing a previously safe flags variable
    safe_f = 0x08000000
    _ = [subprocess.run(["cmd"], creationflags=safe_f) for safe_f in (0,)]
    # Asyncio & ProcessPoolExecutor
    await asyncio.create_subprocess_exec("cmd")
    ProcessPoolExecutor(max_workers=2)

def default_runner_bypass(runner=subprocess.run):
    runner(["cmd"])

class ShadowedClassScope:
    subprocess = None
    in_comp = [subprocess.run(["cmd"]) for _ in (1,)]
    in_lambda = lambda self: subprocess.run(["cmd"])

    def method(self):
        subprocess.run(["cmd"])
"""
        hits = _scan_tree_for_uncovered_spawns(ast.parse(bad_source))
        self.assertEqual(len(hits), 73, hits)

        # Also verify a 17-step alias chain converges cleanly without hitting any false-negative cap
        long_chain_src = "\n".join(
            [
                "import subprocess",
                "from strata_control.childenv import windows_no_window_kwargs",
                "def long_chain(cmd):",
                *[f"    k{i} = windows_no_window_kwargs()" for i in range(17)],
                "    k17 = {}",
                "    for _ in range(18):",
                "        subprocess.run(cmd, **k0)",
                *[f"        k{i} = k{i + 1}" for i in range(17)],
            ]
        )
        self.assertEqual(len(_scan_tree_for_uncovered_spawns(ast.parse(long_chain_src))), 1)

        # Also verify a 65-step alias chain introduced INSIDE the loop body converges soundly
        n_steps = 65
        in_loop_chain_src = "\n".join(
            [
                "import subprocess",
                "def in_loop_chain(cmd):",
                "    base = {}",
                f"    for i in range({n_steps + 1}):",
                "        if i == 0:",
                "            " + " = ".join(f"k{j}" for j in range(n_steps)) + " = {}",
                f"            k{n_steps} = base",
                "        base['creationflags'] = 0x08000000",
                "        k0.clear()",
                "        subprocess.run(cmd, **base)",
                "        "
                + ", ".join(f"k{j}" for j in range(n_steps))
                + " = "
                + ", ".join(f"k{j + 1}" for j in range(n_steps)),
            ]
        )
        self.assertEqual(len(_scan_tree_for_uncovered_spawns(ast.parse(in_loop_chain_src))), 1)

        good_source = """
import subprocess
from subprocess import run
from strata_control import childenv
from strata_control.childenv import (
    CREATE_BREAKAWAY_FROM_JOB,
    CREATE_NEW_PROCESS_GROUP,
    CREATE_NO_WINDOW,
    merge_windows_no_window_kwargs,
    windows_no_window_flags,
    windows_no_window_kwargs,
)
from serve import winjob

_REAL_POPEN = subprocess.Popen

def unrelated_param(run):
    return run(["not-subprocess"])

def good_calls(isolate, caller_kw, child):
    assert isinstance(child, _REAL_POPEN)
    subprocess.run(["nvidia-smi"], **windows_no_window_kwargs())
    subprocess.Popen(
        ["python"],
        **childenv.windows_no_window_kwargs(CREATE_NEW_PROCESS_GROUP),
    )
    extra = CREATE_NEW_PROCESS_GROUP if isolate else 0
    kw = merge_windows_no_window_kwargs(caller_kw, extra)
    kw["preexec_fn"] = None
    subprocess.Popen(["worker"], **kw)
    kw_job = merge_windows_no_window_kwargs(caller_kw, winjob.CREATE_SUSPENDED)
    subprocess.Popen(["contained"], **kw_job)
    subprocess.run(["dm"], creationflags=windows_no_window_flags())
    subprocess.Popen(
        ["svc"],
        creationflags=windows_no_window_flags(CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB),
    )
    subprocess.run(["bit"], creationflags=CREATE_NO_WINDOW | (1 << 9))
    kw2 = {"timeout": 5}
    kw2.update(windows_no_window_kwargs())
    for _ in range(2):
        subprocess.Popen(["worker"], **kw2)
    run(["ok"], **windows_no_window_kwargs())
"""
        self.assertEqual(_scan_tree_for_uncovered_spawns(ast.parse(good_source)), [])


if __name__ == "__main__":
    unittest.main()
