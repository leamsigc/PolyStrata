"""#8413: Windows Qwen4 WDDM VRAM and host RAM reserve guard (Strata 0.2.29 port).

On a Windows PC with a discrete card, Qwen4 starts must not starve WDDM with a Linux-tuned
`--vram-reserve-mib 512` (or strata-poly's 256 MiB default on 8 GB cards like RTX 5060 Laptop),
nor pin host RAM / park conversations down to 2.5 GiB free:
  - raises `--vram-reserve-mib 512` (or adds the floor when omitted on strata-poly) to the engine's
    WDDM floor (1280 MiB >=15 GiB, 960 MiB >=9.5 GiB, 640 MiB >=5.5 GiB);
  - sets STRATA_RAM_KEEP_GIB to a fifth of host RAM rounded up, clamped to [5, 8] GiB;
  - raises `--conversation-cache-min-free-mib` to the same RAM floor when the engine accepts it.
Linux (default off unless `"memory_guard": true` or `STRATA_QWEN4_MEMORY_GUARD=1`), macOS/Metal,
integrated/UMA GPUs, explicit user flags/env, and `"memory_guard": false` /
`STRATA_NO_QWEN4_MEMORY_GUARD=1` are preserved unchanged.

    python -m pytest terminal/tests/terminal/test_qwen4_windows_memory_guard.py
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server as S  # noqa: E402

ISSUE_ARGS = [
    "--model", "C:/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
    "--max-context", "131072",
    "--vram-reserve-mib", "512",
    "--kv", "q8_0",
]


def qwen4_cfg(**more) -> dict:
    cfg = {
        "exe": "engine-poly/strata-poly.exe",
        "arch": "qwen4exp",
        "backend": "cuda",
        "model_name": "qwen4-35b-a3b-ud-iq3_xxs",
        "args": list(ISSUE_ARGS),
    }
    cfg.update(more)
    return cfg


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args[:-1] else None


class TheNumbers(unittest.TestCase):
    def test_a_fifth_of_the_ram_between_five_and_eight_gib(self):
        for ram, want in ((31.1, 7), (32, 7), (24, 5), (16, 5), (8, 5), (4, 5), (48, 8), (64, 8), (128, 8), (25, 5), (26, 6)):
            self.assertEqual(S.qwen4_ram_keep_gib(ram), want, ram)
        for unknown in (0, None, -1, "x"):
            self.assertEqual(S.qwen4_ram_keep_gib(unknown), 0, unknown)

    def test_the_floor_by_card_size_matches_low_vram_rules_hpp(self):
        for gib, want in (
            (16.0, 1280), (15.9, 1280), (24.0, 1280),
            (12.0, 960), (10.0, 960),
            (8.0, 640), (7.96, 640), (6.0, 640),
            (4.0, None), (0, None), (None, None), ("x", None),
        ):
            self.assertEqual(S.qwen4_wddm_reserve_floor_mib(gib), want, gib)
        src = (TERMINAL.parent / "engine" / "include" / "strata" / "core" / "low_vram_rules.hpp").read_text(encoding="utf-8")
        for name, number in (("kWddmFloor16GPlusMib", 1280), ("kWddmFloor10To12GMib", 960), ("kWddmFloor6To8GMib", 640)):
            self.assertRegex(src, rf"constexpr int {name}\s*=\s*{number};")


class DefaultReserve(unittest.TestCase):
    def test_512_is_raised_to_card_floor(self):
        out, mib = S.qwen4_raised_vram_reserve(ISSUE_ARGS, 16.0)
        self.assertEqual(mib, 1280)
        self.assertEqual(value(out, "--vram-reserve-mib"), "1280")
        self.assertEqual(len(out), len(ISSUE_ARGS))
        self.assertEqual(S.qwen4_raised_vram_reserve(ISSUE_ARGS, 12.0)[1], 960)
        self.assertEqual(S.qwen4_raised_vram_reserve(ISSUE_ARGS, 8.0)[1], 640)
        eq_out, eq_mib = S.qwen4_raised_vram_reserve(["--vram-reserve-mib=512"], 8.0)
        self.assertEqual((eq_out, eq_mib), (["--vram-reserve-mib=640"], 640))

    def test_poly_missing_reserve_gets_wddm_floor_for_8gb_laptop(self):
        base = ["--model", "m.gguf", "--max-context", "32768"]
        self.assertEqual(S.qwen4_raised_vram_reserve(base, 8.0, add_if_missing=False), (base, None))
        out, mib = S.qwen4_raised_vram_reserve(base, 8.0, add_if_missing=True)
        self.assertEqual(mib, 640)
        self.assertEqual(value(out, "--vram-reserve-mib"), "640")

    def test_another_number_a_small_card_and_an_unknown_card_stay(self):
        for n in ("0", "700", "1536", "2048", "2560"):
            args = ["--max-context", "32768", "--vram-reserve-mib", n]
            self.assertEqual(S.qwen4_raised_vram_reserve(args, 16.0, add_if_missing=True), (args, None), n)
        self.assertEqual(S.qwen4_raised_vram_reserve(ISSUE_ARGS, 4.0, add_if_missing=True), (ISSUE_ARGS, None))
        self.assertEqual(S.qwen4_raised_vram_reserve(ISSUE_ARGS, None, add_if_missing=True), (ISSUE_ARGS, None))

    def test_the_persons_own_reserve_stays(self):
        args = ["--vram-reserve-mib", "512"]
        self.assertEqual(S.qwen4_raised_vram_reserve(args, 16.0, ["--vram-reserve-mib", "512"], add_if_missing=True), (args, None))


class WindowsStart(unittest.TestCase):
    def test_the_issue_start_gets_1280_on_16gb_and_640_on_8gb(self):
        out16 = S.qwen4_with_windows_vram_rule(qwen4_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False)
        self.assertEqual(value(out16, "--vram-reserve-mib"), "1280")
        out8 = S.qwen4_with_windows_vram_rule(qwen4_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=8.0, announce=False)
        self.assertEqual(value(out8, "--vram-reserve-mib"), "640")

    def test_the_line_says_what_happened_once(self):
        with mock.patch("builtins.print") as printed:
            S.qwen4_with_windows_vram_rule(qwen4_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=8.0, announce=True)
        self.assertEqual(printed.call_count, 1)
        self.assertIn("640 MiB", printed.call_args[0][0])
        with mock.patch("builtins.print") as printed:
            same = S.qwen4_with_windows_vram_rule(qwen4_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=0.0, announce=True)
        self.assertEqual(same, ISSUE_ARGS)
        self.assertEqual(printed.call_count, 0)

    def test_nothing_else_changes_the_start(self):
        for what, cfg, kw in (
            ("linux", qwen4_cfg(), dict(windows=False, discrete=True)),
            ("an integrated GPU", qwen4_cfg(), dict(windows=True, discrete=False)),
            ("a Mac", qwen4_cfg(backend="metal"), dict(windows=True, discrete=True)),
            ("SYCL", qwen4_cfg(backend="sycl"), dict(windows=True, discrete=True)),
            ("switched off in the config", qwen4_cfg(memory_guard=False), dict(windows=True, discrete=True)),
            ("not a Qwen4 model", {"exe": "engine-poly/strata-poly", "arch": "qwen35moe", "backend": "hip", "args": list(ISSUE_ARGS)}, dict(windows=True, discrete=True)),
        ):
            self.assertEqual(
                S.qwen4_with_windows_vram_rule(cfg, list(ISSUE_ARGS), announce=False, vram_gib=16.0, **kw),
                ISSUE_ARGS,
                what,
            )

    def test_the_environment_switch_turns_it_off(self):
        with mock.patch.dict("os.environ", {"STRATA_NO_QWEN4_MEMORY_GUARD": "1"}):
            self.assertEqual(S.qwen4_with_windows_vram_rule(qwen4_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False), ISSUE_ARGS)
            self.assertEqual(S.qwen4_ram_keep_for(qwen4_cfg(), ISSUE_ARGS, ram_gib=31.1, windows=True, discrete=True), 0)

    def test_the_persons_own_reserve_stays(self):
        cfg = qwen4_cfg(user_args=["--vram-reserve-mib", "512"])
        self.assertEqual(S.qwen4_with_windows_vram_rule(cfg, list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False), ISSUE_ARGS)


class RamKept(unittest.TestCase):
    def keep(self, cfg=None, args=ISSUE_ARGS, ram=31.1, **kw):
        kw.setdefault("windows", True)
        kw.setdefault("discrete", True)
        with mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            os.environ.pop("STRATA_NO_QWEN4_MEMORY_GUARD", None)
            os.environ.pop("STRATA_QWEN4_MEMORY_GUARD", None)
            return S.qwen4_ram_keep_for(cfg or qwen4_cfg(), list(args), ram_gib=ram, **kw)

    def test_a_31_gb_pc_keeps_7_gib(self):
        self.assertEqual(self.keep(), 7)
        self.assertEqual(self.keep(ram=16), 5)
        self.assertEqual(self.keep(ram=64), 8)

    def test_not_on_linux_not_on_a_shared_pool_not_on_a_mac(self):
        self.assertEqual(self.keep(windows=False), 0)
        self.assertEqual(self.keep(discrete=False), 0)
        self.assertEqual(self.keep(qwen4_cfg(backend="metal")), 0)

    def test_linux_is_off_by_default_and_same_numbers_when_asked_for(self):
        self.assertEqual(self.keep(windows=False), 0)
        self.assertEqual(self.keep(qwen4_cfg(memory_guard=True), windows=False), 7)
        self.assertEqual(self.keep(qwen4_cfg(memory_guard=True), windows=False, ram=64), 8)
        with mock.patch.dict("os.environ", {"STRATA_QWEN4_MEMORY_GUARD": "1"}):
            self.assertEqual(S.qwen4_ram_keep_for(qwen4_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=False, discrete=True), 7)
        self.assertEqual(self.keep(qwen4_cfg(memory_guard=False), windows=False), 0)
        self.assertEqual(self.keep(qwen4_cfg(memory_guard=True), windows=False, discrete=False), 0)
        floor = S.qwen4_ram_floor_args(qwen4_cfg(memory_guard=True), list(ISSUE_ARGS), ram_gib=31.1, windows=False, discrete=True)
        self.assertEqual(value(floor, S.QWEN4_RAM_KEEP_FLOOR_FLAG), str(7 * 1024))
        # the video-memory rule is Windows's own, whatever was asked on Linux
        same = S.qwen4_with_windows_vram_rule(qwen4_cfg(memory_guard=True), list(ISSUE_ARGS), windows=False, discrete=True, vram_gib=16.0, announce=False)
        self.assertEqual(same, ISSUE_ARGS)

    def test_the_persons_own_ram_choice_wins(self):
        for flag in S.QWEN4_RAM_OWN_FLAGS:
            self.assertEqual(self.keep(args=[*ISSUE_ARGS, flag, "10"]), 0, flag)
        self.assertEqual(self.keep(qwen4_cfg(env={"STRATA_RAM_KEEP_GIB": "10"})), 10)
        self.assertEqual(self.keep(qwen4_cfg(env={"STRATA_RAM_KEEP_GIB": "0"})), 0)
        with mock.patch.dict("os.environ", {"STRATA_RAM_KEEP_GIB": "9"}):
            self.assertEqual(S.qwen4_ram_keep_for(qwen4_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=True, discrete=True), 9)

    def test_the_environment_and_conversation_cache_floor(self):
        env = {"PATH": "x"}
        with mock.patch("builtins.print") as printed:
            S.qwen4_with_ram_keep_env(qwen4_cfg(), list(ISSUE_ARGS), env, ram_gib=31.1, windows=True, discrete=True)
        self.assertEqual(env["STRATA_RAM_KEEP_GIB"], "7")
        self.assertEqual(printed.call_count, 1)
        again = dict(env, STRATA_RAM_KEEP_GIB="3")
        S.qwen4_with_ram_keep_env(qwen4_cfg(), list(ISSUE_ARGS), again, ram_gib=31.1, windows=True, discrete=True, announce=False)
        self.assertEqual(again["STRATA_RAM_KEEP_GIB"], "3")

        out = S.qwen4_ram_floor_args(qwen4_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=True, discrete=True)
        self.assertEqual(value(out, S.QWEN4_RAM_KEEP_FLOOR_FLAG), str(7 * 1024))
        mine = [*ISSUE_ARGS, S.QWEN4_RAM_KEEP_FLOOR_FLAG, "4096"]
        self.assertEqual(S.qwen4_ram_floor_args(qwen4_cfg(), list(mine), ram_gib=31.1, windows=True, discrete=True), mine)
        self.assertEqual(S.qwen4_ram_floor_args(qwen4_cfg(), list(ISSUE_ARGS), takes_flag=lambda f: False, ram_gib=31.1, windows=True, discrete=True), ISSUE_ARGS)


class ServerStart(unittest.TestCase):
    def test_child_env_carries_the_number_on_windows_only(self):
        cfg = qwen4_cfg()
        with mock.patch.object(S, "_qwen4_is_windows", lambda: True), \
                mock.patch.object(S, "qwen4_windows_discrete_card", lambda c: True), \
                mock.patch.object(S, "_qwen4_host_ram_gib", lambda: 31.1), \
                mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            os.environ.pop("STRATA_NO_QWEN4_MEMORY_GUARD", None)
            os.environ.pop("STRATA_QWEN4_MEMORY_GUARD", None)
            self.assertEqual(S.child_env(cfg).get("STRATA_RAM_KEEP_GIB"), "7")
            self.assertEqual(S.child_env(qwen4_cfg(env={"STRATA_RAM_KEEP_GIB": "6"})).get("STRATA_RAM_KEEP_GIB"), "6")
        with mock.patch.object(S, "_qwen4_is_windows", lambda: False), mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            os.environ.pop("STRATA_QWEN4_MEMORY_GUARD", None)
            self.assertNotIn("STRATA_RAM_KEEP_GIB", S.child_env(cfg))
        other = {"exe": "engine-poly/strata-poly", "arch": "something-else", "backend": "hip", "args": []}
        with mock.patch.object(S, "_qwen4_is_windows", lambda: True), mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            self.assertNotIn("STRATA_RAM_KEEP_GIB", S.child_env(other))

    def test_engine_args_end_to_end_8gb_laptop_and_16gb_desktop(self):
        for vram, want_mib in ((8.0, "640"), (16.0, "1280")):
            cfg = qwen4_cfg()
            with mock.patch.object(S, "_qwen4_is_windows", lambda: True), \
                    mock.patch.object(S, "qwen4_windows_discrete_card", lambda c: True), \
                    mock.patch.object(S, "qwen4_windows_card_gib", lambda c, v=vram: v), \
                    mock.patch.object(S, "_qwen4_host_ram_gib", lambda: 31.1), \
                    mock.patch.object(S, "engine_has_text", lambda exe, needle: True), \
                    mock.patch.dict("os.environ", {}, clear=False):
                os.environ.pop("STRATA_RAM_KEEP_GIB", None)
                os.environ.pop("STRATA_NO_QWEN4_MEMORY_GUARD", None)
                args = S.engine_args(cfg, "C:/e/strata-poly.exe", announce=False)
            self.assertEqual(value(args, "--vram-reserve-mib"), want_mib)
            self.assertEqual(value(args, S.QWEN4_RAM_KEEP_FLOOR_FLAG), str(7 * 1024))


if __name__ == "__main__":
    unittest.main()
