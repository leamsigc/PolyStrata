"""Unit and protocol tests for non-preemptive shared-prefix wave coalescing (STRATA_COALESCE_WAVE_SIZE).

Run with stdlib unittest (no pytest required):
    PYTHONPATH=terminal python3 -m unittest -v serve.test_coalesce_wave
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server
from serve.server import StrataEngine
from serve.test_parallel import FakeEngineCase


class CoalesceWaveUnitTests(unittest.TestCase):
    """Fast, deterministic unit tests for _coalesce_wave_size_for, _take_control BCOK priority, and TTL."""

    @staticmethod
    def _make_fake_eng(*, co_wave: int = 1, slots: int = 4, radix_prefix: int = 1, shared_prefix_mib: int = 64):
        e = SimpleNamespace(
            batch=slots,
            waiting=0,
            wait_lens=[],
            arrivals=[],
            ctl_epoch=0,
            starting=False,
            live=True,
            gen=1,
            info={
                "co_wave": co_wave,
                "co_read": 1,
                "batch_slots": slots,
                "radix_prefix": radix_prefix,
                "shared_prefix_mib": shared_prefix_mib,
            },
            slot_busy=[False] * slots,
            slot_claims=set(),
            slot_co_ok=set(),
            slot_co_ok_ts={},
            slot_live=[None] * slots,
            slot_active_prompt=[[] for _ in range(slots)],
            active_decode_slots=set(),
            slot_paused=set(),
            slot_cv=threading.Condition(),
            ctl=threading.Lock(),
            _tokenizing={},
        )
        e.alive = lambda: e.live
        e._admit_next = lambda: StrataEngine._admit_next(e)
        e._coalesce_shared_prefix_enabled = lambda: StrataEngine._coalesce_shared_prefix_enabled(e)
        e._end_tokenizing_locked = lambda cancel: None
        e._release_preslot_locked = lambda cancel: StrataEngine._release_preslot_locked(e, cancel)
        return e

    def test_wave_size_requires_co_wave_and_shared_prefix_and_defaults_off(self):
        """Requires WAVE_SIZE>=2, co_wave=1, and opt-in STRATA_COALESCE_SHARED_PREFIX=1 on capable engine."""
        e_cap = self._make_fake_eng(co_wave=1, radix_prefix=1, shared_prefix_mib=64)
        e_old = self._make_fake_eng(co_wave=0, radix_prefix=1, shared_prefix_mib=64)
        e_nosp = self._make_fake_eng(co_wave=1, radix_prefix=0, shared_prefix_mib=0)
        # Default-off: when STRATA_COALESCE_SHARED_PREFIX is unset, wave coalescing stays disabled even if WAVE_SIZE>=2.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_WAVE_SIZE", None)
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            self.assertFalse(e_cap._coalesce_shared_prefix_enabled())
            with mock.patch.object(server, "COALESCE_WAVE_SIZE", 0):
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 0)
            with mock.patch.object(server, "COALESCE_WAVE_SIZE", 2):
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 0)
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_old), 0)
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_nosp), 0)
        # Opt-in STRATA_COALESCE_SHARED_PREFIX=1 activates wave coalescing only when WAVE_SIZE>=2, co_wave=1, and prefix cache is present.
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}, clear=False):
            os.environ.pop("STRATA_COALESCE_WAVE_SIZE", None)
            self.assertTrue(e_cap._coalesce_shared_prefix_enabled())
            self.assertFalse(e_nosp._coalesce_shared_prefix_enabled())
            with mock.patch.object(server, "COALESCE_WAVE_SIZE", 0):
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 0)
            with mock.patch.object(server, "COALESCE_WAVE_SIZE", 2):
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 2)
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_old), 0)
                self.assertEqual(StrataEngine._coalesce_wave_size_for(e_nosp), 0)
        # Fallback path when engine object does not expose _coalesce_shared_prefix_enabled().
        e_bare = SimpleNamespace(batch=4, info={"co_wave": 1, "co_read": 1, "batch_slots": 4, "radix_prefix": 1})
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2"}, clear=False):
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            self.assertEqual(StrataEngine._coalesce_wave_size_for(e_bare), 0)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
            self.assertEqual(StrataEngine._coalesce_wave_size_for(e_bare), 2)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "0"}):
            self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 0)
            e_cap.slot_busy[1] = True
            e_cap.slot_co_ok.add(1)
            e_cap.slot_co_ok_ts[1] = time.monotonic()
            with e_cap.slot_cv:
                self.assertEqual(StrataEngine._co_ok_state_locked(e_cap, threading.Event()), (False, False, None))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "1", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
            self.assertEqual(StrataEngine._coalesce_wave_size_for(e_cap), 0)

    def test_bcok_priority_lets_follower_take_control_before_wave2_and_short_first(self):
        """BCOK-confirmed follower (Req #2) takes ctl before unprefilled Req #3 even with ADMIT_SHORT_FIRST>0."""
        e = self._make_fake_eng(co_wave=1, slots=4)
        e.slot_busy[0] = True
        e.slot_busy[1] = True
        e.slot_co_ok.add(1)
        e.slot_co_ok_ts[1] = time.monotonic()

        c2 = threading.Event()
        c2._strata_preslot = 1
        c2._strata_preslot_gen = 1
        c3 = threading.Event()  # Wave 2 leader (unprefilled, shorter prompt to stress ADMIT_SHORT_FIRST)

        order: list[str] = []
        both_waiting = threading.Barrier(3)

        def drive(name: str, cancel: threading.Event, plen: int):
            gen = StrataEngine._take_control(e, cancel, plen, new=True)
            both_waiting.wait(timeout=5.0)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                ok = st.value
            if ok:
                order.append(name)
                if name == "req2":
                    with e.slot_cv:
                        e.slot_co_ok.discard(1)
                        e.slot_co_ok_ts.pop(1, None)
                        e.slot_cv.notify_all()
                e.ctl.release()

        e.ctl.acquire()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(server, "COALESCE_WAVE_SIZE", 2), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 512):
            t3 = threading.Thread(target=drive, args=("req3", c3, 100))
            t2 = threading.Thread(target=drive, args=("req2", c2, 20000))
            t3.start()
            t2.start()
            both_waiting.wait(timeout=5.0)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with e.slot_cv:
                    if len(e.wait_lens) == 2:
                        break
                time.sleep(0.005)
            e.ctl.release()
            t2.join(timeout=5.0)
            t3.join(timeout=5.0)

        self.assertFalse(t2.is_alive())
        self.assertFalse(t3.is_alive())
        self.assertEqual(order, ["req2", "req3"])

    def test_bcok_priority_ttl_expiry_unblocks_waiting_request(self):
        """Stalled BCOK follower cannot freeze ctl past CO_OK_PRIORITY_TTL_S."""
        e = self._make_fake_eng(co_wave=1, slots=4)
        e.CO_OK_PRIORITY_TTL_S = 0.06
        e.slot_busy[0] = True
        e.slot_busy[1] = True
        e.slot_co_ok.add(1)
        e.slot_co_ok_ts[1] = time.monotonic()

        c3 = threading.Event()
        req3_got_ctl = threading.Event()

        def run_req3():
            gen = StrataEngine._take_control(e, c3, 20000, new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                if st.value:
                    req3_got_ctl.set()
                    e.ctl.release()

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(server, "COALESCE_WAVE_SIZE", 2):
            t3 = threading.Thread(target=run_req3)
            t3.start()
            time.sleep(0.02)
            self.assertFalse(req3_got_ctl.is_set(), "Req #3 must yield while BCOK priority TTL is fresh")
            self.assertTrue(req3_got_ctl.wait(timeout=1.0), "Req #3 must unblock once BCOK priority TTL expires")
            t3.join(timeout=2.0)

        # Slot 1 remains in slot_co_ok so a slow follower that later wakes still sees co_confirmed=True.
        self.assertIn(1, e.slot_co_ok)

    def test_cancelling_bcok_follower_wakes_wave2_without_deadlock(self):
        """Cancelling a slot_co_ok follower releases its preslot, discards slot_co_ok, and wakes Req #3."""
        e = self._make_fake_eng(co_wave=1, slots=4)
        e.slot_busy[0] = True
        e.slot_busy[1] = True
        e.slot_claims.add(1)
        e.active_decode_slots.add(1)
        e.slot_co_ok.add(1)
        e.slot_co_ok_ts[1] = time.monotonic()

        c2 = threading.Event()
        c2._strata_preslot = 1
        c2._strata_preslot_gen = 1
        c3 = threading.Event()

        req3_got_ctl = threading.Event()
        req2_result = []

        def run_req3():
            gen = StrataEngine._take_control(e, c3, 20000, new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                if st.value:
                    req3_got_ctl.set()
                    e.ctl.release()

        def run_req2():
            gen = StrataEngine._take_control(e, c2, 20000, new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                req2_result.append(st.value)

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(server, "COALESCE_WAVE_SIZE", 2):
            t3 = threading.Thread(target=run_req3)
            t3.start()
            time.sleep(0.04)
            self.assertFalse(req3_got_ctl.is_set(), "Req #3 must yield while slot 1 is in slot_co_ok")

            c2.set()
            t2 = threading.Thread(target=run_req2)
            t2.start()
            t2.join(timeout=2.0)
            self.assertEqual(req2_result, [False])

            self.assertTrue(req3_got_ctl.wait(timeout=2.0), "Req #3 deadlocked after BCOK follower cancelled")
            t3.join(timeout=2.0)

        self.assertEqual(e.slot_co_ok, set())
        self.assertEqual(e.slot_co_ok_ts, {})
        self.assertFalse(e.slot_busy[1])
        self.assertNotIn(1, e.slot_claims)
        self.assertNotIn(1, e.active_decode_slots)

    def test_wave_size_zero_does_not_yield_on_slot_co_ok(self):
        """WAVE_SIZE=0 leaves _take_control completely unchanged even if slot_co_ok is populated."""
        e = self._make_fake_eng(co_wave=1, slots=4)
        e.slot_busy[1] = True
        e.slot_co_ok.add(1)
        e.slot_co_ok_ts[1] = time.monotonic()
        c3 = threading.Event()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "0", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
            gen = StrataEngine._take_control(e, c3, 20000, new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                ok = st.value
            self.assertTrue(ok)
            e.ctl.release()


class CoalesceWaveProtocolTests(FakeEngineCase):
    """Protocol-level tests exercising StrataEngine._coalesce(), cvec safety, and real BADM slot_active_prompt."""

    def _start_wave(self, *, slots: int = 4, co_wave: bool = True):
        self.start(
            slots=slots,
            more=("--co-read", "--radix-prefix", "--shared-prefix-mib", "64", "--ctx", "65536", "--bintok"),
        )
        self.engine.info["co_wave"] = 1 if co_wave else 0

    def test_wave_size_2_caps_wave1_and_wave0_keeps_full_burst(self):
        """WAVE_SIZE=2 caps Wave 1 to 2 requests (leader + 1 follower); WAVE_SIZE=0 picks all 3."""
        self._start_wave(slots=4, co_wave=True)
        shared = [(i % 200) + 10 for i in range(19000)]
        prompts = [shared + [((i + 1 + s * 31) % 200) + 10 for i in range(1000)] for s in range(4)]

        bco_calls = []

        def fake_send_bco(slot, prompt, payload_bytes=None):
            bco_calls.append((slot, len(prompt)))

        with mock.patch.object(self.engine, "_send_bco", side_effect=fake_send_bco):
            now = time.monotonic()

            # WAVE_SIZE=2 with co_wave=1 and STRATA_COALESCE_SHARED_PREFIX=1: Wave 1 picks only 1 follower (Req #2), leaving Reqs #3 & #4.
            lead_c = threading.Event()
            waiters = [threading.Event() for _ in range(3)]
            with self.engine.slot_cv:
                self.engine.arrivals.extend([now] * 4)
                for idx in range(3):
                    self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiters[idx]])
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_w1 = self.engine._coalesce(lead_c, prompts[0], skip_wait=True)
            self.assertEqual(picked_w1, 1)
            self.assertEqual(len(bco_calls), 1)
            self.assertIsNotNone(getattr(waiters[0], "_strata_preslot", None))
            self.assertIsNone(getattr(waiters[1], "_strata_preslot", None))
            self.assertIsNone(getattr(waiters[2], "_strata_preslot", None))

            # Wave 2 leader (waiters[1]) then picks only waiters[2].
            bco_calls.clear()
            with self.engine.slot_cv:
                self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is waiters[2]]
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_w2 = self.engine._coalesce(waiters[1], prompts[2], skip_wait=True)
            self.assertEqual(picked_w2, 1)
            self.assertIsNotNone(getattr(waiters[2], "_strata_preslot", None))
            for c in waiters:
                self.engine._release_preslot(c)

            # WAVE_SIZE=0 (disabled) with STRATA_COALESCE_SHARED_PREFIX=1: picks all 3 followers in 1 wave.
            bco_calls.clear()
            waiters0 = [threading.Event() for _ in range(3)]
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                for idx in range(3):
                    self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiters0[idx]])
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "0", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_off = self.engine._coalesce(lead_c, prompts[0], skip_wait=True)
            self.assertEqual(picked_off, 3)
            for c in waiters0:
                self.engine._release_preslot(c)

            # Older engine without co_wave=1: even with WAVE_SIZE=2, falls back to picking all 3 followers.
            bco_calls.clear()
            waiters_old = [threading.Event() for _ in range(3)]
            self.engine.info["co_wave"] = 0
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                for idx in range(3):
                    self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiters_old[idx]])
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_old = self.engine._coalesce(lead_c, prompts[0], skip_wait=True)
            self.assertEqual(picked_old, 3)
            for c in waiters_old:
                self.engine._release_preslot(c)

    def test_coalesce_skips_mismatched_cvec_and_cvec_try_refusal_cleans_preslot_without_deadlock(self):
        """_coalesce skips conflicting cvec followers; _cvec_try refusal releases preslot & slot_co_ok."""
        self._start_wave(slots=4, co_wave=True)
        shared = [65 + (i % 26) for i in range(1200)]
        p0 = shared + [65 + ((i + 1) % 26) for i in range(100)]
        p_diff = shared + [65 + ((i + 3) % 26) for i in range(100)]
        p_same = shared + [65 + ((i + 5) % 26) for i in range(100)]

        # Part 1: _coalesce() must skip a waiting follower whose _strata_cvec conflicts with the leader.
        lead_c = threading.Event()
        lead_c._strata_cvec = 1
        c_diff = threading.Event()
        c_diff._strata_cvec = 0
        c_same = threading.Event()
        c_same._strata_cvec = 1
        bco_calls = []
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(self.engine, "_send_bco", side_effect=lambda s, p, payload_bytes=None: bco_calls.append(s)):
            now = time.monotonic()
            with self.engine.slot_cv:
                self.engine.arrivals.extend([now] * 3)
                self.engine.wait_lens.append([len(p_diff), now, True, p_diff, c_diff])
                self.engine.wait_lens.append([len(p_same), now, True, p_same, c_same])
            picked = self.engine._coalesce(lead_c, p0, skip_wait=True)
        self.assertEqual(picked, 1)
        self.assertIsNone(getattr(c_diff, "_strata_preslot", None))
        self.assertIsNotNone(getattr(c_same, "_strata_preslot", None))
        self.engine._release_preslot(c_same)
        with self.engine.slot_cv:
            self.engine.wait_lens.clear()

        # Part 2: Defensive _cvec_try refusal on a BCOK-confirmed follower MUST release preslot + slot_co_ok
        # and wake any waiting Wave 2 request without deadlocking ctl!
        follower_cancel = threading.Event()
        follower_cancel._strata_preslot = 1
        follower_cancel._strata_preslot_gen = self.engine.gen
        follower_cancel._strata_co = True
        with self.engine.slot_cv:
            self.engine.slot_busy[1] = True
            self.engine.slot_claims.add(1)
            self.engine.active_decode_slots.add(1)
            self.engine.slot_co_ok.add(1)
            self.engine.slot_co_ok_ts[1] = time.monotonic()

        waiter_cancel = threading.Event()
        waiter_got_ctl = threading.Event()

        def run_waiter():
            gen = self.engine._take_control(waiter_cancel, len(p0), new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                if st.value:
                    waiter_got_ctl.set()
                    self.engine.ctl.release()

        cvec_calls = {"n": 0}
        orig_cvec_try = self.engine._cvec_try

        def refuse_once(v, gen, owner):
            cvec_calls["n"] += 1
            if cvec_calls["n"] == 1:
                return False
            # On retry, cancel follower cleanly so generate_batched exits right after releasing preslot.
            follower_cancel.set()
            return orig_cvec_try(v, gen, owner)

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(self.engine, "_cvec_try", side_effect=refuse_once):
            tw = threading.Thread(target=run_waiter)
            tw.start()
            time.sleep(0.03)
            self.assertFalse(waiter_got_ctl.is_set(), "waiter must yield while follower slot 1 is in slot_co_ok")

            # Drive follower through generate_batched(): _cvec_try refuses on first attempt -> releases preslot + slot_co_ok!
            _ = list(self.engine.generate_batched(p_same, 4, {}, follower_cancel))
            self.assertTrue(waiter_got_ctl.wait(timeout=2.0), "waiter deadlocked after _cvec_try refused BCOK follower")
            tw.join(timeout=2.0)

        self.assertEqual(cvec_calls["n"], 2)
        self.assertIsNone(getattr(follower_cancel, "_strata_preslot", None))
        self.assertEqual(self.engine.slot_co_ok, set())
        self.assertEqual(self.engine.slot_co_ok_ts, {})
        self.assertFalse(self.engine.slot_busy[1])
        self.assertNotIn(1, self.engine.slot_claims)
        self.assertNotIn(1, self.engine.active_decode_slots)

    def test_bgen_co_wait_and_no_preempt_during_real_wave1_decode_with_empty_slot_held(self):
        """Real BADM 0 1 Wave 1 decode leaves slot_held[0]==[] while slot_active_prompt[0] drives no_preempt=1
        for Wave 2, skips >4096 cold prompts, and disables cleanly when shared_sp=0 / co_wave=0 / WAVE_SIZE=0."""
        self._start_wave(slots=4, co_wave=True)
        shared = [65 + (i % 26) for i in range(1200)]
        # Put LONGREPLY inside the unique suffix so FAKE_BATCH decodes ~55 tokens (keeps slot 0 actively decoding
        # through real BADM 0 1 while sharing the 1200-token prefix with p_wave2_short!).
        p_wave1 = shared + list(b"LONGREPLY") + [65 + ((i + 1) % 26) for i in range(191)]
        p_wave2_short = shared + [65 + ((i + 7) % 26) for i in range(200)]     # 200 suffix <= 4096 -> no_preempt=1
        p_cold_long = [65 + ((i * 7 + 3) % 26) for i in range(4200)]           # 4200 cold > 4096 -> NO no_preempt=1

        sent_bgens: list[tuple[int, str]] = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(cmd, max_new, opts, prompt, embeddings=None, slot=None, payload_bytes=None):
            if cmd == "BGEN":
                sent_bgens.append((slot, opts))
            return orig_send_gen(cmd, max_new, opts, prompt, embeddings=embeddings, slot=slot, payload_bytes=payload_bytes)

        with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            hold_cancel = threading.Event()
            slot0_decoding = threading.Event()

            def run_slot0():
                tok_seen = 0
                for tok in self.engine.generate_batched(p_wave1, 60, {}, hold_cancel):
                    if tok is not None:
                        tok_seen += 1
                        # Token #2 arrives via BT 0 only AFTER BADM 0 1 completed and ctl was released.
                        if tok_seen >= 2:
                            slot0_decoding.set()

            with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "2", "STRATA_COALESCE_SHARED_PREFIX": "1"}):
                dummy_waiter = threading.Event()
                now = time.monotonic()
                with self.engine.slot_cv:
                    self.engine.wait_lens.append([len(p_cold_long), now, True, None, dummy_waiter])
                t0 = threading.Thread(target=run_slot0)
                t0.start()
                self.assertTrue(slot0_decoding.wait(timeout=15.0), "slot 0 never entered active BADM 0 1 decode")
                with self.engine.slot_cv:
                    self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is not dummy_waiter]
                    # Confirm slot_held[0] stays empty during active decode while slot_active_prompt[0] tracks p_wave1.
                    held0_during_decode = list(self.engine.slot_held[0])
                    active0_during_decode = list(self.engine.slot_active_prompt[0])
                self.assertEqual(held0_during_decode, [], "slot_held[0] must genuinely be empty during active decode")
                self.assertEqual(active0_during_decode, p_wave1, "slot_active_prompt[0] must hold Wave 1 active prompt")

                # 2) Wave 2 shared-prefix request (200-token suffix <= 4096) while slot 0 is actively decoding -> MUST emit no_preempt=1!
                out2 = [t for t in self.engine.generate_batched(p_wave2_short, 4, {}, threading.Event()) if t is not None]
                self.assertTrue(out2)

                # Keep slot 3 busy so subsequent checks stay on BGEN even if t0 finishes while p_cold_long prefills (~2.6s).
                with self.engine.slot_cv:
                    self.engine.slot_busy[3] = True
                    self.engine.slot_claims.add(3)
                try:
                    # 3) Cold 4200-token prompt (> 4096) while active slot busy -> MUST NOT emit no_preempt=1!
                    out3 = [t for t in self.engine.generate_batched(p_cold_long, 4, {}, threading.Event()) if t is not None]
                    self.assertTrue(out3)

                    # 4) shared_sp disabled (STRATA_COALESCE_SHARED_PREFIX=0): NEITHER co_wait=1 NOR no_preempt=1!
                    with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "0"}):
                        with self.engine.slot_cv:
                            self.engine.wait_lens.append([len(p_cold_long), now, True, None, dummy_waiter])
                        out4 = [t for t in self.engine.generate_batched(p_wave2_short, 4, {}, threading.Event()) if t is not None]
                        self.assertTrue(out4)
                        with self.engine.slot_cv:
                            self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is not dummy_waiter]

                    # 5) Older engine (co_wave=0): NEITHER co_wait=1 NOR no_preempt=1!
                    self.engine.info["co_wave"] = 0
                    with self.engine.slot_cv:
                        self.engine.wait_lens.append([len(p_cold_long), now, True, None, dummy_waiter])
                    out5 = [t for t in self.engine.generate_batched(p_wave2_short, 4, {}, threading.Event()) if t is not None]
                    self.assertTrue(out5)
                    with self.engine.slot_cv:
                        self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is not dummy_waiter]

                    # 6) WAVE_SIZE=0 even with co_wave=1 -> NEITHER co_wait=1 NOR no_preempt=1!
                    self.engine.info["co_wave"] = 1
                    with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "0"}):
                        with self.engine.slot_cv:
                            self.engine.wait_lens.append([len(p_cold_long), now, True, None, dummy_waiter])
                        out6 = [t for t in self.engine.generate_batched(p_wave2_short, 4, {}, threading.Event()) if t is not None]
                        self.assertTrue(out6)
                        with self.engine.slot_cv:
                            self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is not dummy_waiter]
                finally:
                    with self.engine.slot_cv:
                        self.engine.slot_busy[3] = False
                        self.engine.slot_claims.discard(3)
                        self.engine.slot_cv.notify_all()
                    hold_cancel.set()
                    t0.join(timeout=15.0)

        # Verify slot_active_prompt[0] is cleanly cleared once slot 0 exits.
        self.assertEqual(self.engine.slot_active_prompt[0], [])

        self.assertEqual(len(sent_bgens), 6, f"expected 6 BGEN calls, got {sent_bgens}")
        opts_w1, opts_w2, opts_cold, opts_nosp, opts_old, opts_off = [o for _, o in sent_bgens]
        self.assertIn("co_wait=1", opts_w1, f"Wave 1 with unprefilled waiter must set co_wait=1: {opts_w1}")
        self.assertNotIn("no_preempt=1", opts_w1, f"Wave 1 with no other busy slot must not set no_preempt=1: {opts_w1}")
        self.assertIn("no_preempt=1", opts_w2, f"Wave 2 during active Wave 1 decode (slot_held==[]) must set no_preempt=1: {opts_w2}")
        self.assertNotIn("no_preempt=1", opts_cold, f"Cold 4200-tok prompt (>4096) must NOT set no_preempt=1: {opts_cold}")
        self.assertNotIn("co_wait=1", opts_nosp, f"shared_sp=0 must NOT get co_wait=1: {opts_nosp}")
        self.assertNotIn("no_preempt=1", opts_nosp, f"shared_sp=0 must NOT get no_preempt=1: {opts_nosp}")
        self.assertNotIn("co_wait=1", opts_old, f"co_wave=0 engine must NOT get co_wait=1: {opts_old}")
        self.assertNotIn("no_preempt=1", opts_old, f"co_wave=0 engine must NOT get no_preempt=1: {opts_old}")
        self.assertNotIn("co_wait=1", opts_off, f"WAVE_SIZE=0 must NOT get co_wait=1: {opts_off}")
        self.assertNotIn("no_preempt=1", opts_off, f"WAVE_SIZE=0 must NOT get no_preempt=1: {opts_off}")


if __name__ == "__main__":
    unittest.main()
