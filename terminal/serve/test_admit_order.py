"""serve/test_admit_order.py - STRATA_ADMIT_SHORT_FIRST: new requests take the control lines short prompts first
(StrataEngine._take_control / _admit_next; no process, no GPU).

    python -m unittest serve.test_admit_order -v
"""
from __future__ import annotations

import sys
import collections
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402


def engine_without_process(n=2):
    """A StrataEngine with the admission state of a started one and no process: alive() is `e.up`."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_busy = [False] * n
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    return e


class AdmitOrderTest(unittest.TestCase):
    def setUp(self):
        self.e = engine_without_process(16)
        self.order, self.cancels = [], []
        self.order_lock = threading.Lock()

    def tearDown(self):
        for c in self.cancels:
            c.set()

    def take(self, name, plen, **kw):
        """A request waiting for the control lines; once it has them it notes its name and gives them back."""
        c = threading.Event()
        self.cancels.append(c)

        def go():
            gen = self.e._take_control(c, plen, **kw)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    with self.order_lock:
                        self.order.append(name)
                    time.sleep(0.05)                # its read
                    self.e.ctl.release()
        threading.Thread(target=go, daemon=True).start()

    def until(self, cond, s=5.0):
        end = time.time() + s
        while time.time() < end and not cond():
            time.sleep(0.01)
        self.assertTrue(cond())

    def queue(self, *reqs):
        """While a long read holds the control lines, the requests arrive in this order; then the read ends."""
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        for name, plen in reqs:
            self.take(name, plen, new=True)
            self.until(lambda n=len(self.order) + sum(1 for _ in self.e.wait_lens): self.e.waiting >= 1)
            time.sleep(0.02)                        # (distinct arrival times)
        self.until(lambda: self.e.waiting == len(reqs))
        self.e.ctl.release()
        self.until(lambda: len(self.order) == len(reqs), s=15.0)
        return self.order

    def test_short_first_puts_the_chat_before_the_agent_reads(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("agent1", 120000), ("agent2", 190000), ("chat", 500), ("agent3", 150000))
        self.assertEqual(order[0], "chat")
        self.assertEqual(order[1:], ["agent1", "agent2", "agent3"])      # arrival order among the long ones

    def test_a_long_request_that_waited_too_long_goes_first(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.2):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("agent", 120000, new=True)
            self.until(lambda: self.e.waiting == 1)
            time.sleep(0.4)                         # past STRATA_ADMIT_MAX_WAIT_S
            self.take("chat", 500, new=True)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(self.order, ["agent", "chat"])

    def test_off_by_default(self):
        self.assertEqual(server.ADMIT_SHORT_FIRST if "STRATA_ADMIT_SHORT_FIRST" not in __import__("os").environ
                         else 0, 0)
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            order = self.queue(("agent1", 120000), ("chat", 500))
        self.assertEqual(sorted(order), ["agent1", "chat"])            # both get their turn, in any order

    def test_a_continuation_is_not_held_back(self):
        """A request already admitted once (new=False: promoted from the solo path) is not part of the order."""
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("chat", 500, new=True)
            self.take("continuation", 190000)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(sorted(self.order), ["chat", "continuation"])

    def test_short_prompts_use_srtf_while_long_keep_arrival_order(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("long1", 12000), ("short_med", 900), ("short_tiny", 120), ("long2", 5000))
        self.assertEqual(order, ["short_tiny", "short_med", "long1", "long2"])

    def test_coalesce_decode_cap_is_opt_in(self):
        self.assertEqual(server.COALESCE_DECODE_CAP if "STRATA_COALESCE_DECODE_CAP" not in __import__("os").environ
                         else 0, 0)
        e = engine_without_process(4)
        e.info = {"batch_slots": 4, "co_read": 1}
        e.slot_busy[0] = True
        e.slot_held = [[] for _ in range(4)]
        e.slot_live = [None] * 4
        e.pick_slot = lambda prompt: next((i for i, b in enumerate(e.slot_busy) if not b), None)
        sent = []
        e._send_bco = lambda slot, prompt, payload_bytes=None: sent.append((slot, len(prompt)))

        lead_cancel = threading.Event()
        lead_prompt = [1] * 300
        f1 = threading.Event()
        f2 = threading.Event()
        now = time.monotonic()
        e.arrivals.extend([now, now, now])
        e.wait_lens = [
            [100, now, True, [2] * 100, f1],
            [400, now, True, [3] * 400, f2],
        ]
        # Default COALESCE_DECODE_CAP=0: upstream COALESCE_TOKENS behavior is unchanged even with active decode.
        with mock.patch.object(server, "COALESCE_DECODE_CAP", 0), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            e._coalesce(lead_cancel, lead_prompt)
        self.assertEqual(len(sent), 2)

        # Opt-in COALESCE_DECODE_CAP=512 with active decode: lead_prompt >= 256 skips coalescing.
        sent.clear()
        e.slot_busy = [True, False, False, False]
        e.active_decode_slots = set()
        f1 = threading.Event()
        f2 = threading.Event()
        e.wait_lens = [
            [100, now, True, [2] * 100, f1],
            [400, now, True, [3] * 400, f2],
        ]
        with mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            e._coalesce(lead_cancel, [1] * 300)
        self.assertEqual(sent, [])

        # Opt-in COALESCE_DECODE_CAP=512 with short lead (128 < 256): picks 100-tok follower (228 <= 512), skips 400-tok (628 > 512).
        with mock.patch.object(server, "COALESCE_DECODE_CAP", 512), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
             mock.patch.object(server, "COALESCE_MIN_REQS", 2):
            e._coalesce(lead_cancel, [1] * 128)
        self.assertEqual([n for _, n in sent], [100])


if __name__ == "__main__":
    unittest.main()
