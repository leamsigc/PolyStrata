"""#465 (part 2): the parallel slots when a long prompt gives way, a window fails, a slot leaks or a conversation returns.

The same fake engine and helpers as serve/test_parallel.py (FakeEngineCase); split out because the whole file took
about two minutes in one piece."""
import json
import queue
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock
from serve import test_parallel as tp


class ParallelServiceYield(tp.FakeEngineCase):
    """Requests that give way to each other, and what happens to a slot when the engine misbehaves."""

    def test_cancelled_slot_keeps_its_next_owners_claim(self):
        """The BDONE waiter may finish before the cancelled request returns from handing it the slot.

        Adapted from johnfink8/sfnx#16 (MIT, Copyright (c) 2026 John Fink; license terms in LICENSE):
        finish that wait and let the next owner claim the slot before the previous request's cleanup
        resumes. No sleeps decide which owner wins.
        """
        self.start(2)
        e = self.engine
        e.QUARANTINE_S = 1.0                 # a broken fake protocol must not wait the production quarantine
        with e.slot_cv:
            e.slot_busy[1] = True
            e.slot_claims.add(1)
        request = e.generate_batched(list(b"LONGREPLY please"), 60, {}, threading.Event())
        received = 0
        for token in request:
            received += token is not None
            if received == 3:
                break
        self.assertEqual(e.slot_live[0]["state"], "decoding")
        claimed = []

        class CompleteThenClaim:
            def __init__(self, target, daemon=None):
                self.target = target

            def start(self):
                self.target()                         # the real waiter consumes the fake engine's BDONE
                with e.slot_cv:
                    claimed.append(not e.slot_busy[0])
                    e.slot_busy[0] = True
                    e.slot_claims.add(0)               # the waiting request takes the now-free slot

        with mock.patch.object(tp.server.threading, "Thread", CompleteThenClaim):
            request.close()
        self.assertEqual(claimed, [True], "the stopped slot did not reach BDONE and become free")
        self.assertIn(0, e.slot_claims, "the old request erased the new owner's claim")
        self.assertTrue(e.slot_busy[0])
        self.assertNotIn(0, e.slot_releasing)

    def test_a_restart_during_the_release_keeps_the_new_engines_claim(self):
        """#5657 / #4451: the engine restarts while an old request hands its slot back (between its generation check and
        the hand-over).  The new engine's request already holds slot 0 in the NEW claim set; the old request's release
        must not take that claim away, nor mark the new engine's slot as releasing.  No sleeps: the restart is played
        inside the BSTOP send."""
        self.start(2)
        e = self.engine
        e.QUARANTINE_S = 1.0
        born = e.gen
        with e.slot_cv:
            e.slot_busy[0] = True
            e.slot_claims.add(0)
        old = (e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_claims, e.slot_releasing)
        new_claims, new_releasing = {0}, set()

        def bstop_then_restart(line):
            e.gen = born + 1                                   # restart(): the number first, then the new objects
            e.slot_q = [queue.Queue(), queue.Queue()]
            e.slot_busy = [True, False]
            e.slot_held = [[], []]
            e.slot_claims, e.slot_releasing = new_claims, new_releasing
        try:
            with mock.patch.object(e, "_send", bstop_then_restart):
                e._release_slot_when_done(0, None, born)
            self.assertIn(0, new_claims, "the old request's release erased the new engine's claim")
            self.assertNotIn(0, new_releasing, "the old request's release marked the new engine's slot")
        finally:
            e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_claims, e.slot_releasing = old

    def test_a_restart_during_admit_drain_keeps_the_new_engines_slot(self):
        """#4451 / #5657: the engine restarts while generate_batched()'s finally block drains an interrupted admission.
        The stale generation check computed before the drain must not clear the NEW engine's slot_busy, slot_claims
        or slot_live."""
        self.start(2)
        e = self.engine
        born = e.gen
        with e.slot_cv:
            e.slot_busy[1] = True
            e.slot_claims.add(1)
        request = e.generate_batched(list(b"long " * 400), 60, {}, threading.Event())
        for tok in request:
            if tok is None:
                break
        old = (e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_used, e.slot_live, e.slot_claims, e.slot_releasing)
        new_live = {"slot": 0, "state": "decoding"}
        new_busy = [True, False]
        new_claims, new_releasing = {0}, set()
        new_live_slots = [new_live, None]

        def drain_then_restart(until, timeout=None, born=None, lines_q=None):
            e.gen = born + 1                                   # restart(): gen advances, then new slot tables
            e.slot_q = [queue.Queue(), queue.Queue()]
            e.slot_busy = new_busy
            e.slot_held = [[], []]
            e.slot_used = [0.0, 0.0]
            e.slot_live = new_live_slots
            e.slot_claims, e.slot_releasing = new_claims, new_releasing
            return None

        try:
            with mock.patch.object(e, "_drain_control", side_effect=drain_then_restart):
                request.close()
            self.assertTrue(new_busy[0], "the old request's finally freed the new engine's active slot")
            self.assertIn(0, new_claims, "the old request's finally erased the new engine's claim")
            self.assertIs(new_live_slots[0], new_live, "the old request's finally cleared the new engine's live view")
        finally:
            e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_used, e.slot_live, e.slot_claims, e.slot_releasing = old
            e._send("STOP")

    def test_a_restart_during_quarantine_keeps_the_new_engines_slot(self):
        """#4451 / #5657: _quarantine_control must capture the old engine's slot tables before checking self.gen == born
        so a restart right before entry or during the quarantine wait cannot mutate the NEW engine's slot state."""
        self.start(2)
        e = self.engine
        born = e.gen
        old = (e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_claims, e.slot_releasing)

        class SyncThread:
            def __init__(self, target, daemon=None):
                self.target = target

            def start(self):
                self.target()

        # Case 1: restart already happened before _quarantine_control enters
        new_busy = [True, False]
        new_claims, new_releasing = {0}, set()
        try:
            e.gen = born + 1
            e.slot_q = [queue.Queue(), queue.Queue()]
            e.slot_busy = new_busy
            e.slot_held = [[], []]
            e.slot_claims, e.slot_releasing = new_claims, new_releasing
            with mock.patch.object(tp.server.threading, "Thread", SyncThread), \
                    mock.patch.object(e, "_drain_control", return_value=None):
                e._quarantine_control("BADM", born, queue.Queue(), 0, False)
            self.assertTrue(new_busy[0], "pre-entry restart: quarantine cleared the new engine's slot")
            self.assertIn(0, new_claims, "pre-entry restart: quarantine erased the new engine's claim")
            self.assertNotIn(0, new_releasing, "pre-entry restart: quarantine marked the new engine's slot releasing")
        finally:
            e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_claims, e.slot_releasing = old

        # Case 2: restart lands after self.gen == born is checked inside quarantine run()
        with e.slot_cv:
            e.slot_busy[0] = True
            e.slot_claims.add(0)
        new_busy = [True, False]
        new_claims, new_releasing = {0}, set()

        def alive_then_restart():
            e.gen = born + 1
            e.slot_q = [queue.Queue(), queue.Queue()]
            e.slot_busy = new_busy
            e.slot_held = [[], []]
            e.slot_claims, e.slot_releasing = new_claims, new_releasing
            return False

        try:
            with mock.patch.object(tp.server.threading, "Thread", SyncThread), \
                    mock.patch.object(e, "_drain_control", return_value="BADM 0 1\n"), \
                    mock.patch.object(e, "alive", side_effect=alive_then_restart):
                e._quarantine_control("BADM", born, queue.Queue(), 0, False)
            self.assertTrue(new_busy[0], "mid-quarantine restart: quarantine cleared the new engine's busy slot")
            self.assertIn(0, new_claims, "mid-quarantine restart: quarantine erased the new engine's claim")
            self.assertNotIn(0, new_releasing, "mid-quarantine restart: quarantine touched the new engine's releasing")
        finally:
            e.gen, e.slot_q, e.slot_busy, e.slot_held, e.slot_claims, e.slot_releasing = old

    def test_a_long_prompt_gives_way_to_a_short_one(self):
        """#656: a long solo prompt read gives way at a chunk boundary; the short request is answered first, then the
        long one goes on (in the slot its part waited in) and is answered too."""
        self.start(2)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        # the long read takes ~1 s (3,000 tokens, 32 a chunk, 10 ms a chunk): the short one did not wait for it
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        self.assertFalse(any(self.engine.slot_busy))

    def test_the_way_is_asked_between_far_apart_progress_lines(self):
        """#656 when the PP lines come far apart (the pipelined groups' read in pieces of one chunk: one PP per piece,
        at its end): the BYIELD goes out while the engine is quiet, so the read gives way at the first boundary after
        the short request came.  Asked only at a PP line, it reached the engine after that boundary's check and the
        read gave way one piece later."""
        self.start(2, more=["--pp-every", "80"])   # a boundary every 80 chunks (~0.8 s): one in this read
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertEqual([int(x.split()[2]) for x in yields], [80 * 32], yields)

    def test_three_requests_long_long_short_do_not_deadlock(self):
        """ENGINE_REVIEW finding 1 (0.1.41 check): two long prompts fill both slots, a short one arrives a moment later
        and wants one of them (the yield path).  The reviewer's repro: long, long, short at 0.25 s steps.  Every
        request must be answered; none may wait on the control lock that the yielding read holds."""
        self.start(2)
        texts = ["long " * 600, "lung " * 600, "short"]
        res, errors = {}, []

        def go(t):
            t0 = time.time()
            try:
                r = self.chat(t, max_tokens=64)
                res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
            except Exception as e:      # noqa: BLE001 - a timeout is the failure this test looks for
                errors.append((t[:6], repr(e)))
        threads = []
        for t in texts:
            th = threading.Thread(target=go, args=(t,))
            th.start()
            threads.append(th)
            time.sleep(0.25)
        for th in threads:
            th.join(45)
        self.assertFalse(any(th.is_alive() for th in threads), "a request never finished (deadlock)")
        self.assertEqual(errors, [])
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 3)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)

    def test_an_admission_gives_way_too(self):
        """The same while another request decodes in a slot: the long one is being admitted, a short one waits."""
        self.start(3)
        bg = threading.Thread(target=lambda: self.chat("background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_an_admission_is_asked_between_far_apart_progress_lines(self):
        """As above for a read admitted beside a decoding slot (BGEN, `ask()`): with one PP line per 80 chunks the
        short request's BYIELD still reaches the first boundary."""
        self.start(3, more=["--pp-every", "80"])
        bg = threading.Thread(target=lambda: self.chat("LONGREPLY background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        log = self.log.read_text().splitlines()
        admitted = [x.split() for x in log if x.startswith("BGEN ") and int(x.split()[2]) > 2600]
        self.assertTrue(admitted, log)                                 # the long read was an admission
        yields = [x.split()[1:] for x in log if x.startswith("YIELD ")]
        self.assertEqual(yields[:1], [[admitted[0][1], str(80 * 32)]], log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_no_way_given_to_a_long_one(self):
        """Two prompts of about the same length: no BYIELD (it only goes to a much shorter one)."""
        self.start(2)
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_no_way_given_to_a_long_one_between_far_apart_progress_lines(self):
        """The ask between PP lines keeps the rule: a waiting request about as long gets no BYIELD there either."""
        self.start(2, more=["--pp-every", "80"])
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_left_alone_it_goes_back_to_the_solo_path(self):
        """A request decoding in a slot whose neighbour finished goes back to the solo path (MTP drafts), continued
        from its slot - only with an engine that keeps the slots' conversations (INFO slot_cache=1)."""
        self.start(2, slot_cache=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        # solo, then both in slots, then the long one alone again: a GEN after the BGENs
        self.assertIn("BGEN", kinds)
        self.assertEqual(kinds[-1], "GEN", kinds)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)

    def test_next_turn_goes_back_to_its_slot(self):
        self.start(2)
        a = "conversation A, first turn"
        r1 = {}
        th = threading.Thread(target=lambda: r1.setdefault("x", self.chat("blocker LONGREPLY", max_tokens=200)))
        th.start()
        time.sleep(0.05)
        first = self.chat(a)
        th.join(30)
        deadline = time.time() + 10                     # a slot left at its stop token is freed at its BDONE
        while not [h for h in self.engine.slot_held if h] and time.time() < deadline:
            time.sleep(0.02)
        held = [h for h in self.engine.slot_held if h]
        self.assertTrue(held, "a finished slot request keeps what its slot holds")
        # the held tokens are the prompt and every token fed: all of the reply but its last token
        reply = list(b"ok, done.") + [257]
        mine = [h for h in held if h[-len(reply) + 1:] == reply[:-1] and bytes(x for x in h if x < 256).find(b"conversation A") >= 0]
        self.assertEqual(len(mine), 1, held)
        slot = self.engine.slot_held.index(mine[0])
        self.assertEqual(self.engine.pick_slot(mine[0] + [10, 11]), slot)
        self.assertEqual(first["choices"][0]["message"]["content"], "ok, done.")

    def test_a_failed_window_names_its_error(self):
        # #997 #890: a batch window fails while every request reads its own slot's lines, so no request reads the
        # engine's ERR line before it exits; the server's note on the death gives it instead of a guess
        self.start(2, fail=True)
        errors = []

        def go(t):
            try:
                self.chat(t)
            except urllib.error.HTTPError as e:
                errors.append(e.code)

        threads = [threading.Thread(target=go, args=(t,)) for t in ("first question LONGREPLY", "second question")]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(len(errors), 2, errors)
        note = self.engine.death_note()
        self.assertIn("exited (code 1)", note)
        self.assertIn("verify batch: layer 34 never rang (graph finished)", note)

    def test_nonfinite_in_batch_mode(self):
        """#879 in --batch mode: DONE ... nonfinite on the solo path or at an admission (nothing emitted yet) sends the
        request again once; BDONE ... nonfinite in a slot ends the reply that had started, as "length"."""
        self.start(2)
        self.assertEqual(self.chat("NFSOLO alone")["choices"][0]["message"]["content"], "ok, done.")
        gens = [x for x in self.log.read_text().splitlines() if x.startswith("GEN")]
        self.assertEqual(len(gens), 2, gens)                              # sent again once
        res = self.race("first question LONGREPLY", "NFADMIT second")
        self.assertEqual(res["NFADMIT second"][0], "ok, done.")
        self.assertEqual(res["first question LONGREPLY"][0], "ok, " + "la " * 15 + "done.")
        self.assertTrue(any(x.startswith("BGEN") for x in self.log.read_text().splitlines()))
        out = {}

        def go(t):
            body = {"messages": [{"role": "user", "content": t}], "max_tokens": 64, "reasoning_effort": "none"}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                out[t] = json.loads(r.read().decode())["choices"][0]
        a = threading.Thread(target=go, args=("third question LONGREPLY",))
        a.start()
        time.sleep(0.15)
        go("NFSLOT fourth")
        a.join(30)
        c = out["NFSLOT fourth"]
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("ok", "length"))
        self.assertEqual(out["third question LONGREPLY"]["message"]["content"], "ok, " + "la " * 15 + "done.")
        # the engine dropped that slot's state: the server does not route the conversation's next turn to it
        self.assertFalse([h for h in self.engine.slot_held if bytes(t & 255 for t in h).find(b"NFSLOT") >= 0])
        with self.svc.status_lock:
            self.assertEqual(self.svc.live_reqs, {})

    def test_a_continued_request_reports_its_own_prompt_reuse(self):
        """A request STOPped on the solo path and continued in a slot (or back on the solo path) is sent again as its
        prompt + what it generated, and the engine holds all of that: the usage must still split the request's OWN
        prompt (input_tokens + cache_read_input_tokens = the prompt, input_tokens >= 1).  input_tokens 0 makes Claude
        Code count the prompt twice (message_start's input_tokens + cache_read_input_tokens): "Prompt is too long"
        at half the context."""
        self.start(2, slot_cache=True, reuse=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.message("LONGREPLY please", 200)))
        long.start()
        time.sleep(0.05)
        self.message("short", 200)
        long.join(30)
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertIn("BGEN", kinds)                    # it was continued: the case under test
        u = res["long"]["usage"]
        prompt = self.svc.history[[h["output_tokens"] for h in self.svc.history].index(
            max(h["output_tokens"] for h in self.svc.history))]["prompt_total"]
        self.assertGreaterEqual(u["input_tokens"], 1, u)
        self.assertEqual(u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"], prompt, u)
        self.assertEqual(u["cache_read_input_tokens"], 3, u)    # the first read's reuse, not the continuation's

    def test_a_slot_request_ended_by_its_stop_token_reports_the_slot_leg(self):
        """#1869: the consumer leaves at the stop token, before the BDONE: the request kept the admission's one token and
        its few ms.  Its figures are the slot leg's now (finish=stop was the broken case, finish=length read the BDONE)."""
        import serve.server as server
        self.start(2, slot_cache=True, reuse=True, more=("--readfield",))
        res = {}
        with mock.patch.object(server, "EOS_IDS", {257}):          # the fake engine's stop token
            a = threading.Thread(target=lambda: res.setdefault("a", self.chat("List three primes please", 200)))
            b = threading.Thread(target=lambda: res.setdefault("b", self.chat("Name two rivers in Germany", 200)))
            a.start(); b.start(); a.join(30); b.join(30)
        self.assertEqual(len(self.svc.history), 2)
        for h in self.svc.history:
            self.assertEqual(h["engine_generated"], h["output_tokens"], h)
            self.assertGreaterEqual(h["decode_ms"], 1.0, h)
        for r in res.values():
            t = r["timings"]
            self.assertEqual(t["prompt_n"] + t["cache_n"], r["usage"]["prompt_tokens"], t)
            self.assertEqual(t["predicted_n"], 10, t)
        self.assertFalse(any(self.engine.slot_busy))                 # the slots are free (no BDONE left for a wait)

    def test_a_request_moved_between_solo_and_slot_keeps_its_totals(self):
        """#1869/#1870: a request that read its prompt and decoded on the solo path, was STOPped when another arrived and
        went on in a slot (its admission copies the held prefix: prompt_read 1, one token) reports the prompt it read and
        the decode time and tokens of ALL its legs, not the last one's."""
        self.start(2, slot_cache=True, reuse=True, more=("--readfield",))
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.25)                                   # a few solo tokens first
        self.chat("short", max_tokens=200)
        long.join(30)
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertEqual(kinds[:2], ["GEN", "BGEN"], kinds)           # solo, then continued in a slot: the case under test
        n = res["long"]["usage"]["completion_tokens"]
        row = max(self.svc.history, key=lambda h: h["output_tokens"])
        self.assertEqual(row["engine_generated"], n, row)
        self.assertGreater(row["decode_ms"], 20.0 * 3, row)          # the solo leg's STEP-long tokens are in it
        self.assertGreater(row["prompt_read"], 1, row)                # the first read, not the copy leg's 1
        t = res["long"]["timings"]
        self.assertEqual(t["prompt_n"] + t["cache_n"], res["long"]["usage"]["prompt_tokens"], t)
        self.assertEqual(t["cache_n"], 3, t)                          # the first read's reuse only
        self.assertGreater(t["predicted_ms"], 60.0, t)

    def test_a_continued_leg_shows_the_requests_own_clocks(self):
        """A request that decoded on the solo path and went on in a slot: the slot's live view shows the request's
        elapsed time and its mean rate since its first token.  Each admission started both clocks again while the
        tokens counted the reply so far, so a request continued in a slot showed a rate several times too high."""
        self.start(2, slot_cache=True)
        e, rows = self.engine, []
        with ThreadPoolExecutor(max_workers=2) as pool:
            long = pool.submit(self.chat, "LONGREPLY please", max_tokens=200)
            # Thread startup and HTTP admission do not count toward the request's clock.
            deadline = time.monotonic() + 15
            while not long.done() and time.monotonic() < deadline:
                solo = e._solo_live
                if solo and solo["generated"] > 10 and time.time() - solo["started"] >= 0.35:
                    break
                time.sleep(0.005)
            else:
                if long.done():
                    long.result()
                self.fail(f"long request never reached solo decode: {e._solo_live}")
            short = pool.submit(self.chat, "short", max_tokens=200)
            while not short.done():                         # the short reply has only 10 tokens
                rows += [r for r in e.slots_view() if r["state"] == "decoding" and r["generated"] > 10]
                time.sleep(0.005)
            short.result()
            long.result(timeout=30)
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertEqual(kinds[:2], ["GEN", "BGEN"], kinds)           # solo, then continued in a slot
        self.assertTrue(rows)
        self.assertGreaterEqual(min(r["elapsed_s"] for r in rows), 0.3, rows)   # since the request began
        self.assertLess(max(r["tok_s"] for r in rows), 1.5 / 0.02, rows)       # the fake engine: a token per 0.02 s

    def test_a_leaked_busy_slot_does_not_hang_the_next_request(self):
        """#1603: a slot whose busy flag has no owner (no request holds it, no BDONE wait is running) kept every later
        request waiting for a slot nothing would free: running 0, queued 0, and the frozen-engine check never looked.
        The waiting request is now counted (admitting), the slot is given back after ORPHAN_SLOT_S, and it is
        answered."""
        self.start(2)
        e = self.engine
        e.ORPHAN_SLOT_S = 0.4
        with e.slot_cv:
            e.slot_busy[0] = e.slot_busy[1] = True       # the leak: busy, claimed by nobody, nothing ending them
        # the solo path needs a quiet engine; a busy flag sends the request to the slot path, which waits
        res, errs = {}, []
        def go():
            try:
                res["r"] = self.chat("after the leak", max_tokens=16)
            except Exception as ex:                       # noqa: BLE001
                errs.append(ex)
        t = threading.Thread(target=go)
        t0 = time.time()
        t.start()
        seen = []
        while t.is_alive() and time.time() - t0 < 20:
            live = self.get("/metrics")["live"]
            seen.append((live.get("running"), live.get("queued"), live.get("admitting")))
            time.sleep(0.05)
        t.join(5)
        self.assertEqual(errs, [])
        self.assertFalse(t.is_alive(), "the request hung on a slot nobody owns")
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        # while it waited it was visible: running as a request, and counted as waiting for a slot - never 0 / 0 / 0
        self.assertTrue(any(r == 1 and a == 1 for r, q, a in seen), seen)
        first = next(i for i, x in enumerate(seen) if sum(v or 0 for v in x))
        self.assertTrue(all(sum(v or 0 for v in x) for x in seen[first:-1]), seen)   # never invisible once it arrived
        self.assertEqual(e.admitting, 0)
        self.assertEqual(e.slot_claims, set())

    def test_an_owned_busy_slot_is_never_taken(self):
        """The leak check frees only slots with no owner: a slot a request holds stays busy however long it waits."""
        self.start(2)
        e = self.engine
        e.ORPHAN_SLOT_S = 0.0
        with e.slot_cv:
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.slot_busy[1] = True
            e.slot_releasing.add(1)
            self.assertEqual(e._reap_orphan_slots(), [])
            self.assertEqual(e.slot_busy, [True, True])
            e.slot_claims.discard(0)
            self.assertEqual(e._reap_orphan_slots(), [0])
            self.assertEqual(e.slot_busy, [False, True])

    def test_a_parallel_request_does_not_wait_for_the_fifo_on_a_loaded_engine(self):
        """#1603: parallel requests used to take the FIFO (held by an image encode, /v1/vram, load) just to find the
        engine loaded; between 'queued' and 'running' they were neither.  Loaded: no fifo.  Unloaded: they wait for it
        and are counted as queued the whole time."""
        self.start(2)
        self.assertEqual(self.chat("warm")["choices"][0]["message"]["content"], "ok, done.")
        self.svc.fifo.acquire()
        try:
            r = self.chat("with the fifo held")             # would block here before
            self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        finally:
            self.svc.fifo.release()
        import serve.server as server
        script, real = Path(self.tmp.name) / "fake_strata.py", server.subprocess.Popen
        patch = mock.patch.object(server.subprocess, "Popen",      # the reload starts the fake again
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.engine.unload()
        self.svc.fifo.acquire()
        res = {}
        t = threading.Thread(target=lambda: res.setdefault("r", self.chat("reloads", max_tokens=16)))
        t.start()
        try:
            deadline = time.time() + 10
            live = {}
            while time.time() < deadline:
                live = self.get("/metrics")["live"]
                if live.get("queued"):
                    break
                time.sleep(0.05)
            self.assertEqual(live.get("queued"), 1, live)    # waiting for the fifo: queued, not nothing
            self.assertEqual(live.get("running"), 0, live)
        finally:
            self.svc.fifo.release()
        t.join(60)
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.get("/metrics")["live"]["queued"], 0)

    def test_long_prompt_does_not_yield_to_heavy_waiter_or_lose_progress_on_concurrent_arrival(self):
        """A long prompt must not BYIELD to a heavy waiter (> 2048 tokens), and a concurrent arrival
        entering generate_batched() must not clobber the active ctl owner's progress or reused count."""
        source = tp.FAKE_BATCH.replace("READY 4096 stop", "READY 16384 stop", 1)
        source = source.replace("CH = 32", "CH = 64", 1)
        anchor = "        given = None\n"
        self.assertEqual(source.count(anchor), 1)
        source = source.replace(
            anchor,
            '        if REUSE:\n            print(f"RESUME {reused(ids)}", flush=True)\n' + anchor,
            1,
        )
        with mock.patch.object(tp, "FAKE_BATCH", source):
            self.start(2, reuse=True)
        e = self.engine
        orig_shorter = e._shorter_waiting
        observed_leg1 = []
        observed_all = []

        def tracked_shorter(plen, live=None):
            with e.slot_cv:
                waiters = [w[0] for w in e.wait_lens]
            res = orig_shorter(plen, live=live)
            if plen > 9000 and waiters:
                rec = (e.progress, e.reused, res, waiters)
                observed_all.append(rec)
                if not (isinstance(live, dict) and live.get("generated")):
                    observed_leg1.append(rec)
            return res

        long_q = "long " * 2000   # ~10,000 tokens
        waiter_q = "wait " * 500  # ~2,500 tokens (> YIELD_WAITER_MAX_TOKENS)
        replies, errors = {}, []

        def run_req(name, text):
            try:
                replies[name] = self.chat(text, max_tokens=32)["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                errors.append((name, repr(exc)))

        with mock.patch.object(e, "_shorter_waiting", side_effect=tracked_shorter):
            t_long = threading.Thread(target=run_req, args=("long", long_q))
            t_long.start()
            deadline = time.time() + 10.0
            while time.time() < deadline and (e.progress is None or e.reused != 3):
                time.sleep(0.005)
            before_prog = e.progress
            self.assertIsNotNone(before_prog, "active long prefill never reported PP")
            self.assertEqual(e.reused, 3, "active long prefill never reported RESUME")

            t_wait = threading.Thread(target=run_req, args=("waiter", waiter_q))
            t_wait.start()
            t_long.join(30)
            t_wait.join(30)

        self.assertEqual(errors, [])
        self.assertFalse(t_long.is_alive())
        self.assertFalse(t_wait.is_alive())
        self.assertEqual(replies, {"long": "ok, done.", "waiter": "ok, done."})
        self.assertTrue(observed_leg1, "heavy waiter never overlapped active long prefill")
        for prog, reused, yielded, waiters in observed_leg1:
            self.assertIsNotNone(prog, "concurrent arrival clobbered active prefill progress")
            self.assertGreaterEqual(prog[0], before_prog[0], (prog, before_prog))
            self.assertEqual(reused, 3, "concurrent arrival clobbered active prefill reused count")
            self.assertFalse(yielded, (prog, reused, waiters))
        for prog, reused, yielded, waiters in observed_all:
            self.assertFalse(yielded, (prog, reused, waiters))
        log = self.log.read_text().splitlines()
        self.assertFalse(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(e.slot_busy))

    def test_bgen_admission_does_not_yield_to_heavy_waiter_or_lose_progress_on_concurrent_arrival(self):
        """With a background slot decoding, BGEN admission's ask() must not lose progress/reused on concurrent
        arrival and must not BYIELD to a heavy (> 2048 tokens) waiter."""
        source = tp.FAKE_BATCH.replace("READY 4096 stop", "READY 16384 stop", 1)
        source = source.replace("CH = 32", "CH = 64", 1)
        anchor = "        given = None\n"
        self.assertEqual(source.count(anchor), 1)
        source = source.replace(
            anchor,
            '        if REUSE:\n            print(f"RESUME {reused(ids)}", flush=True)\n' + anchor,
            1,
        )
        with mock.patch.object(tp, "FAKE_BATCH", source):
            self.start(3, reuse=True)
        e = self.engine
        orig_shorter = e._shorter_waiting
        observed_bgen = []

        def tracked_shorter(plen, live=None):
            with e.slot_cv:
                waiters = [w[0] for w in e.wait_lens]
            res = orig_shorter(plen, live=live)
            if plen > 9000 and waiters and isinstance(live, dict) and not live.get("generated"):
                observed_bgen.append((e.progress, e.reused, res, waiters))
            return res

        long_q = "long " * 2000   # ~10,000 tokens
        waiter_q = "wait " * 500  # ~2,500 tokens (> YIELD_WAITER_MAX_TOKENS)
        replies, errors = {}, []

        def run_req(name, text, max_tokens=32):
            try:
                replies[name] = self.chat(text, max_tokens=max_tokens)["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                errors.append((name, repr(exc)))

        with mock.patch.object(e, "_shorter_waiting", side_effect=tracked_shorter):
            t_bg = threading.Thread(target=run_req, args=("bg", "LONGREPLY background", 60))
            t_bg.start()
            time.sleep(0.05)

            t_long = threading.Thread(target=run_req, args=("long", long_q, 32))
            t_long.start()
            deadline = time.time() + 10.0
            while time.time() < deadline:
                in_bgen = any(
                    isinstance(s, dict) and s.get("prompt_tokens", 0) > 9000 and s.get("state") == "reading"
                    for s in e.slot_live
                )
                if in_bgen and e.progress is not None and e.progress[1] > 9000 and e.reused == 3:
                    break
                time.sleep(0.005)
            before_prog = e.progress
            self.assertIsNotNone(before_prog, "active BGEN long prefill never reported PP")
            self.assertGreater(before_prog[1], 9000, before_prog)
            self.assertEqual(e.reused, 3, "active BGEN long prefill never reported RESUME")

            t_wait = threading.Thread(target=run_req, args=("waiter", waiter_q, 32))
            t_wait.start()
            t_long.join(30)
            t_wait.join(30)
            t_bg.join(30)

        self.assertEqual(errors, [])
        self.assertFalse(t_bg.is_alive() or t_long.is_alive() or t_wait.is_alive())
        self.assertEqual(replies["long"], "ok, done.")
        self.assertEqual(replies["waiter"], "ok, done.")
        self.assertTrue(observed_bgen, "heavy waiter never overlapped active BGEN prefill")
        for prog, reused, yielded, waiters in observed_bgen:
            self.assertIsNotNone(prog, "concurrent arrival clobbered active BGEN progress")
            self.assertGreaterEqual(prog[0], before_prog[0], (prog, before_prog))
            self.assertEqual(reused, 3, "concurrent arrival clobbered active BGEN reused count")
            self.assertFalse(yielded, (prog, reused, waiters))
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("BGEN ") and int(x.split()[2]) > 9000 for x in log), log)
        self.assertFalse(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(e.slot_busy))

    def test_bgen_yield_without_trailing_pp_or_resume_prevents_redundant_leg2_yield(self):
        """A BGEN leg that yields near completion without a trailing PP or RESUME must preserve both
        YIELDED prompt_read and DONE reused into leg 2 so a new short waiter cannot trigger a second BYIELD."""
        source = tp.FAKE_BATCH.replace("READY 4096 stop", "READY 8192 stop", 1)
        source = source.replace("slot_ids = {}", "slot_ids = {}\nyielded_slots = set()", 1)
        old_loop = """        given = None
        for q in range(CH, len(ids) - 1, CH):"""
        self.assertEqual(source.count(old_loop), 1)
        patched_loop = """        given = None
        if slot is not None and len(ids) > 2500:
            if slot not in yielded_slots:
                print(f"PP 640 {len(ids)} 1 1", flush=True)
                deadline_y = time.time() + 10.0
                while time.time() < deadline_y and given is None:
                    try:
                        l2 = lines.get(timeout=0.02)
                    except queue.Empty:
                        continue
                    if l2 and l2.startswith("BYIELD "):
                        ys = int(l2.split()[1])
                        if ys == slot:
                            given = (ys, len(ids) - 200)
                    elif l2 == "STOP":
                        stop.set()
                        break
                    elif l2:
                        lines.put(l2)
                if given:
                    yielded_slots.add(slot)
            else:
                # Quiet window > 0.5s with no PP so _control()'s on_quiet=ask runs while short2 waits.
                quiet_until = time.time() + 0.75
                while time.time() < quiet_until and given is None:
                    try:
                        l2 = lines.get(timeout=0.02)
                    except queue.Empty:
                        continue
                    if l2 and l2.startswith("BYIELD "):
                        ys = int(l2.split()[1])
                        if ys == slot:
                            given = (ys, len(ids) - 100)
                    elif l2 == "STOP":
                        stop.set()
                        break
                    elif l2:
                        lines.put(l2)
        for q in ([] if (slot is not None and len(ids) > 2500) else range(CH, len(ids) - 1, CH)):"""
        source = source.replace(old_loop, patched_loop, 1)
        with mock.patch.object(tp, "FAKE_BATCH", source):
            self.start(3, reuse=True)
        e = self.engine
        orig_shorter = e._shorter_waiting
        orig_send_gen = e._send_gen
        leg2_checks = []
        leg2_bgen_sent = threading.Event()
        long_bgens = 0

        def tracked_send_gen(cmd, max_new, keys, prompt, *args, **kwargs):
            nonlocal long_bgens
            if cmd == "BGEN" and len(prompt) > 2500:
                long_bgens += 1
                if long_bgens == 2:
                    leg2_bgen_sent.set()
            return orig_send_gen(cmd, max_new, keys, prompt, *args, **kwargs)

        def tracked_shorter(plen, live=None):
            with e.slot_cv:
                waiters = [w[0] for w in e.wait_lens]
            res = orig_shorter(plen, live=live)
            if plen > 2500 and leg2_bgen_sent.is_set() and waiters:
                leg2_checks.append((
                    live.get("prompt_read") if isinstance(live, dict) else None,
                    live.get("initial_reused") if isinstance(live, dict) else None,
                    e._remaining_unread(plen, live=live),
                    res,
                    waiters,
                ))
            return res

        long_q = "long " * 600  # ~3,037 tokens
        replies, errors = {}, []

        def run_req(name, text, max_tokens=60):
            try:
                replies[name] = self.chat(text, max_tokens=max_tokens)["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                errors.append((name, repr(exc)))

        with mock.patch.object(e, "_send_gen", side_effect=tracked_send_gen), \
                mock.patch.object(e, "_shorter_waiting", side_effect=tracked_shorter):
            t_bg = threading.Thread(target=run_req, args=("bg", "LONGREPLY background", 120))
            t_bg.start()
            time.sleep(0.05)

            t_long = threading.Thread(target=run_req, args=("long", long_q, 32))
            t_long.start()
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if any(isinstance(s, dict) and s.get("prompt_tokens", 0) > 2500 and s.get("state") == "reading"
                       for s in e.slot_live):
                    break
                time.sleep(0.005)

            # Short waiter 1 causes leg 1 to BYIELD at len(ids) - 200 (no trailing PP, no RESUME).
            t_short1 = threading.Thread(target=run_req, args=("short1", "short1", 16))
            t_short1.start()

            # As soon as leg 2 sends its BGEN, queue short waiter 2 during leg 2's 0.75s quiet pre-PP window.
            self.assertTrue(leg2_bgen_sent.wait(timeout=10.0), "leg 2 BGEN never started after leg 1 BYIELD")
            t_short2 = threading.Thread(target=run_req, args=("short2", "short2", 16))
            t_short2.start()

            t_long.join(30)
            t_short1.join(30)
            t_short2.join(30)
            t_bg.join(30)

        self.assertEqual(errors, [])
        self.assertFalse(t_bg.is_alive() or t_long.is_alive() or t_short1.is_alive() or t_short2.is_alive())
        self.assertEqual(replies["long"], "ok, done.")
        self.assertEqual(replies["short1"], "ok, done.")
        self.assertEqual(replies["short2"], "ok, done.")
        self.assertTrue(leg2_checks, "leg 2 on_quiet ask() never ran while short2 waited")
        for prompt_read, init_reused, rem_pair, yielded, waiters in leg2_checks:
            self.assertGreater(prompt_read, 2500, leg2_checks)
            self.assertEqual(init_reused, 3, "DONE reused was not backfilled into leg 2 initial_reused")
            self.assertEqual(rem_pair[0], 200, rem_pair)
            self.assertFalse(yielded, (prompt_read, init_reused, rem_pair, waiters))
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertEqual(len(yields), 1, yields)
        self.assertFalse(any(e.slot_busy))

    def test_solo_promotion_into_bgen_never_yields_in_ask(self):
        """A solo request that already emitted output tokens (out non-empty) promoted into BGEN must
        never call _shorter_waiting or send BYIELD in ask() even while a tiny request waits."""
        self.start(2, slot_cache=True)
        e = self.engine
        orig_shorter = e._shorter_waiting
        orig_send_for = e._send_for
        shorter_with_output = []
        byields_sent = []

        def tracked_shorter(plen, live=None):
            if isinstance(live, dict) and live.get("generated"):
                shorter_with_output.append((plen, dict(live)))
            return orig_shorter(plen, live=live)

        def tracked_send_for(born, line):
            if isinstance(line, str) and line.startswith("BYIELD "):
                byields_sent.append(line)
            return orig_send_for(born, line)

        long_solo = "LONGREPLY " + "pad " * 600  # ~2,440 tokens; exceeds 512 min remaining
        replies, errors = {}, []

        def run_req(name, text, max_tokens=200):
            try:
                replies[name] = self.chat(text, max_tokens=max_tokens)["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                errors.append((name, repr(exc)))

        with mock.patch.object(e, "_shorter_waiting", side_effect=tracked_shorter), \
                mock.patch.object(e, "_send_for", side_effect=tracked_send_for):
            t_long = threading.Thread(target=run_req, args=("long", long_solo, 200))
            t_long.start()
            deadline = time.time() + 15.0
            while time.time() < deadline:
                sl = e._solo_live
                if isinstance(sl, dict) and sl.get("generated", 0) >= 2:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(e._solo_live)
            self.assertGreaterEqual(e._solo_live.get("generated", 0), 2)

            # Arrival stops solo decoding and forces promotion to BGEN while "short" waits on ctl.
            replies["short"] = self.chat("short", max_tokens=32)["choices"][0]["message"]["content"]
            t_long.join(30)

        self.assertEqual(errors, [])
        self.assertFalse(t_long.is_alive())
        self.assertEqual(replies["short"], "ok, done.")
        self.assertEqual(replies["long"], "ok, " + "la " * 15 + "done.")
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("BGEN ") and int(x.split()[2]) > 2400 for x in log), log)
        self.assertEqual(shorter_with_output, [], "ask() consulted _shorter_waiting on a continuation with out")
        self.assertEqual(byields_sent, [], "spurious BYIELD sent during solo->BGEN promotion")
        self.assertFalse(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(e.slot_busy))

    def test_quantum_resume_registers_short_waiter_and_preempts_long_cold_prefill(self):
        """Under max_active_decode=2 and decode_quantum=8, a >2048-token streaming conversation resuming
        decode (out non-empty) registers plen=1 in wait_lens and preempts a long cold prefill."""
        source = tp.FAKE_BATCH.replace("READY 4096 stop", "READY 16384 stop", 1)
        source = source.replace("CH = 32", "CH = 128", 1)
        old_loop = "        for q in range(CH, len(ids) - 1, CH):"
        self.assertEqual(source.count(old_loop), 1)
        # Real engine reuses the slot's cached KV on quantum resume; only cold prefills run the chunk loop.
        source = source.replace(
            old_loop,
            "        for q in ([] if continued(ids)[1] else range(CH, len(ids) - 1, CH)):",
            1,
        )
        with mock.patch.object(tp, "FAKE_BATCH", source):
            self.start(4, reuse=True, more=("--partial-cached",))
        e = self.engine
        e.max_active_decode = tp.server.parse_max_active_decode(2)
        e.decode_quantum = tp.server.parse_decode_quantum(8)

        orig_take = e._take_control
        orig_send = e._send_gen
        resume_plens = []
        resume_ready = threading.Event()
        cold_has_control = threading.Event()
        cold_q = "cold " * 2000  # ~10,000-token cold prefill with the byte tokenizer
        cold_slot = None
        parked_request = None

        def tracked_take(cancel, plen, after_epoch=None, new=False, prompt=None):
            nonlocal parked_request
            if not new and after_epoch is None:
                resume_plens.append(plen)
                # Hold one real quantum resume, leaving the second decode permit for the cold read.
                with e.slot_cv:
                    park = not resume_ready.is_set() and sum(
                        1 for s in e.slot_live if s and s["prompt_tokens"] > 2048 and s["generated"]
                    ) == 3
                    if park:
                        parked_request = cancel
                        resume_ready.set()
                if park and not cold_has_control.wait(15):
                    raise TimeoutError("cold prefill did not acquire control")
            return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, prompt=prompt))

        def resume_waiting():
            return any(w[0] == 1 and w[4] is parked_request for w in e.wait_lens)

        def send_gen(cmd, max_new, keys, prompt, **kwargs):
            nonlocal cold_slot
            if cmd == "BGEN" and len(prompt) >= len(cold_q) and cold_slot is None:
                cold_slot = kwargs["slot"]
                # Register the waiter while the cold read owns control, before its first chunk.
                # The real scheduler must still decide to send BYIELD and the engine must honor it.
                with e.slot_cv:
                    cold_has_control.set()
                    if not e.slot_cv.wait_for(resume_waiting, timeout=15):
                        raise TimeoutError(f"no short continuation waiting: {resume_plens}")
            return orig_send(cmd, max_new, keys, prompt, **kwargs)

        want_long = "ok, " + "la " * 15 + "done."
        # All three streaming prompts exceed YIELD_WAITER_MAX_TOKENS (2048).
        convs = [f"conv{i} " + f"{chr(ord('a') + i)} " * 1150 + " LONGREPLY" for i in range(3)]

        def reply(text, max_tokens=64):
            return self.chat(text, max_tokens=max_tokens)["choices"][0]["message"]["content"]

        with mock.patch.object(e, "_take_control", tracked_take), \
                mock.patch.object(e, "_send_gen", send_gen), ThreadPoolExecutor(max_workers=4) as pool:
            conversations = [pool.submit(reply, p) for p in convs]
            try:
                self.assertTrue(resume_ready.wait(15), (e.slot_live, resume_plens))
                self.assertEqual(pool.submit(reply, cold_q, 32).result(timeout=30), "ok, done.")
            finally:
                cold_has_control.set()
            for conversation in conversations:
                self.assertEqual(conversation.result(timeout=30), want_long)

        self.assertIn(1, resume_plens, f"quantum resume did not register plen=1: {resume_plens}")
        log = self.log.read_text().splitlines()
        self.assertTrue(
            any(x.startswith(f"YIELD {cold_slot} ") for x in log),
            f"long cold prefill did not yield to >2048-token streaming continuation: {log}",
        )
        self.assertFalse(any(e.slot_busy))
        self.assertEqual(e.active_decode_slots, set())
        self.assertEqual(e.slot_paused, set())

    def test_cached_multiturn_foreground_preempts_long_background_prefill(self):
        """A multi-turn foreground prompt (> 2048 total tokens, but ~50 unread after Turn 1) must record its
        cached sequence, estimate low unread tokens in wait_lens, and BYIELD a long background prefill."""
        source = tp.FAKE_BATCH.replace("READY 4096 stop", "READY 16384 stop", 1)
        source = source.replace("CH = 32", "CH = 64", 1)
        source = source.replace("slot_ids = {}", "slot_ids = {}\nrecent_prompt = []", 1)
        old_loop = "        for q in range(CH, len(ids) - 1, CH):"
        self.assertEqual(source.count(old_loop), 1)
        patched_loop = (
            "        lcp_prev = 0\n"
            "        if recent_prompt:\n"
            "            lim = min(len(recent_prompt), len(iids))\n"
            "            while lcp_prev < lim and recent_prompt[lcp_prev] == iids[lcp_prev]:\n"
            "                lcp_prev += 1\n"
            "        start_q = lcp_prev + CH if lcp_prev >= 1000 else CH\n"
            "        for q in range(start_q, len(ids) - 1, CH):"
        )
        source = source.replace(old_loop, patched_loop, 1)
        done_anchor = '        if slot is not None:\n            cont = fin == "length" and max_new > 1'
        self.assertEqual(source.count(done_anchor), 1)
        source = source.replace(
            done_anchor,
            "        if len(iids) >= 1000:\n            recent_prompt = list(iids)\n" + done_anchor,
            1,
        )
        with mock.patch.object(tp, "FAKE_BATCH", source):
            self.start(2, reuse=True, more=("--pp-every", "16"))
        e = self.engine

        def post_messages(messages, max_tokens=32):
            body = {"messages": messages, "max_tokens": max_tokens, "reasoning_effort": "none"}
            req = urllib.request.Request(
                self.base + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())

        fg_body = "foreground context " * 195  # ~3,740 tokens (> YIELD_WAITER_MAX_TOKENS)
        turn1 = post_messages([{"role": "user", "content": fg_body}], max_tokens=32)
        self.assertEqual(turn1["choices"][0]["message"]["content"], "ok, done.")
        self.assertTrue(e._recent_seqs, "Turn 1 solo request was not recorded in _recent_seqs")

        bg_text = "background document " * 335  # ~6,700 tokens
        fg_turn2_msgs = [
            {"role": "user", "content": fg_body},
            {"role": "assistant", "content": "ok, done."},
            {"role": "user", "content": "quick follow up"},
        ]

        orig_take = e._take_control
        orig_send_gen = e._send_gen
        bg_started = threading.Event()
        fg2_wait_plens = []

        def tracked_take(cancel, plen, after_epoch=None, new=False, prompt=None):
            if new:
                fg2_wait_plens.append(plen)
            return (yield from orig_take(cancel, plen, after_epoch=after_epoch, new=new, prompt=prompt))

        def tracked_send_gen(cmd, max_new, keys, prompt, *args, **kwargs):
            res_sg = orig_send_gen(cmd, max_new, keys, prompt, *args, **kwargs)
            if len(prompt) > 5000:
                bg_started.set()
            return res_sg

        res, errors = {}, []

        def run_bg():
            t0 = time.monotonic()
            try:
                r = post_messages([{"role": "user", "content": bg_text}], max_tokens=16)
                res["bg"] = (r["choices"][0]["message"]["content"], time.monotonic() - t0)
            except Exception as exc:  # noqa: BLE001
                errors.append(("bg", repr(exc)))

        def run_fg2():
            t0 = time.monotonic()
            try:
                r = post_messages(fg_turn2_msgs, max_tokens=16)
                res["fg2"] = (r["choices"][0]["message"]["content"], time.monotonic() - t0)
            except Exception as exc:  # noqa: BLE001
                errors.append(("fg2", repr(exc)))

        with mock.patch.object(e, "_take_control", side_effect=tracked_take), \
                mock.patch.object(e, "_send_gen", side_effect=tracked_send_gen):
            t_bg = threading.Thread(target=run_bg)
            t_bg.start()
            self.assertTrue(bg_started.wait(timeout=10.0), "BG prefill never started")
            t_fg2 = threading.Thread(target=run_fg2)
            t_fg2.start()
            t_fg2.join(30)
            t_bg.join(30)

        self.assertEqual(errors, [])
        self.assertFalse(t_bg.is_alive() or t_fg2.is_alive())
        self.assertEqual(res["bg"][0], "ok, done.")
        self.assertEqual(res["fg2"][0], "ok, done.")
        self.assertGreaterEqual(len(fg2_wait_plens), 2, fg2_wait_plens)
        # FG Turn 2 (> 3,750 total tokens) must have registered a small unread estimate, not raw len(prompt).
        self.assertLess(min(fg2_wait_plens), 200, fg2_wait_plens)
        self.assertLess(res["fg2"][1], res["bg"][1], res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(e.slot_busy))

    def test_api_cvec_toggle_clears_recent_seqs(self):
        """Flipping the global control-vector toggle (/api/cvec) clears _recent_seqs immediately."""
        import serve.server as server
        self.start(2)
        e = self.engine
        base = list(range(100, 3850))
        turn2 = base + list(range(9000, 9050))
        e._record_recent_seq(base, len(base), born=e.gen)
        self.assertEqual(e._estimate_waiter_unread(turn2), 50)
        old_state = dict(server.CVEC_STATE)
        try:
            server.CVEC_STATE["loaded"] = True
            server.CVEC_STATE["enabled"] = True
            req = urllib.request.Request(
                self.base + "/api/cvec",
                data=json.dumps({"on": False}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode())
            self.assertEqual(body, {"loaded": True, "enabled": False})
            self.assertEqual(len(e._recent_seqs), 0)
            self.assertEqual(e._estimate_waiter_unread(turn2), len(turn2))
        finally:
            server.CVEC_STATE.clear()
            server.CVEC_STATE.update(old_state)


class YieldPolicy(unittest.TestCase):
    """Unit tests for BYIELD remaining-unread accounting and SRPT guardrails."""

    def _engine(self):
        e = tp.StrataEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.slot_cv = threading.Condition()
        e.wait_lens = []
        return e

    def test_srpt_remaining_unread_inversion_rejected(self):
        e = self._engine()
        e.reused = 4172
        e.progress = (8524, 12379)
        self.assertEqual(e._remaining_unread(12379), (3855, 8207))
        e.wait_lens = [[4518, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379))

    def test_high_kv_reuse_hot_prefill_below_min_remaining_rejected(self):
        e = self._engine()
        e.reused = 17600
        e.wait_lens = [[50, 0.0, True]]
        self.assertEqual(e._remaining_unread(18000), (400, 400))
        self.assertFalse(e._shorter_waiting(18000))

        e_live = self._engine()
        e_live.wait_lens = [[50, 0.0, True]]
        live = {"initial_reused": 17600, "prompt_read": 17600, "prompt_total": 18000}
        self.assertEqual(e_live._remaining_unread(18000, live=live), (400, 400))
        self.assertFalse(e_live._shorter_waiting(18000, live=live))

    def test_min_remaining_boundary(self):
        e = self._engine()
        e.reused = 0
        e.wait_lens = [[50, 0.0, True]]
        e.progress = (489, 1000)  # remaining == 511 < 512
        self.assertEqual(e._remaining_unread(1000), (511, 1000))
        self.assertFalse(e._shorter_waiting(1000))
        e.progress = (488, 1000)  # remaining == 512 == YIELD_MIN_REMAINING_TOKENS
        self.assertEqual(e._remaining_unread(1000), (512, 1000))
        self.assertTrue(e._shorter_waiting(1000))

        # Exact 512 remaining while past half: 4x ratio allows <= 128, rejects 129.
        e.progress = (512, 1024)
        e.wait_lens = [[128, 0.0, True]]
        self.assertTrue(e._shorter_waiting(1024))
        e.wait_lens = [[129, 0.0, True]]
        self.assertFalse(e._shorter_waiting(1024))
        e.progress = (513, 1024)  # remaining == 511
        e.wait_lens = [[50, 0.0, True]]
        self.assertFalse(e._shorter_waiting(1024))

    def test_heavy_waiter_cap(self):
        e = self._engine()
        e.reused = 0
        e.progress = (2000, 16000)
        self.assertEqual(e._remaining_unread(16000), (14000, 16000))
        e.wait_lens = [[2500, 0.0, True]]
        self.assertFalse(e._shorter_waiting(16000))
        e.wait_lens = [[2048, 0.0, True]]
        self.assertTrue(e._shorter_waiting(16000))

    def test_past_half_protection(self):
        e = self._engine()
        e.reused = 0
        e.progress = (10000, 18000)
        self.assertEqual(e._remaining_unread(18000), (8000, 18000))
        e.wait_lens = [[1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(18000))
        e.wait_lens = [[200, 0.0, True]]
        self.assertTrue(e._shorter_waiting(18000))
        e.wait_lens = [[2100, 0.0, True]]
        self.assertFalse(e._shorter_waiting(18000))

        # Past-half also enforces the 4x remaining ratio even when the waiter is <= 1024 tokens.
        e.progress = (2200, 4000)
        e.wait_lens = [[500, 0.0, True]]
        self.assertFalse(e._shorter_waiting(4000))
        e.wait_lens = [[450, 0.0, True]]
        self.assertTrue(e._shorter_waiting(4000))

    def test_exact_half_boundary(self):
        e = self._engine()
        e.reused = 0
        # 1500 is accepted before half (<= 2048 and 1500*2 <= 5000) and rejected at/past half (> 1024).
        e.wait_lens = [[1500, 0.0, True]]
        e.progress = (4999, 10000)  # unread_done*2 == 9998 < 10000
        self.assertTrue(e._shorter_waiting(10000))
        e.progress = (5000, 10000)  # unread_done*2 == 10000 == unread_total
        self.assertFalse(e._shorter_waiting(10000))

        # Odd unread_total: unread_done*2 == unread_total - 1 is still before half.
        e.progress = (5000, 10001)  # 10000 == 10001 - 1
        self.assertTrue(e._shorter_waiting(10001))
        e.progress = (5001, 10001)  # 10002 >= 10001
        self.assertFalse(e._shorter_waiting(10001))

    def test_fresh_only_pp_engine(self):
        e = self._engine()
        e.reused = 4172
        e.progress = (4352, 8207)
        self.assertEqual(e._remaining_unread(12379), (3855, 8207))
        e.wait_lens = [[4518, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379))
        e.wait_lens = [[1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379))
        e.wait_lens = [[200, 0.0, True]]
        self.assertTrue(e._shorter_waiting(12379))

    def test_across_leg_live_continuity(self):
        e = self._engine()
        e.progress = None
        e.reused = 0
        live = {"initial_reused": 4172, "prompt_read": 8524, "prompt_total": 12379}
        self.assertEqual(e._remaining_unread(12379, live=live), (3855, 8207))
        e.wait_lens = [[1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379, live=live))
        e.wait_lens = [[200, 0.0, True]]
        self.assertTrue(e._shorter_waiting(12379, live=live))

        # Once leg 2 resumes from the parked prefix, initial_reused still anchors total_unread.
        e.reused = 8524
        e.progress = (9000, 12379)
        self.assertEqual(e._remaining_unread(12379, live=live), (3379, 8207))

    def test_zero_initial_reused_and_fresh_only_leg2_anchor(self):
        e = self._engine()
        # initial_reused == 0 must not fall back to leg-2's parked self.reused.
        live_zero = {"initial_reused": 0, "prompt_read": 8524, "prompt_total": 12379}
        e.reused = 8524
        e.progress = None
        self.assertEqual(e._remaining_unread(12379, live=live_zero), (3855, 12379))
        e.progress = (9000, 12379)
        self.assertEqual(e._remaining_unread(12379, live=live_zero), (3379, 12379))

        # Fresh-only PP on leg 2 (tot_tok < plen) uses initial_reused to preserve total_unread for past_half.
        live_reused = {"initial_reused": 4172, "prompt_read": 8524, "prompt_total": 12379}
        e.progress = (500, 3855)
        self.assertEqual(e._remaining_unread(12379, live=live_reused), (3355, 8207))
        e.wait_lens = [[1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379, live=live_reused))
        e.wait_lens = [[800, 0.0, True]]
        self.assertTrue(e._shorter_waiting(12379, live=live_reused))

        # Fresh-only PP on leg 2 with initial_reused == 0 keeps full plen as total_unread.
        live_fresh_zero = {"initial_reused": 0, "prompt_read": 8000, "prompt_total": 12000}
        e.progress = (500, 4000)
        self.assertEqual(e._remaining_unread(12000, live=live_fresh_zero), (3500, 12000))
        e.wait_lens = [[1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12000, live=live_fresh_zero))

    def test_mixed_wait_lens_yields_for_short_waiter_alongside_heavy_waiter(self):
        e = self._engine()
        e.reused = 4172
        e.progress = (8524, 12379)
        e.wait_lens = [[4518, 0.0, True], [100, 0.0, True]]
        self.assertTrue(e._shorter_waiting(12379))
        e.wait_lens = [[100, 0.0, True], [4518, 0.0, True]]
        self.assertTrue(e._shorter_waiting(12379))
        e.wait_lens = [[4518, 0.0, True], [1200, 0.0, True]]
        self.assertFalse(e._shorter_waiting(12379))

    def test_cached_multiturn_waiter_preempts_long_bg_prefill(self):
        e = self._engine()
        base = list(range(100, 3850))  # 3,750 tokens
        e._record_recent_seq(base, len(base))
        turn2 = base + list(range(9000, 9050))  # 3,800 total, 50 unread
        est = e._estimate_waiter_unread(turn2)
        self.assertEqual(est, 50)
        e.reused = 0
        e.progress = (1024, 6669)
        # Raw len (3,800 > 2048) would have been rejected; cache-aware unread (50) triggers BYIELD.
        e.wait_lens = [[len(turn2), 0.0, True]]
        self.assertFalse(e._shorter_waiting(6669))
        e.wait_lens = [[est, 0.0, True]]
        self.assertTrue(e._shorter_waiting(6669))

    def test_cold_unrelated_heavy_prompt_does_not_preempt(self):
        e = self._engine()
        cached = list(range(100, 3850))
        e._record_recent_seq(cached, len(cached))
        cold = list(range(50000, 53800))  # 3,800 tokens, lcp = 0
        est = e._estimate_waiter_unread(cold)
        self.assertEqual(est, 3800)
        e.reused = 0
        e.progress = (1024, 6669)
        e.wait_lens = [[est, 0.0, True]]
        self.assertFalse(e._shorter_waiting(6669))

    def test_thinking_stripped_multiturn_continuation_recognized_as_cached(self):
        e = self._engine()
        turn1_prompt = list(range(100, 3850))  # prompt_len = 3,750
        turn1_full = turn1_prompt + list(range(20000, 20200))  # +200 generated tokens (e.g. <think>...</think>reply)
        e._record_recent_seq(turn1_full, len(turn1_prompt))
        # Thinking-stripped Turn 2 matches prompt_len - 10 = 3,740 tokens (within 16-token template/header margin).
        turn2 = turn1_prompt[:-10] + list(range(30000, 30060))  # 3,800 total, 60 unread
        est = e._estimate_waiter_unread(turn2)
        self.assertEqual(est, 60)
        e.reused = 0
        e.progress = (1024, 6669)
        e.wait_lens = [[est, 0.0, True]]
        self.assertTrue(e._shorter_waiting(6669))

    def test_cross_room_prefix_radix_vs_stateful(self):
        e = self._engine()
        room_a = list(range(100, 3900))  # 3,800 tokens
        e._record_recent_seq(room_a, len(room_a))
        # Room B shares 1,913-token system prompt (< 2048 and far below room_a's 3,800 - 128 tail).
        room_b = room_a[:1913] + list(range(40000, 40287))  # 2,200 total

        # Non-radix stateful engine: 1,913 < 2048 checkpoint floor -> est_reused = 0 -> no false preemption.
        e.info = {"radix_prefix": 0}
        est_stateful = e._estimate_waiter_unread(room_b)
        self.assertEqual(est_stateful, 2200)
        e.reused = 0
        e.progress = (1024, 6669)
        e.wait_lens = [[est_stateful, 0.0, True]]
        self.assertFalse(e._shorter_waiting(6669))

        # Radix-prefix / stateless-KV engine: exact arbitrary prefix reuse (1,913) -> 287 unread -> preempts.
        e.info = {"radix_prefix": 1}
        est_radix = e._estimate_waiter_unread(room_b)
        self.assertEqual(est_radix, 287)
        e.wait_lens = [[est_radix, 0.0, True]]
        self.assertTrue(e._shorter_waiting(6669))

        # Non-radix engine with >= 2048 shared prefix uses conservative 2048-token checkpoint floor.
        e.info = {"radix_prefix": 0}
        room_c = room_a[:2500] + list(range(45000, 45100))  # 2,600 total, lcp = 2,500
        self.assertEqual(e._estimate_waiter_unread(room_c), 2600 - 2048)

    def test_flush_cache_and_restart_clear_recent_seqs(self):
        e = self._engine()
        base = list(range(100, 3850))
        turn2 = base + list(range(9000, 9050))
        e._record_recent_seq(base, len(base))
        self.assertEqual(e._estimate_waiter_unread(turn2), 50)

        # flush_cache() on unloaded/lazy engine clears stale hints.
        res_unloaded = e.flush_cache()
        self.assertEqual(res_unloaded["status"], "not_loaded")
        self.assertEqual(len(e._recent_seqs), 0)
        self.assertEqual(e._estimate_waiter_unread(turn2), len(turn2))

        # flush_cache() on live engine also clears _recent_seqs.
        e._record_recent_seq(base, len(base))
        self.assertEqual(e._estimate_waiter_unread(turn2), 50)
        e.info = {"cache_flush": 1}
        e.batch = 0
        with mock.patch.object(e, "alive", return_value=True), \
                mock.patch.object(e, "_flush_cache", return_value={"status": "ok", "flushed": 1, "skipped": 0, "timed_out": False, "ms": 1.0}):
            res_live = e.flush_cache()
        self.assertEqual(res_live["status"], "ok")
        self.assertEqual(len(e._recent_seqs), 0)
        self.assertEqual(e._estimate_waiter_unread(turn2), len(turn2))

        # restart() clears _recent_seqs so new engine process never inherits stale cache hints.
        e._record_recent_seq(base, len(base))
        self.assertEqual(e._estimate_waiter_unread(turn2), 50)
        with mock.patch.object(e, "close"), mock.patch.object(e, "__init__", return_value=None):
            e.restart(tries=1)
        self.assertEqual(len(e._recent_seqs), 0)
        self.assertEqual(e._estimate_waiter_unread(turn2), len(turn2))

    def test_vision_embeddings_waiter_falls_back_to_full_prompt_len(self):
        e = self._engine()
        base = list(range(100, 3850))
        e._record_recent_seq(base, len(base))
        turn2 = base + list(range(9000, 9050))
        self.assertEqual(e._estimate_waiter_unread(turn2, embeddings=[b"img"]), len(turn2))
        e.reused = 0
        e.progress = (1024, 6669)
        e.wait_lens = [[e._estimate_waiter_unread(turn2, embeddings=[b"img"]), 0.0, True]]
        self.assertFalse(e._shorter_waiting(6669))

    def test_recent_seqs_bounded_dedup_and_lcp_edges(self):
        e = self._engine()
        # _lcp_len edge cases (empty, single element, full match, mid diff, list/tuple mix)
        self.assertEqual(e._lcp_len((), (1, 2)), 0)
        self.assertEqual(e._lcp_len((1,), (1,)), 1)
        self.assertEqual(e._lcp_len((1,), (2,)), 0)
        self.assertEqual(e._lcp_len((1, 2), (1, 9)), 1)
        self.assertEqual(e._lcp_len([1, 2, 3, 4], (1, 2, 9, 4)), 2)
        self.assertEqual(e._lcp_len([1, 2, 3], (1, 2, 3, 4, 5)), 3)

        # Sequences shorter than WAIT_EST_MIN_LCP (128) do not pollute or evict _recent_seqs.
        e._record_recent_seq(list(range(1, 65)), 64)
        self.assertEqual(len(e._recent_seqs), 0)

        # Extension deduplication keeps one slot per conversation.
        conv = list(range(1000, 2000))
        e._record_recent_seq(conv[:500], 500)
        e._record_recent_seq(conv, 500)
        self.assertEqual(len(e._recent_seqs), 1)
        self.assertEqual(len(e._recent_seqs[0][0]), 1000)

        # Bounded deque (max 8 entries) and per-entry int32 array cap (65,536 tokens).
        huge = list(range(1, 70001))
        e._record_recent_seq(huge, 70000)
        self.assertEqual(len(e._recent_seqs[-1][0]), 65536)
        self.assertEqual(e._recent_seqs[-1][1], 70000)
        for k in range(12):
            e._record_recent_seq([100000 * (k + 1) + i for i in range(200)], 200)
        self.assertEqual(len(e._recent_seqs), 8)

    def test_record_recent_seq_generation_and_ended_guards(self):
        e = self._engine()
        base = list(range(100, 500))
        e.gen = 2
        proc_old = object()
        proc_new = object()
        e.proc = proc_new

        # Ended engine rejects recordings cleanly.
        e.ended = True
        e._record_recent_seq(base, len(base), born=2)
        self.assertEqual(len(e._recent_seqs), 0)
        e.ended = False

        # Stale born generation (from pre-restart request) must not pollute new engine.
        e._record_recent_seq(base, len(base), born=1)
        self.assertEqual(len(e._recent_seqs), 0)
        e._record_recent_seq(base, len(base), born=2)
        self.assertEqual(len(e._recent_seqs), 1)

        # Stale proc0 (from replaced solo process) must not pollute new engine.
        e._clear_recent_seqs()
        e._record_recent_seq(base, len(base), proc0=proc_old)
        self.assertEqual(len(e._recent_seqs), 0)
        e._record_recent_seq(base, len(base), proc0=proc_new)
        self.assertEqual(len(e._recent_seqs), 1)

    def test_err_drain_and_cancelled_empty_solo_do_not_pollute_recent_seqs(self):
        # 1) _generate_solo_once: DONE with finish == "cancel" and empty solo_out must NOT record.
        e = self._engine()
        e.batch = 0
        e.silence_s = 0.0
        e.proc = mock.Mock()
        e.lines = queue.Queue()
        e.wlock = threading.Lock()
        e.can_stop = True
        e._send_gen = lambda *a, **kw: None
        prompt = list(range(100, 600))
        e.lines.put("DONE 0 500 5.0 0.0 cancel 0 0 0")
        toks = list(e._generate_solo_once(prompt, 16, {}, threading.Event()))
        self.assertEqual(toks, [])
        self.assertEqual(len(e._recent_seqs), 0)

        # 2) _generate_solo_once: prefill_only DONE with finish == "stop" DOES record.
        e.lines.put("DONE 0 500 5.0 0.0 stop 0 0 0")
        toks_pf = list(e._generate_solo_once(prompt, 0, {}, threading.Event(), prefill_only=True))
        self.assertEqual(toks_pf, [])
        self.assertEqual(len(e._recent_seqs), 1)

        # 3) generate_batched finally (phase == "solo"): ERR drain must NOT record into _recent_seqs.
        eb = self._engine()
        eb.batch = 2
        eb.gen = 1
        eb.proc = mock.Mock()
        eb.proc.poll.return_value = None
        eb.lines = queue.Queue()
        eb.slot_q = [queue.Queue(), queue.Queue()]
        eb.slot_busy = [False, False]
        eb.slot_claims = set()
        eb.slot_releasing = set()
        eb.slot_held = [[], []]
        eb.slot_used = [0.0, 0.0]
        eb.slot_live = [None, None]
        eb.waiting = 0
        eb.admitting = 0
        eb.arrivals = tp.server.collections.deque(maxlen=64)
        eb.ctl_epoch = 0
        eb.ctl = threading.Lock()
        eb.wlock = threading.Lock()
        eb._send_gen = lambda *a, **kw: None
        eb._send_for = lambda *a, **kw: None
        eb.lines.put("T 42")
        gen = eb.generate_batched(prompt, 16, {}, threading.Event())
        self.assertEqual(next(gen), 42)
        with mock.patch.object(eb, "_drain_control", return_value="ERR failed during stop\n"):
            gen.close()
        self.assertEqual(len(eb._recent_seqs), 0)

    def test_cvec_flip_clears_recent_seqs_and_blocks_cross_cvec_hint(self):
        e = self._engine()
        base = list(range(100, 3850))
        turn2 = base + list(range(9000, 9050))
        e._note_cvec(1)
        e._record_recent_seq(base, len(base))
        self.assertEqual(e._estimate_waiter_unread(turn2, cvec=1), 50)
        # Waiter with opposite cvec cannot reuse KV hints from prior cvec setting.
        self.assertEqual(e._estimate_waiter_unread(turn2, cvec=0), len(turn2))
        # Flipping active cvec clears _recent_seqs completely.
        e._note_cvec(0)
        self.assertEqual(len(e._recent_seqs), 0)
        self.assertEqual(e._estimate_waiter_unread(turn2, cvec=0), len(turn2))

    def test_long_20k_multiturn_cached_and_over_64k_truncated_no_false_tail_match(self):
        e = self._engine()
        # 20,000-token multi-turn continuation (within 65,536 cap) is recognized as cached.
        base20k = list(range(100, 20050))  # 19,950 tokens
        e._record_recent_seq(base20k, len(base20k))
        turn2_20k = base20k + list(range(90000, 90100))  # 20,050 total, 100 unread
        est20k = e._estimate_waiter_unread(turn2_20k)
        self.assertEqual(est20k, 100)
        self.assertLess(est20k, 200)
        e.reused = 0
        e.progress = (1024, 25000)
        e.wait_lens = [[est20k, 0.0, True]]
        self.assertTrue(e._shorter_waiting(25000))

        # Truncated >64K entry keeps unclamped seq_prompt_len (70,000), so matching 65,530 tokens
        # (within 16 of cap 65,536, but 4,470 tokens before 70,000) must NOT enter same-room tail branch.
        e._clear_recent_seqs()
        e.info = {"radix_prefix": 0}
        base70k = list(range(100, 70100))
        e._record_recent_seq(base70k, 70000)
        diverged = base70k[:65530] + list(range(800000, 800100))  # 65,630 total, lcp = 65,530
        # Non-radix checkpoint floor: (65530 // 2048) * 2048 == 63488, NOT 65530.
        self.assertEqual(e._estimate_waiter_unread(diverged), len(diverged) - 63488)

    def test_cross_room_short_question_does_not_bypass_checkpoint_floor(self):
        e = self._engine()
        e.info = {"radix_prefix": 0}
        sys_prefix = list(range(100, 2000))  # 1,900-token shared system prompt (< 2048)
        room_a = sys_prefix + list(range(50000, 50060))  # + 60-token Room A question (total 1,960)
        e._record_recent_seq(room_a, len(room_a))
        # Room B shares the 1,900-token system prompt + 2,000-token Room B question (total 3,900).
        room_b = sys_prefix + list(range(60000, 62000))
        # With WAIT_EST_TAIL_MARGIN=16, lcp=1900 < 1960-16=1944 -> checkpoint floor (0) -> est_unread == 3900.
        est = e._estimate_waiter_unread(room_b)
        self.assertEqual(est, len(room_b))
        e.reused = 0
        e.progress = (1024, 6669)
        e.wait_lens = [[est, 0.0, True]]
        self.assertFalse(e._shorter_waiting(6669))


if __name__ == "__main__":
    unittest.main()
