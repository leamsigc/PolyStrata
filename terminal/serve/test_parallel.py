"""#465: "parallel": N - several requests decode together in the engine's batch slots (--batch N).

A fake engine (a Python script speaking the engine's GEN / BGEN / BT / BDONE / BADM / BSTOP lines) runs behind the
real StrataEngine and Service, so the server's side is tested without a GPU: requests up to N run at once, more
wait for a slot, /metrics shows the slots, each request's history row is its own, and a conversation's next turn
goes back to the slot that holds it."""
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve import server
from serve.server import ByteTokenizer, Service, StrataEngine, engine_args, parallel_args, serve
from strata_cli import bench
from strata_cli.client import Endpoint

# The fake engine: one token every STEP seconds per active slot (a "window" serves every active slot at once);
# GEN (solo) streams T lines; BGEN reads the prompt (one T line, DONE), answers BADM and continues in the slot.
# Every reply is the bytes of "ok, done." then <|im_end|> (ByteTokenizer: 257).
FAKE_BATCH = r'''import os, queue, struct, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
fit = int(args[args.index("--fit") + 1]) if "--fit" in args else slots
fail = "--fail-window" in args
groups = int(args[args.index("--says-groups") + 1]) if "--says-groups" in args else 0   # INFO batch_groups=G (--batch-groups auto)        # #997: the first window over two slots fails
STEP = 0.02
CH = 32
BDONE_MS = " 0.0" if "--zero-bdone-ms" in args else " 1.0"
# --slotread: INFO slot_read=1, and a BGEN ... slot_read=1 whose prompt continues what its slot holds is read in the
# slot: DONE (0 generated) and BADM <slot> 1 at once, every token of the reply a BT, BDONE ... read=<ms>
SR = "--slotread" in args
BINTOK = "--bintok" in args
slot_ids = {}        # slot -> the tokens it holds after its request (the prompt and all it fed but the last)
meta = {}            # slot -> [the request's prompt, the tokens it emitted, whether it was read in the slot]
lines, stop = queue.Queue(), threading.Event()
def reader():
    fd = sys.stdin.fileno()
    buf = bytearray()
    def fill(need=1):
        while len(buf) < need:
            chunk = os.read(fd, 4096)
            if not chunk:
                return False
            buf.extend(chunk)
        return True
    while True:
        nl = buf.find(b"\n")
        while nl < 0:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            buf.extend(chunk)
            nl = buf.find(b"\n")
        if nl >= 0:
            raw = bytes(buf[:nl + 1])
            del buf[:nl + 1]
        elif buf:
            raw = bytes(buf)
            buf.clear()
        else:
            break
        l = raw.rstrip(b"\r\n").decode("latin1")
        if not BINTOK:
            l = l.strip()
        if l == "STOP":
            stop.set()
            continue
        if BINTOK and l.startswith(("GEN ", "BGEN ", "GENI ", "BGENI ", "BCO ")):
            sp = l.rfind(" ")
            if sp != -1 and l[sp + 1:].startswith("bin=") and l[sp + 5:].isdigit():
                n_tok = int(l[sp + 5:])
                if n_tok >= 1:
                    need = n_tok * 4
                    if not fill(need):
                        lines.put(f"SHORTBIN {len(buf)} {need}")
                        break
                    payload = bytes(buf[:need])
                    del buf[:need]
                    toks = struct.unpack(f"<{n_tok}i", payload)
                    l = l[:sp] + " " + ",".join(str(t) for t in toks)
        lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=0.1.39" + (f" batch_slots={fit}" if fit >= 2 else "") +
      (" slot_cache=1" if "--slotcache" in args else "") + (f" batch_groups={groups}" if groups > 1 else "") +
      (" slot_read=1" if SR else "") +
      (" bin_tok=1" if BINTOK else "") +
      (" co_read=1" if "--co-read" in args else "") +
      (" radix_prefix=1" if "--radix-prefix" in args else "") +
      (f" shared_prefix_mib={args[args.index('--shared-prefix-mib') + 1]} prefix_at=1"
       if "--shared-prefix-mib" in args else "") +
      (" expert_slots=100 experts=100 all_cached=1" if "--all-cached" in args else "") +
      (" expert_slots=40 experts=100 all_cached=0" if "--partial-cached" in args else "") +
      (" pinned_tokens=0 pinned_slots=0 disk_pins=1" if "--pins" in args else ""), flush=True)
if "--fake-stage-plan" in args:
    print("strata serve: layer split: layers 0-11 (CUDA0), 12-23 (CUDA1), 24-35 (CUDA2), "
          "36-47 (CUDA3), one hand-off per window", file=sys.stderr, flush=True)
if "--ctx" in args:
    print(f"READY {int(args[args.index('--ctx') + 1])} stop", flush=True)
else:
    print("READY 4096 stop", flush=True)
LONG = list(b"LONGREPLY")
def continued(ids):        # (the whole reply, how much of it the prompt already ends with: a request continued)
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids))) or \
        b"Cancellation benchmark:" in bytes(int(x) & 255 for x in ids)
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    return R, max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
def reply(ids):            # the rest of the reply after what the prompt already ends with
    R, k = continued(ids)
    return R[k:]
active = {}          # slot -> [tokens left, max_new, produced]
stopped = set()      # BSTOPped slots: they end "cancel"
# #879: a prompt with NFSOLO / NFADMIT ends its first GEN / BGEN with DONE ... nonfinite (nothing emitted); one with
# NFSLOT ends its slot with BDONE ... nonfinite after its second token
fired, nf_slots = set(), set()
def window():        # one batch window: every active slot one token
    if fail and len(active) >= 2:     # as the engine: the reason on stdout, then exit code 1
        print("ERR verify batch: layer 34 never rang (graph finished)", flush=True)
        sys.exit(1)
    processed = len(active)
    if processed and log and "--log-steps" in args:
        log.write(f"STEP {processed} {','.join(str(b) for b in sorted(active))}\n"); log.flush()
    for b in sorted(active):
        left, max_new, produced = active[b]
        if b in nf_slots and produced >= 2:
            nf_slots.discard(b)
            print(f"BDONE {b} {produced} nonfinite{BDONE_MS}", flush=True)
            del active[b]
            meta.pop(b, None)
            slot_ids.pop(b, None)
            continue
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if b in meta:
            meta[b][1].append(t)
        if t == 257 or produced >= max_new:
            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length'
            stopped.discard(b)
            prompt_ids, emitted, in_slot = meta.pop(b, ([], [], False))
            slot_ids[b] = prompt_ids + emitted[:-1]
            print(f"BDONE {b} {produced} {fin}{BDONE_MS}" + (" read=3.0" if in_slot else "") +
                  (f" drafts={2 * produced}:{produced}" if "--drafts" in args else ""), flush=True)
            del active[b]
        else:
            active[b] = [left, max_new, produced]
    if "--fake-batch-sample" in args and processed and not active:
        print(f"BSTAT 1 {processed} {processed} 20", flush=True)
    if "--fake-stage-sample" in args and processed and not active:
        print("PSTAT 4 20000 16000 14000 12000 10000", flush=True)
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
# --rawlog PATH: every GEN / BGEN line as the server sent it (its keys, e.g. turn_at)
rawlog = open(args[args.index("--rawlog") + 1], "a") if "--rawlog" in args else None
PPK = int(args[args.index("--pp-every") + 1]) if "--pp-every" in args else 1
READF = "--readfield" in args   # DONE's 15th field: the prompt tokens the engine read (a continued prompt: the 1 it copies)
REUSE = "--reuse" in args     # DONE's reused field as the engine gives it: a continued prompt is all held but its last
PINS_ON = "--pins" in args
SLOW_PREFILL = "--slow-prefill" in args
pins = {}            # name -> list[int]
pin_last = []        # sequence 0 prompt tokens from the last solo/prefill read
def reused(ids):              # token (the request's own output included), a fresh one the first 3 tokens
    if PINS_ON:
        iids = [int(x) for x in ids]
        pin_hit = max((len(p) for p in pins.values() if len(iids) > len(p) and iids[:len(p)] == p), default=0)
        if pin_hit:
            return pin_hit
    return 0 if not REUSE else len(ids) - 1 if continued(ids)[1] else 3
while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue                              # too late: the read it was for has ended
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if log:
            log.write(f"BSTOP {b} {'active' if b in active else 'idle'}\n"); log.flush()
        if b in active:
            active[b][1] = 0
            stopped.add(b)
        continue
    if line == "VRAM" or line.startswith("VRAM "):
        parts = line.split()
        res = int(parts[1]) if len(parts) > 1 else 0
        cached = 100 if res == 0 else 40
        ac = 1 if cached >= 100 else 0
        print(f"VRAM reserve_mib={res} expert_slots={cached} expert_slots_full=100 experts=100 all_cached={ac} vram_free_mib={res}", flush=True)
        continue
    if line.startswith("BCO "):
        if log:
            log.write(f"BCO {line.split()[1]}\n"); log.flush()
        continue
    if line.startswith("PIN_CUR "):
        if active:
            print("SERR invalid 0 PIN_CUR requires all --batch slots to be idle", flush=True)
            continue
        rest = line[8:].strip()
        name = rest.split()[0]
        is_disk = ("resident=disk" in rest.split()) or ("resident=spill" in rest.split())
        save_path = rest.split("path=", 1)[1] if "path=" in rest else None
        pins[name] = list(pin_last)
        if save_path:
            import json as _json, pathlib as _pl
            _p = _pl.Path(save_path)
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(_json.dumps(pins[name]), encoding="utf-8")
        print(f"PINNED {len(pins[name])} {0 if is_disk else len(pins[name]) * 64} 1.0", flush=True)
        continue
    if line.startswith("PIN_LOAD "):
        if active:
            print("SERR invalid 0 PIN_LOAD requires all --batch slots to be idle", flush=True)
            continue
        import json as _json, pathlib as _pl
        _, name, rest_load = line.split(" ", 2)
        rest_load = rest_load.strip()
        is_disk = False
        if rest_load.startswith("resident=disk "):
            is_disk = True
            rest_load = rest_load[len("resident=disk "):].strip()
        elif rest_load.startswith("resident=ram "):
            rest_load = rest_load[len("resident=ram "):].strip()
        pins[name] = _json.loads(_pl.Path(rest_load).read_text(encoding="utf-8"))
        print(f"PINNED {len(pins[name])} {0 if is_disk else len(pins[name]) * 64} 1.0", flush=True)
        continue
    if line == "UNPIN" or line.startswith("UNPIN "):
        if line == "UNPIN":
            pins.clear()
        else:
            pins.pop(line[6:].split()[0], None)
        print("UNPINNED 0 0", flush=True)
        continue
    if line.startswith(("GEN ", "BGEN ")):
        if rawlog:
            rawlog.write(line + "\n"); rawlog.flush()
        f = line.split()
        slot = int(f[1]) if f[0] == "BGEN" else None
        max_new = int(f[2] if f[0] == "BGEN" else f[1])
        prefill_only = f[0] == "GEN" and "prefill=1" in f[2:-1]
        ids = f[-1].split(",")
        if prefill_only and active:
            print("ERR prefill=1 requires all --batch slots to be idle", flush=True)
            continue
        if bytes(int(x) & 255 for x in ids).find(b"REFUSEME") >= 0:   # #1059: refused up front, then idle (no DONE)
            print("ERR refused: images are not enabled", flush=True)
            continue
        # #1994: the engine's own view of its slots differs: BUSYSLOT is refused once, BUSYALL always
        pbx = bytes(int(x) & 255 for x in ids)
        if slot is not None and (b"BUSYALL" in pbx or (b"BUSYSLOT" in pbx and "busyslot" not in fired)):
            fired.add("busyslot")
            print(f"ERR BGEN: no such free slot (--batch {slots}) or a bad max_new", flush=True)
            if log:
                log.write(f"REFUSED {slot}\n"); log.flush()
            continue
        if log:
            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}" + (" sr" if "slot_read=1" in f else "") + "\n"); log.flush()
        pb = bytes(int(x) & 255 for x in ids)
        mark = b"NFSOLO" if f[0] == "GEN" else b"NFADMIT"
        if mark in pb and mark not in fired:
            fired.add(mark)
            print(f"DONE 0 {len(ids)} 5.0 0.0 nonfinite 0 0 0", flush=True)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        if slot is not None and b"NFSLOT" in pb:
            nf_slots.add(slot)
        toks = reply(ids)
        iids = [int(x) for x in ids]
        has = slot_ids.get(slot, []) if slot is not None else []
        if SR and slot is not None and "slot_read=1" in f and 0 < len(has) < len(iids) and iids[:len(has)] == has:
            if log:
                log.write(f"SLOTREAD {slot} {len(iids) - len(has)}\n"); log.flush()
            print(f"DONE 0 {len(iids)} 1.0 0.0 length 0 0 {len(has)} 0 0 0 0 0.0 {len(iids) - len(has)}", flush=True)
            print(f"BADM {slot} 1", flush=True)
            active[slot] = [toks, max_new, 0]
            meta[slot] = [iids, [], True]
            continue
        stop.clear()
        # the prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary
        given = None
        for q in range(CH, len(ids) - 1, CH):
            time.sleep(STEP / 2)
            if prefill_only and SLOW_PREFILL:
                time.sleep(STEP * 2)
            if (q // CH) % PPK:   # --pp-every K: a PP line and a boundary every K chunks (the pipelined groups' pieces)
                continue
            print(f"PP {q} {len(ids)} 1 1", flush=True)
            held = []
            while True:
                try:
                    l2 = lines.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None and not prefill_only:
                        given = (ys, q)
                elif l2 == "STOP":
                    stop.set()
                else:
                    held.append(l2)
            for l2 in held:
                lines.put(l2)
            if given:
                break
            if stop.is_set():
                break
            if active and (q // CH) % 4 == 0:     # the slots decode between the prompt's chunks (as the engine)
                window()
        if given:
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\n"); log.flush()
            print(f"YIELDED {given[0]} {given[1]}", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 {reused(ids)}", flush=True)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        if prefill_only:
            fin = "cancel" if stop.is_set() else "stop"
            if fin == "stop":
                pin_last = list(iids)
            print(f"DONE 0 {len(ids)} 5.0 0.0 {fin} 0 0 {reused(ids)}", flush=True)
            continue
        n = 1 if slot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        print(f"DONE {out} {len(ids)} 5.0 {out * STEP * 1000:.1f} {fin} 0 0 {reused(ids)}" +
              (f" 0 0 0 0 0.0 {len(ids) - reused(ids)}" if READF else ""), flush=True)
        if slot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1]
                meta[slot] = [iids, toks[:1], False]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
'''


class ParallelArgs(unittest.TestCase):
    def test_parallel_config_key(self):
        self.assertEqual(parallel_args({"parallel": 4}, []), ["--batch", "4"])
        self.assertEqual(parallel_args({"parallel": 1}, []), [])
        self.assertEqual(parallel_args({}, []), [])
        self.assertEqual(parallel_args({"parallel": 2}, ["--batch", "3"]), [])       # the args' own value wins
        self.assertEqual(parallel_args({"parallel": "4"}, []), [])                   # said and ignored
        self.assertEqual(parallel_args({"parallel": True}, []), [])
        self.assertEqual(parallel_args({"parallel": 12}, []), ["--batch", "12"])     # the engine warns and caps
    def test_parallel_above_the_window_says_so_unless_batch_mtp(self):
        import contextlib, io, os
        def said(args, env):
            buf = io.StringIO()
            old = os.environ.get("STRATA_BATCH_MTP")
            if env is None:
                os.environ.pop("STRATA_BATCH_MTP", None)
            else:
                os.environ["STRATA_BATCH_MTP"] = env
            try:
                with contextlib.redirect_stdout(buf):
                    r = parallel_args({"parallel": 12}, args)
            finally:
                if old is None:
                    os.environ.pop("STRATA_BATCH_MTP", None)
                else:
                    os.environ["STRATA_BATCH_MTP"] = old
            self.assertEqual(r, ["--batch", "12"])
            return "at most" in buf.getvalue()
        self.assertTrue(said([], None))                  # 0.1.39: the window holds 8 rows
        self.assertTrue(said([], "0"))
        self.assertFalse(said(["--batch-mtp"], None))    # --batch-mtp waves more through the window
        self.assertFalse(said([], "1"))

        args = engine_args({"args": ["--pack", "p"], "parallel": 2})
        self.assertEqual(args[-2:], ["--batch", "2"])

    def test_strata_poly_takes_sixty_four(self):
        import contextlib, io
        poly = {"exe": "/e/build/strata-poly"}
        for n, want, note in ((12, "12", False), (16, "16", False), (64, "64", False), (72, "64", True)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r = parallel_args({**poly, "parallel": n}, [])
            self.assertEqual(r, ["--batch", want], n)
            self.assertEqual("at most 64" in buf.getvalue(), note, n)


class DFlash2ChosenWithRequests(unittest.TestCase):
    """Owner 2026-11-03: the person's own choice wins. DFlash2 chosen by name + a number of requests = `--draft dflash2 --draft-fallback none --batch N` (the engine runs a
    drafter per request); DFlash2 alone = one request; Auto and the MTP are as they were. Nothing is started: the arguments the server builds."""

    BASE = ["--pack", "/d/packs/x", "--native", "/m/x.gguf", "--mtp", "/d/mtp/rt", "--spec", "4", "--spec-min-p", "0.5", "--batch-mtp"]

    def build(self, **cfg):
        import contextlib
        import io
        from strata_control import drafting
        shaped = {"model_name": "qwen3.8-flash-next-gyro-gyro-s", "args": list(self.BASE), **cfg}
        patches = (mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_120"])), mock.patch.object(drafting, "pack_ready", return_value=True),
                   mock.patch.object(drafting, "vocab_path", return_value=Path("/d/draft_vocab.bin")), mock.patch.object(drafting, "mtp_ready", return_value=True),
                   mock.patch("serve.server.drafting_vram_mib", return_value=None), contextlib.redirect_stdout(io.StringIO()))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            args = engine_args(shaped, None)
        return args, drafting.take_note()

    def value(self, args, flag):
        return args[args.index(flag) + 1] if flag in args else None

    def test_dflash2_by_name_with_a_number_of_requests_runs_dflash2_with_that_many(self):
        for n in (2, 4, 8):
            args, note = self.build(drafting="dflash2", parallel=n)
            self.assertEqual((self.value(args, "--draft"), self.value(args, "--draft-fallback"), self.value(args, "--batch")), ("dflash2", "none", str(n)), n)
            self.assertNotIn("--mtp", args)
            self.assertNotIn("--batch-mtp", args)
            self.assertEqual(note, "", "no 'isn't available in this mode' line where DFlash2 now runs")

    def test_the_number_in_the_saved_arguments_is_the_same_word(self):
        args, note = self.build(drafting="dflash2", args=[*self.BASE, "--batch", "4"])
        self.assertEqual((self.value(args, "--draft"), self.value(args, "--batch"), args.count("--batch")), ("dflash2", "4", 1))
        self.assertEqual(note, "")

    def test_dflash2_by_name_without_a_number_is_one_request(self):
        for extra in ({}, {"parallel": 1}):
            args, note = self.build(drafting="dflash2", **extra)
            self.assertEqual(self.value(args, "--draft"), "dflash2", extra)
            self.assertNotIn("--batch", args)
            self.assertEqual(note, "")

    def test_auto_with_several_requests_keeps_the_mtp(self):
        args, note = self.build(parallel=4)
        self.assertNotIn("--draft", args)
        self.assertEqual((self.value(args, "--mtp"), self.value(args, "--batch")), ("/d/mtp/rt", "4"))
        self.assertEqual(note, "DFlash2 isn't available in this mode")
        args, note = self.build(drafting="auto", parallel=4)
        self.assertNotIn("--draft", args)

    def test_the_mtp_by_name_is_unchanged(self):
        args, note = self.build(drafting="mtp", parallel=4)
        self.assertNotIn("--draft", args)
        self.assertEqual((self.value(args, "--mtp"), self.value(args, "--batch"), note), ("/d/mtp/rt", "4", ""))

    def test_a_layer_split_runs_it_too(self):
        args, note = self.build(drafting="dflash2", parallel=4, gpu=[0, 1])
        self.assertEqual((self.value(args, "--draft"), self.value(args, "--batch"), "--layer-split" in args, note), ("dflash2", "4", True, ""))
        args, note = self.build(parallel=4, gpu=[0, 1])
        self.assertNotIn("--draft", args)                    # Auto: still the MTP for several requests

    def test_the_all_cards_split_engine_run_config_keeps_its_dflash2_flags_and_the_persons_lanes(self):
        split = ["--native", "/m/x.gguf", "--draft", "dflash2", "--draft-model", "/d/p.pack", "--draft-vocab", "/e/draft_vocab_en.bin", "--max-context", "131072",
                 "--spec", "6", "--lookup", "15", "--conversation-cache-mib", "4096", "--batch", "6"]
        args, note = self.build(args=list(split), drafting="dflash2", split_engine_note="Using the all-cards split engine on 2 cards.", gpu=[0, 1], parallel=3)
        self.assertEqual(args[:len(split) - 2], split[:-2], "nothing added or taken out")
        self.assertEqual((self.value(args, "--batch"), "--mtp" in args, "--draft-fallback" in args, note), ("3", False, False, ""))
        args, _ = self.build(args=list(split), drafting="dflash2", split_engine_note="x", gpu=[0, 1])
        self.assertEqual(self.value(args, "--batch"), "6")


class PickSlot(unittest.TestCase):
    def engine(self, n):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [[] for _ in range(n)]
        e.slot_used = [0.0] * n
        e.slot_live = [None] * n
        e.slot_group = [0] * n
        return e

    def test_the_slot_that_holds_the_conversation(self):
        e = self.engine(3)
        e.slot_held = [[1, 2, 3], [], [1, 2, 3, 4, 5]]
        e.slot_used = [5.0, 0.0, 9.0]
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5, 6]), 2)       # the longest held start
        self.assertEqual(e.pick_slot([1, 2, 3, 9]), 0)
        self.assertEqual(e.pick_slot([7, 8]), 1)                    # no match: the empty slot first
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot([7, 8]), 0)                    # then the one used longest ago
        e.slot_busy = [True] * 3
        self.assertIsNone(e.pick_slot([7, 8]))
        e.slot_busy = [False] * 3
        self.assertEqual(e.pick_slot([1, 2, 3]), 1)                 # a held prompt is never the WHOLE prompt

    def test_a_rewritten_next_turn_goes_to_the_slot_of_its_chat(self):
        # #2518: two chats in two slots; each next turn renders the history again but not the reply it decoded or the
        # assistant header, so the held stream (prompt + reply) is no start of it.  The engine's turn checkpoint sits at
        # the last <|im_start|> of the old prompt: the prompt that agrees up to there belongs to that slot.  Before, both
        # went to the least recently used slot in turn, and the first one overwrote the other chat's cache.
        T = StrataEngine.TURN_ID
        hist_a, hist_b = list(range(1000, 1600)), list(range(2000, 2600))
        held_a = hist_a + [T, 7, 8, 9] + [50, 51, 52]                  # prompt (ends with the assistant header) + reply
        held_b = hist_b + [T, 7, 8, 9] + [60, 61]
        e = self.engine(2)
        e.slot_held = [held_a, held_b]
        e.slot_used = [10.0, 20.0]                                      # slot 0 was used longer ago
        next_a = hist_a + [T, 5, 6, 7, 8, 9] + list(range(3000, 3100))  # the history again, then new turns
        next_b = hist_b + [T, 5, 6, 7, 8, 9] + list(range(3000, 3100))
        self.assertEqual(e.pick_slot(next_b), 1)                        # the LRU slot 0 holds the other chat
        self.assertEqual(e.pick_slot(next_a), 0)
        e.slot_busy[0] = True                                           # a busy slot is never picked
        self.assertEqual(e.pick_slot(next_a), 1)
        e.slot_busy[0] = False
        # a chat that agrees with neither (a new one, or one that rewrote its history) keeps the old order
        self.assertEqual(e.pick_slot(list(range(5000, 5200))), 0)
        self.assertEqual(e.pick_slot(hist_a[:300] + [T, 5, 6] + list(range(3000, 3100))), 0)
        e.slot_held[0] = []                                             # an empty slot still comes before evicting one
        self.assertEqual(e.pick_slot(list(range(5000, 5200))), 0)
        # the whole held stream continued is still the longer match
        e.slot_held = [held_a, held_b + [T, 1, 2]]
        self.assertEqual(e.pick_slot(held_b + [T, 1, 2, 3, 4]), 1)

    # ---- #2518: a branching follow-up (same history, the last question replaced) belongs to the slot of its chat
    @staticmethod
    def chat(base, turns=12, per=800):
        """A chat history of `turns` messages of `per` tokens each (every one opens with the turn marker), token ids
        distinct from any other chat's; ~9600 tokens, so its earlier message boundaries are past 8192."""
        T = StrataEngine.TURN_ID
        out = []
        for m in range(turns):
            out += [T] + list(range(base + m * per, base + m * per + per - 1))
        return out

    def held_of(self, hist, q, reply):
        """what a slot holds after a request: the prompt (history, the question, the assistant header) and the reply"""
        T = StrataEngine.TURN_ID
        return hist + [T] + q + [T, 7, 8, 9] + reply

    def branch_of(self, hist, q):
        T = StrataEngine.TURN_ID
        return hist + [T] + q + [T, 7, 8, 9]

    def test_a_branch_goes_to_its_earlier_message_boundary(self):
        T = StrataEngine.TURN_ID
        hists = [self.chat(100000 * (i + 1)) for i in range(4)]
        e = self.engine(4)
        e.slot_held = [self.held_of(h, [31, 32, 33], [50, 51]) for h in hists]
        e.slot_used = [1.0, 2.0, 3.0, 4.0]                              # slot 0 is the least recently used
        for owner in (1, 2, 3, 0):
            branch = self.branch_of(hists[owner], [61, 62, 63, 64])    # another final question, the same history
            self.assertEqual(e.pick_slot(branch), owner, owner)
        # a pure append of the held stream and the engine's own turn rule are unchanged
        self.assertEqual(e.pick_slot(e.slot_held[2] + [T, 1, 2, 3]), 2)
        self.assertEqual(e.pick_slot(self.branch_of(hists[1], [31, 32, 33])), 1)

    def test_a_branch_never_takes_a_busy_owner(self):
        hists = [self.chat(100000 * (i + 1)) for i in range(3)]
        e = self.engine(3)
        e.slot_held = [self.held_of(h, [31], [50]) for h in hists]
        e.slot_used = [1.0, 2.0, 3.0]
        e.slot_busy[1] = True                                           # the owner is still working
        self.assertEqual(e.pick_slot(self.branch_of(hists[1], [61, 62])), 0)    # the old order: the least recent free slot
        e.slot_busy = [True, False, True]
        self.assertEqual(e.pick_slot(self.branch_of(hists[1], [61, 62])), 1)

    def test_a_boundary_every_chat_shares_is_no_owner(self):
        # one client's chats share a long system prompt: its end is a boundary every slot agrees on, so it names
        # nobody; a new chat keeps the empty slot, then the least recent one
        T = StrataEngine.TURN_ID
        root = self.chat(500000, turns=11)                              # ~8800 shared tokens
        e = self.engine(4)
        e.slot_held = [self.held_of(root + self.chat(100000 * (i + 1), turns=1), [31], [50]) for i in range(3)] + [[]]
        e.slot_used = [5.0, 6.0, 7.0, 0.0]
        new_chat = root + [T] + list(range(900000, 900100)) + [T, 7, 8, 9]
        self.assertEqual(e.pick_slot(new_chat), 3)                      # the empty slot
        e.slot_held[3] = self.held_of(root + self.chat(400000, turns=1), [31], [50])
        e.slot_used[3] = 8.0
        self.assertEqual(e.pick_slot(new_chat), 0)                      # then the least recently used

    def test_interleaved_branches_keep_their_prefixes(self):
        # four chats in four slots, then three rounds of branching follow-ups in an interleaved order; the engine finds
        # the best source among ALL slots (copying it into the slot pick_slot chose, overwriting that one), so a
        # follow-up keeps its prefix only while its chat's slot was not overwritten.  Measured: the tokens reused.
        def old_pick(e, prompt):
            T = StrataEngine.TURN_ID
            free = [b for b in e.slot_order if not e.slot_busy[b]]
            def hp(b):
                h = e.slot_held[b]
                if not h:
                    return 0
                if len(h) < len(prompt) and prompt[:len(h)] == h:
                    return len(h)
                k = len(h) - 1 - h[::-1].index(T) if T in h else 0
                return k if 0 < k < len(prompt) and prompt[:k] == h[:k] else 0
            best = max(free, key=hp)
            if hp(best) >= 1:
                return best
            return min(free, key=lambda b: (bool(e.slot_held[b]), e.slot_used[b]))

        def run(pick):
            T = StrataEngine.TURN_ID
            hists = [self.chat(100000 * (i + 1)) for i in range(4)]
            e = self.engine(4)
            clock = [0.0]
            def serve(prompt, reply):
                b = pick(e, prompt)
                # the engine's own source search: the longest message boundary any slot holds of this prompt
                reused = 0
                for h in e.slot_held:
                    k = max((i for i in range(len(h)) if h[i] == T and i < len(prompt) and prompt[:i] == h[:i]), default=0)
                    reused = max(reused, k)
                e.slot_held[b] = prompt + reply
                clock[0] += 1.0
                e.slot_used[b] = clock[0]
                return reused
            for i, h in enumerate(hists):                               # the first request of every chat
                serve(self.branch_of(h, [31, 32]), [50, 51])
            total = 0
            for rnd in range(3):
                for owner in (2, 0, 3, 1):                             # interleaved
                    total += serve(self.branch_of(hists[owner], [600 + rnd, 61, 62 + owner]), [50, 51])
            return total

        old, new = run(old_pick), run(lambda e, p: e.pick_slot(p))
        print(f"#2518 retained prefix over 12 branching follow-ups: before {old} tokens, after {new} tokens", file=sys.stderr)
        self.assertGreater(new, old)
        self.assertEqual(new, 12 * (len(self.chat(1)) + 0))             # every follow-up resumed at its history's end

    def test_batch_groups_spread_requests_over_the_groups(self):
        # #1249: with --batch-groups 2 over 4 slots (groups {0,1} and {2,3}) a second request goes to the other group,
        # and a short held prefix does not pull it back into the busy one
        e = self.engine(4)
        e.slot_groups = 2
        e.slot_group = [0, 0, 1, 1]
        e.slot_busy[0] = True
        e.slot_held[1] = [1, 2, 3]
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5]), 2)
        e.slot_held[1] = list(range(1, 601))                       # a long prefix is worth the unbalanced group
        self.assertEqual(e.pick_slot(list(range(1, 700))), 1)
        e.slot_groups, e.slot_group = 1, [0] * 4                   # without groups: any held prefix, as before
        e.slot_held[1] = [1, 2, 3]
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5]), 1)

    def test_slots_view(self):
        e = self.engine(2)
        e.slot_held[1] = [1, 2]
        e.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 9, "generated": 4,
                          "started": time.time() - 2, "first_token": time.time() - 1}
        v = e.slots_view()
        self.assertEqual(v[0]["state"], "decoding")
        self.assertEqual(v[0]["generated"], 4)
        self.assertEqual(v[1], {"slot": 1, "state": "idle", "held_tokens": 2})


class FakeEngineCase(unittest.TestCase):
    """The real StrataEngine and Service over HTTP, the fake engine behind them."""

    def start(self, slots, fit=None, slot_cache=False, fail=False, reuse=False, says_groups=0,
              more=(), stage_plan=False, batch_sample=False, stage_sample=False, bin_tok=False):
        import serve.server as server
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        extra = ["--batch", str(slots)] + (["--fit", str(fit)] if fit is not None else []) + ["--log", str(self.log)]
        extra += ["--slotcache"] if slot_cache else []
        extra += ["--bintok"] if bin_tok else []
        extra += ["--fail-window"] if fail else []
        extra += ["--reuse"] if reuse else []
        extra += ["--says-groups", str(says_groups)] if says_groups else []
        extra += ["--fake-stage-plan"] if stage_plan else []
        extra += ["--fake-batch-sample"] if batch_sample else []
        extra += ["--fake-stage-sample"] if stage_sample else []
        extra += list(more)
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata", extra, log=str(Path(self.tmp.name) / "engine.log") if stage_plan else None)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def message(self, text, max_tokens=64):
        body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens}
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())

    def _two_at_once(self, text_b):
        """A long request first, then one that has to go to a batch slot (the engine is busy with the first)."""
        out = {}
        def go(k, text):
            try:
                out[k] = ("ok", self.chat(text, max_tokens=64))
            except urllib.error.HTTPError as e:
                out[k] = ("http", e.code, e.read().decode(), dict(e.headers))
        ta = threading.Thread(target=go, args=("a", "LONGREPLY please"))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=go, args=("b", text_b))
        tb.start()
        ta.join(30); tb.join(30)
        return out

    def race(self, first, second, delay=0.15, max_tokens=64):
        """`first` sent, `second` after `delay` seconds; -> {text: (reply, seconds it took)}"""
        res = {}

        def go(t):
            t0 = time.time()
            r = self.chat(t, max_tokens=max_tokens)
            res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
        a = threading.Thread(target=go, args=(first,))
        a.start()
        time.sleep(delay)
        go(second)
        a.join(30)
        return res


class BatchLegAccounting(FakeEngineCase):
    """The admission's DONE times one token; BDONE counts that token but times only the slot."""

    def queued_chats(self, texts=("first", "second"), max_tokens=10, stop=None):
        replies, errors = {}, []

        def request(text):
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                    "reasoning_effort": "none", **({"stop": [stop]} if stop else {})}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    replies[text] = json.loads(response.read())
            except Exception as error:
                errors.append(repr(error))

        workers = [threading.Thread(target=request, args=(text,)) for text in texts]
        # Both requests must be waiting before either takes control: the first cannot take the solo shortcut.
        with self.engine.ctl:
            for worker in workers:
                worker.start()
            deadline = time.monotonic() + 3
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(self.engine.waiting, 2)
        for worker in workers:
            worker.join(15)
            self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(replies), 2)
        # (the fake engine logs every BSTOP too; a stop at the admission token sends one before the second BGEN)
        sent = [line.split()[0] for line in self.log.read_text().splitlines()]
        self.assertEqual([word for word in sent if word != "BSTOP"][:2], ["BGEN", "BGEN"], sent)
        return replies

    def test_eos_adds_admission_time_without_counting_its_token_twice(self):
        self.start(2)
        with mock.patch.object(server, "EOS_IDS", {257}):
            replies = self.queued_chats()
        for reply in replies.values():
            timings = reply["timings"]
            self.assertEqual((timings["predicted_n"], timings["predicted_ms"]), (10, 21.0))
            self.assertEqual(timings["predicted_per_second"], 476.2)
        metrics = self.get("/metrics")
        self.assertEqual([(row["engine_generated"], row["decode_ms"]) for row in metrics["requests"]],
                         [(10, 21.0), (10, 21.0)])
        self.assertEqual(metrics["totals"]["decode_ms"], 42.0)

    def test_length_finish_also_adds_admission_time(self):
        self.start(2)
        for reply in self.queued_chats(max_tokens=8).values():
            self.assertEqual((reply["timings"]["predicted_n"], reply["timings"]["predicted_ms"]), (8, 21.0))

    def test_zero_slot_time_is_known_and_still_includes_admission(self):
        self.start(2, more=("--zero-bdone-ms",))
        with mock.patch.object(server, "EOS_IDS", {257}):
            replies = self.queued_chats()
        for reply in replies.values():
            self.assertEqual(reply["timings"]["predicted_ms"], 20.0)

    def assert_incomplete_after_stop(self, stop):
        self.start(2)
        replies = self.queued_chats(stop=stop)
        for reply in replies.values():
            self.assertIsNone(reply["timings"]["predicted_ms"])
            self.assertIsNone(reply["timings"]["predicted_per_second"])
        for row in self.get("/metrics")["requests"]:
            self.assertIsNone(row["engine_generated"])
            self.assertIsNone(row["decode_ms"])
            self.assertIsNone(row["decode_tok_s"])
        self.assertEqual(self.get("/metrics")["totals"]["decode_ms"], 0.0)

    def test_close_at_admission_token_does_not_publish_partial_totals(self):
        self.assert_incomplete_after_stop("o")

    def test_close_in_slot_does_not_publish_partial_totals(self):
        self.assert_incomplete_after_stop("k, ")

    def test_slot_to_solo_carry_includes_admission_once(self):
        self.start(2, slot_cache=True)
        with mock.patch.object(server, "EOS_IDS", {257}):
            replies = self.queued_chats(("short", "LONGREPLY"), max_tokens=200)
        lines = [line.split() for line in self.log.read_text().splitlines()]
        solos = [line for line in lines if line[0] == "GEN"]
        self.assertEqual(len(solos), 1, lines)
        prompt_lengths = [int(line[2]) for line in lines if line[0] == "BGEN"]
        slot_tokens = int(solos[0][2]) - max(prompt_lengths)
        self.assertGreaterEqual(slot_tokens, 2)
        self.assertLess(slot_tokens, 55)
        # "ok, " + 15 * "la " + "done." + EOS: 55 total tokens. The solo leg times its remaining tokens at 20 ms each.
        expected_ms = 21.0 + (55 - slot_tokens) * 20.0
        reply = replies["LONGREPLY"]
        self.assertEqual((reply["timings"]["predicted_n"], reply["timings"]["predicted_ms"]), (55, expected_ms))
        row = max(self.get("/metrics")["requests"], key=lambda item: item["output_tokens"])
        self.assertEqual((row["engine_generated"], row["decode_ms"]), (55, expected_ms))

    def test_solo_batch_bounce_with_bin_tok_preserves_frame_length(self):
        """A request bouncing solo -> batch -> solo -> batch -> solo under slot_cache=1 + bin_tok=1 must encode only
        newly appended tokens on the 2nd solo->batch promotion (never duplicating prompt_bytes and corrupting stdin)."""
        self.start(2, slot_cache=True, bin_tok=True)
        self.assertEqual(self.engine.info.get("slot_cache"), 1)
        self.assertEqual(self.engine.info.get("bin_tok"), 1)
        expected_long = "ok, " + "la " * 15 + "done."

        def wait_log_count(prefix, count, timeout=10.0):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.log.exists():
                    lines = self.log.read_text().splitlines()
                    if sum(1 for l in lines if l.startswith(prefix)) >= count:
                        return lines
                time.sleep(0.01)
            self.fail(f"timed out waiting for {count} {prefix!r} lines; got: "
                      f"{self.log.read_text().splitlines() if self.log.exists() else []}")

        real_send_tokens = self.engine._send_tokens
        payload_checks = []

        def checked_send_tokens(header, prompt, payload_bytes=None, *a, **kw):
            payload_checks.append((header, len(prompt), payload_bytes, self.engine._encode_bin_tokens(prompt)))
            return real_send_tokens(header, prompt, payload_bytes=payload_bytes, *a, **kw)

        with (mock.patch.dict("os.environ", {"STRATA_BIN_TOK": "1"}),
              mock.patch.object(server, "EOS_IDS", {257}),
              mock.patch.object(self.engine, "_send_tokens", side_effect=checked_send_tokens)):
            self.assertTrue(self.engine._can_bin_tok())
            long_out, errors = {}, []

            def run_long():
                try:
                    long_out["reply"] = self.chat("LONGREPLY double bounce", max_tokens=200)
                except Exception as exc:
                    errors.append(repr(exc))

            t_long = threading.Thread(target=run_long)
            t_long.start()

            # Leg 1 (solo): let it emit a few tokens before peer 1 forces solo -> batch #1.
            wait_log_count("GEN ", 1)
            time.sleep(0.08)
            peer1 = self.chat("peer one", max_tokens=16)
            self.assertEqual(peer1["choices"][0]["message"]["content"], "ok, done.")

            # Leg 2 (solo again via slot_cache=1): wait for batch -> solo #1, emit tokens, then peer 2 forces solo -> batch #2.
            wait_log_count("GEN ", 2)
            time.sleep(0.08)
            peer2 = self.chat("peer two", max_tokens=16)
            self.assertEqual(peer2["choices"][0]["message"]["content"], "ok, done.")

            t_long.join(30)
            self.assertFalse(t_long.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(long_out["reply"]["choices"][0]["message"]["content"], expected_long)

            lines = [line.split() for line in self.log.read_text().splitlines()]
            gens = [line for line in lines if line[0] == "GEN"]
            bgens = [line for line in lines if line[0] == "BGEN"]
            bstops = [line for line in lines if line[0] == "BSTOP"]
            self.assertEqual(len(gens), 3, lines)
            self.assertEqual(len(bgens), 4, lines)
            self.assertEqual(len(bstops), 2, lines)
            # Prompt lengths across the long request's 3 solo legs must advance strictly monotonically.
            self.assertLess(int(gens[0][2]), int(gens[1][2]), lines)
            self.assertLess(int(gens[1][2]), int(gens[2][2]), lines)

            # Follow-up request proves stdin framing remained completely uncorrupted.
            after = self.chat("after double bounce", max_tokens=16)
            self.assertEqual(after["choices"][0]["message"]["content"], "ok, done.")

            # Every GEN/BGEN caller must have supplied byte-exact prompt_bytes (never relying on fallback).
            self.assertEqual(len(payload_checks), 8)
            for header, n_tok, got_bytes, want_bytes in payload_checks:
                self.assertEqual(got_bytes, want_bytes, f"mismatched prompt_bytes on {header} (len={n_tok})")

    def test_send_tokens_guards_mismatched_binary_payload_length(self):
        """_send_tokens() must never emit a binary frame whose payload byte length disagrees with bin=<N>."""
        eng = StrataEngine.__new__(StrataEngine)
        eng.info = {"bin_tok": 1}
        eng.wlock = threading.Lock()
        eng.closing = False

        class FakeStdin:
            def __init__(self):
                self.buffer = io.BytesIO()
                self.flushed = 0

            def flush(self):
                self.flushed += 1

        prompt = [10, 20, 30]
        expected = b"BGEN 0 10 bin=3\n" + struct.pack("<3i", *prompt)
        with mock.patch.dict("os.environ", {"STRATA_BIN_TOK": "1"}):
            for bad_payload in (
                b"\x01" * 16,               # too long (the 2nd solo->batch bounce bug)
                b"\x01" * 8,                # too short
                b"\x01" * 11,               # misaligned
                None,                       # missing
                struct.pack("<3i", *prompt),  # exact match
            ):
                stdin = FakeStdin()
                eng.proc = types.SimpleNamespace(stdin=stdin)
                eng._send_tokens("BGEN 0 10", prompt, payload_bytes=bad_payload)
                self.assertEqual(stdin.buffer.getvalue(), expected, f"failed for payload len={None if bad_payload is None else len(bad_payload)}")


class ParallelService(FakeEngineCase):
    """The real StrataEngine and Service over HTTP, the fake engine behind them: slots, queues, benchmarks, telemetry.
    The yielding, restart and failure tests are in serve/test_parallel_yield.py (this file alone ran past 100 s)."""

    def test_bgen_refused_by_the_engine_is_retried_not_a_400(self):
        """#1994: the engine refuses a BGEN ("no such free slot") although the server saw the slot free: the request
        goes to another slot (or waits) and is answered; the same conversation's next turn works too."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.2
        out = self._two_at_once("BUSYSLOT hello")
        self.assertEqual(out["b"][0], "ok", out["b"])
        self.assertIn("REFUSED", self.log.read_text())
        again = self.chat("BUSYSLOT hello")                     # the conversation is not poisoned
        self.assertEqual(again["choices"][0]["message"]["content"], "ok, done.")
        time.sleep(0.5)
        self.assertEqual(self.engine.slot_busy, [False, False])

    def test_bgen_refused_for_good_is_a_retryable_503_and_frees_the_slots(self):
        """#1994: when the engine keeps refusing, the answer is a 503 (retryable), never a 400, and no slot stays busy.
        #3040 / #5044: the refused admission keeps an error row but is not a completed request (no prompt tokens, no
        part in the totals)."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.05
        out = self._two_at_once("BUSYALL hello")
        self.assertEqual(out["b"][0], "http", out["b"])
        self.assertEqual(out["b"][1], 503, out["b"])
        metrics = self.get("/metrics")
        refused = [row for row in metrics["requests"] if row["output_tokens"] == 0]
        self.assertEqual(len(refused), 1, metrics["requests"])
        self.assertEqual((refused[0]["finish"], refused[0]["prompt_tokens"], refused[0]["prompt_read"]),
                         ("error", 0, None))
        self.assertEqual(metrics["totals"]["requests"], 1, "only the admitted request counts")
        time.sleep(0.5)
        self.assertEqual(self.engine.slot_busy, [False, False])
        self.assertEqual(self.chat("fine again")["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.get("/metrics")["totals"]["requests"], 2, "a later admitted request counts")

    def test_bgen_refused_for_good_counts_in_no_latency_or_prometheus_total(self):
        """#3336 (PR's checks on top of #3040): the refused admission keeps its Retry-After, adds no latency
        observation and no Prometheus success / prompt-token count; a later admitted request still counts."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.05
        out = self._two_at_once("BUSYALL hello")
        self.assertEqual(out["b"][:2], ("http", 503), out["b"])
        self.assertEqual(out["b"][3].get("Retry-After"), "5", out["b"])
        completed = next(row for row in self.svc.history if row["output_tokens"] > 0)
        self.assertEqual(self.svc.totals["prompt_tokens"], completed["prompt_tokens"])
        self.assertEqual(self.svc.latencies.snapshot()["e2e"][2], 1)
        req = urllib.request.Request(self.base + "/metrics", headers={"Accept": "text/plain"})
        with urllib.request.urlopen(req, timeout=10) as r:
            samples = {line.split("{", 1)[0]: float(line.rsplit(" ", 1)[1])
                       for line in r.read().decode().splitlines() if line and not line.startswith("#")}
        self.assertEqual(samples["vllm:request_success_total"], 1)
        self.assertEqual(samples["vllm:prompt_tokens_total"], completed["prompt_tokens"])
        self.assertEqual(samples["vllm:e2e_request_latency_seconds_count"], 1)
        time.sleep(0.5)
        self.assertEqual(self.chat("fine again")["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.svc.latencies.snapshot()["e2e"][2], 2)

    def test_bgen_refused_for_good_in_a_stream_is_each_apis_error_frame(self):
        """The same refusal once the 200 is sent: the API's own last frame, not a second HTTP response in the body."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.05
        text = [{"role": "user", "content": "BUSYALL hello"}]
        cases = (
            ("/v1/chat/completions", {"messages": text, "max_tokens": 8}, b'data: {"error": ', b"data: [DONE]\n\n"),
            ("/v1/messages", {"model": "m", "messages": text, "max_tokens": 8}, b"event: error\n", b"\n\n"),
            ("/v1/responses", {"input": "BUSYALL hello", "max_output_tokens": 8}, b"event: response.failed\n", b"\n\n"),
        )
        for path, body, frame, end in cases:
            with self.subTest(path):
                long = threading.Thread(target=self.chat, args=("LONGREPLY please",))
                long.start()
                time.sleep(0.15)
                req = urllib.request.Request(self.base + path, data=json.dumps({**body, "stream": True}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    self.assertEqual(r.status, 200)
                    got = r.read()
                long.join(30)
                self.assertNotIn(b"HTTP/1.", got)
                self.assertIn(frame, got)
                self.assertIn(b"slots are not free", got)
                self.assertTrue(got.endswith(end), got[-80:])
                time.sleep(0.5)
                self.assertEqual(self.engine.slot_busy, [False, False])

    def test_engine_reports_fewer_slots(self):
        self.start(4, fit=2)
        self.assertEqual(self.engine.batch, 2)
        self.assertEqual(self.get("/v1/status")["concurrency"]["serving"], 2)

    def test_admission_cap_uses_effective_slots_and_rejects_before_stream(self):
        self.start(4, fit=2)
        self.svc.max_queue = 1
        self.assertEqual(self.svc.admission_limit(), 3)
        self.assertTrue(all(self.svc.reserve_inference() for _ in range(3)))
        cases = (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True}),
            ("/v1/messages", {"model": "m", "max_tokens": 8,
                              "messages": [{"role": "user", "content": "hi"}], "stream": True}),
            ("/v1/responses", {"model": "m", "input": "hi", "stream": True}),
        )
        try:
            for path, body in cases:
                req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(req, timeout=10)
                err = caught.exception
                self.assertEqual(err.code, 429)
                self.assertEqual(err.headers.get("Retry-After"), "1")
                self.assertIn("admission_full", err.read().decode())
            snapshot = self.get("/v1/telemetry")["work"]
            self.assertEqual((snapshot["admission_reserved"], snapshot["admission_limit"],
                              snapshot["max_queue"], snapshot["admission_rejected"]), (3, 3, 1, 3))
        finally:
            for _ in range(3):
                self.svc.release_inference()
        self.assertEqual(self.chat("capacity freed")["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.get("/v1/telemetry")["work"]["admission_reserved"], 0)

    def test_queue_timeout_serial_fifo_returns_429_and_recovers(self):
        self.start(1)
        self.svc.queue_timeout_s = 0.12
        self.svc.max_queue = 1
        self.svc.fifo.acquire()
        try:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                self.chat("waiting for serial turn")
            self.assertEqual(caught.exception.code, 429)
            self.assertEqual(caught.exception.headers.get("Retry-After"), "1")
            self.assertEqual(json.loads(caught.exception.read())["error"]["code"], "queue_wait_timeout")
            work = self.get("/v1/telemetry")["work"]
            self.assertEqual((work["queue_timeout_s"], work["queue_timeouts"], work["queued"]),
                             (0.12, 1, 0))
        finally:
            self.svc.fifo.release()
        self.assertEqual(self.chat("next turn")["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.get("/v1/telemetry")["work"]["admission_reserved"], 0)

    def test_queue_timeout_parallel_control_and_stream_formats(self):
        self.start(2)
        self.svc.queue_timeout_s = 0.12
        self.svc.max_queue = 1
        self.engine.ctl.acquire()
        cases = (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, "data: "),
            ("/v1/messages", {"model": "m", "max_tokens": 8,
                              "messages": [{"role": "user", "content": "hi"}]}, "event: error"),
            ("/v1/responses", {"model": "m", "input": "hi"}, "event: response.failed"),
        )
        try:
            for path, body, marker in cases:
                for stream in (False, True):
                    req = urllib.request.Request(self.base + path,
                                                 data=json.dumps({**body, "stream": stream}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    if stream:
                        with urllib.request.urlopen(req, timeout=10) as response:
                            data = response.read().decode()
                        self.assertIn(marker, data)
                        self.assertIn("queue_wait_timeout", data)
                    else:
                        with self.assertRaises(urllib.error.HTTPError) as caught:
                            urllib.request.urlopen(req, timeout=10)
                        self.assertEqual(caught.exception.code, 429)
                        self.assertIn("queue_wait_timeout", caught.exception.read().decode())
            work = self.get("/v1/telemetry")["work"]
            self.assertEqual(work["queue_timeouts"], 6)
            self.assertEqual((work["admission_reserved"], work["waiting"]), (0, 0))
        finally:
            self.engine.ctl.release()
        self.assertEqual(self.chat("healthy")["choices"][0]["message"]["content"], "ok, done.")

    def test_queue_timeout_parallel_slot_wait_releases_control(self):
        self.start(2)
        self.svc.queue_timeout_s = 0.12
        with self.engine.slot_cv:
            self.engine.slot_busy[:] = [True, True]
        try:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                self.chat("waiting for a batch slot")
            self.assertEqual(caught.exception.code, 429)
            self.assertIn("queue_wait_timeout", caught.exception.read().decode())
            self.assertFalse(self.engine.ctl.locked())
            self.assertEqual(self.engine.waiting, 0)
        finally:
            with self.engine.slot_cv:
                self.engine.slot_busy[:] = [False, False]
                self.engine.slot_cv.notify_all()
        self.assertEqual(self.chat("slot freed")["choices"][0]["message"]["content"], "ok, done.")

    def test_benchmark_overload_suite_preserves_batch_recovery(self):
        self.start(2)
        self.svc.max_queue = 0
        self.svc.queue_timeout_s = 0.15
        out = Path(self.tmp.name) / "overload"
        report = bench.run(Endpoint(self.base, None), Endpoint(self.base, None), out,
                           suite="parallel-overload-v1", concurrency=6)
        self.assertTrue(report["successful"])
        overload = report["phases"][1]
        self.assertEqual(overload["kind"], "overload")
        self.assertGreater(overload["summary"]["expected_overload"], 0)
        self.assertEqual(overload["summary"]["failed"], 0)
        self.assertTrue(report["phases"][2]["passed"])
        self.assertEqual(self.get("/v1/telemetry")["work"]["admission_reserved"], 0)

    def test_benchmark_cancel_suite_releases_batch_queue_and_slots(self):
        self.start(2)
        self.svc.max_queue = 1
        self.svc.queue_timeout_s = 5
        out = Path(self.tmp.name) / "cancel"
        report = bench.run(Endpoint(self.base, None), Endpoint(self.base, None), out,
                           suite="parallel-cancel-v1", concurrency=2, request_timeout=15)
        self.assertTrue(report["successful"], bench.format_summary(bench.summary(report)))
        self.assertEqual([row["kind"] for row in report["phases"]],
                         ["warmup", "cancel_active", "cancel_queued", "recovery"])
        self.assertEqual(report["phases"][2]["summary"]["companion_successful"], 2)
        self.assertEqual(self.get("/v1/telemetry")["work"]["admission_reserved"], 0)

    def test_benchmark_prefill_cancel_observes_progress_and_companion_completion(self):
        self.start(2)
        out = Path(self.tmp.name) / "prefill-cancel"
        report = bench.run(Endpoint(self.base, None), Endpoint(self.base, None), out,
                           suite="parallel-prefill-cancel-v1", concurrency=2, request_timeout=15)
        self.assertTrue(report["successful"], bench.format_summary(bench.summary(report)))
        self.assertEqual([row["kind"] for row in report["phases"]],
                         ["warmup", "cancel_prefill", "recovery"])
        phase = report["phases"][1]
        self.assertTrue(phase["summary"]["prompt_read_seen"])
        self.assertGreater(phase["requests"][0]["prompt_read_at_close"], 0)
        self.assertLess(phase["requests"][0]["prompt_read_at_close"],
                        phase["requests"][0]["prompt_tokens_at_close"])
        self.assertEqual(phase["summary"]["client_disconnect_delta"], 1)
        self.assertEqual(phase["summary"]["companion_successful"], 1)
        self.assertEqual(self.get("/v1/telemetry")["work"]["admission_reserved"], 0)
        data = (out / "results.json").read_text()
        self.assertNotIn("Explain how a serving system", data)

    def test_telemetry_keeps_engine_waiting_age_visible(self):
        self.start(2)
        self.svc.max_queue = 1
        self.svc.queue_timeout_s = 0.5
        self.engine.ctl.acquire()
        outcome = []
        def request():
            try:
                self.chat("waiting")
            except urllib.error.HTTPError as error:
                outcome.append(error.code)
                error.read()
        worker = threading.Thread(target=request)
        try:
            worker.start()
            cutoff = time.monotonic() + 2
            while time.monotonic() < cutoff:
                work = self.get("/v1/telemetry")["work"]
                if any(row["state"] == "waiting" for row in work["requests"]):
                    break
                time.sleep(0.01)
            else:
                self.fail("engine wait was not visible in telemetry")
            time.sleep(0.04)
            work = self.get("/v1/telemetry")["work"]
            self.assertGreater(work["oldest_queue_s"], 0.03)
            self.assertTrue(any(row["state"] == "waiting" for row in work["requests"]))
        finally:
            self.engine.ctl.release()
            worker.join(timeout=3)
        self.assertEqual(outcome, [])

    def test_batch_groups_auto_follows_the_engine(self):
        """--batch-groups auto: the engine picks the groups and says so (INFO batch_groups=G); the server spreads the
        requests over those groups, and a plain number is read as before."""
        self.start(8, says_groups=4, more=["--batch-groups", "auto"])
        e = self.engine
        self.assertEqual((e.batch, e.slot_groups), (8, 4))
        self.assertEqual(e.slot_group, [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(e.slot_order[:4], [0, 2, 4, 6])
        telemetry = self.get("/v1/telemetry")
        self.assertEqual([s["group"] for s in telemetry["work"]["slots"]], [0, 0, 1, 1, 2, 2, 3, 3])
        self.tearDown(); self.httpd = self.engine = self.tmp = None
        self.start(8, more=["--batch-groups", "auto"])          # an engine that reports none: one group
        self.assertEqual(self.engine.slot_groups, 1)
        self.tearDown(); self.httpd = self.engine = self.tmp = None
        self.start(8, more=["--batch-groups", "2"])
        self.assertEqual(self.engine.slot_groups, 2)
        self.tearDown(); self.httpd = self.engine = self.tmp = None
        self.start(8, says_groups=4)                           # 0.1.41: no flag on a layer split = the engine's choice
        self.assertEqual(self.engine.slot_groups, 4)
        self.tearDown(); self.httpd = self.engine = self.tmp = None
        self.start(8, says_groups=4, more=["--batch-groups", "1"])   # the opt-out
        self.assertEqual(self.engine.slot_groups, 1)

    def test_engine_log_resolves_four_stage_layer_and_device_mapping(self):
        self.start(8, says_groups=4, stage_plan=True)
        self.svc.terminal_visibility_order = [2, 0, 3, 1]
        self.svc.gpu_indices = [2, 0, 3, 1]
        telemetry = self.get("/v1/telemetry")
        topology = telemetry["topology"]
        self.assertEqual(topology["source"], "engine_start_log")
        self.assertTrue(topology["resolved"])
        self.assertEqual(telemetry["quality"]["placement"], "reported")
        self.assertEqual([(row["stage"], row["device_index"], row["layer_start"], row["layer_end"])
                          for row in topology["stages"]],
                         [(0, 2, 0, 11), (1, 0, 12, 23), (2, 3, 24, 35), (3, 1, 36, 47)])
        clean = Endpoint(self.base).snapshot()
        self.assertEqual(clean["topology"]["stages"], topology["stages"])
        self.svc.terminal_visibility_order = []
        partial = self.get("/v1/telemetry")
        self.assertFalse(partial["topology"]["resolved"])
        self.assertEqual(len(partial["topology"]["stages"]), 4)
        self.assertIsNone(partial["topology"]["stages"][0]["device_index"])
        self.assertEqual(partial["quality"]["placement"], "partial")
        self.engine.unload()
        unloaded = self.get("/v1/telemetry")["topology"]
        self.assertFalse(unloaded["resolved"])
        self.assertEqual(unloaded["stages"], [])

    def test_engine_batch_window_sample_reaches_telemetry_without_entering_reply(self):
        self.start(2, batch_sample=True)
        replies = self.race("first LONGREPLY", "second LONGREPLY", delay=0.05, max_tokens=64)
        self.assertTrue(all("ok, " in reply for reply, _ in replies.values()))
        self.assertTrue(any(line.startswith("BGEN") for line in self.log.read_text().splitlines()))
        deadline = time.monotonic() + 2
        while True:
            telemetry = self.get("/v1/telemetry")
            if telemetry["quality"]["batch_window_rows"] == "measured":
                break
            if time.monotonic() >= deadline:
                self.fail("fake engine's BSTAT sample did not reach telemetry")
            time.sleep(0.02)
        work = telemetry["work"]
        self.assertGreaterEqual(work["effective_rows_window"], 1.0)
        self.assertLessEqual(work["effective_rows_window"], 2.0)
        self.assertEqual(work["batch_active_rows_window"], work["effective_rows_window"])
        self.assertEqual(work["batch_sample_windows"], 1)
        self.assertEqual(work["batch_sample_span_s"], 0.02)
        self.assertGreaterEqual(work["batch_sample_age_s"], 0)
        clean = Endpoint(self.base).snapshot()
        self.assertEqual(clean["quality"]["batch_window_rows"], "measured")
        self.assertGreaterEqual(clean["work"]["batch_sample_rows"], 1)
        self.engine.unload()
        unloaded = self.get("/v1/telemetry")
        self.assertIsNone(unloaded["work"]["effective_rows_window"])
        self.assertEqual(unloaded["quality"]["batch_window_rows"], "unavailable")

    def test_pipeline_stage_host_spans_reach_telemetry_without_entering_reply(self):
        self.start(2, says_groups=2, stage_plan=True, stage_sample=True)
        replies = self.race("first LONGREPLY", "second LONGREPLY", delay=0.05, max_tokens=64)
        self.assertTrue(all("ok, " in reply for reply, _ in replies.values()))
        deadline = time.monotonic() + 2
        while True:
            telemetry = self.get("/v1/telemetry")
            if telemetry["quality"].get("stage_in_flight_source") == "engine_pstat_host_span":
                break
            if time.monotonic() >= deadline:
                self.fail("fake engine's PSTAT sample did not reach telemetry")
            time.sleep(0.02)
        self.assertEqual(telemetry["work"]["stage_in_flight_us"], [16000, 14000, 12000, 10000])
        clean = Endpoint(self.base).snapshot()
        self.assertEqual(clean["quality"]["stage_in_flight"], "measured_host_span")
        self.assertEqual([row["percent"] for row in clean["work"]["stage_in_flight"]],
                         [80.0, 70.0, 60.0, 50.0])
        self.engine.unload()
        unloaded = self.get("/v1/telemetry")
        self.assertNotIn("stage_in_flight_us", unloaded["work"])

    def test_a_burst_of_connections_is_not_reset(self):
        """30-40 clients at once got "connection reset by peer" with the listen backlog of 5 (4 x R9700 burst): the
        server listens with a deep backlog (STRATA_HTTP_BACKLOG, 256), so 60 simultaneous requests all get answers."""
        import serve.server as server
        self.assertGreaterEqual(server.Server.request_queue_size, 64)
        self.start(2)
        errs, ok = [], []
        def one(i):
            try:
                self.chat(f"burst {i}", max_tokens=8)
                ok.append(i)
            except Exception as e:                      # noqa: BLE001
                errs.append(repr(e))
        th = [threading.Thread(target=one, args=(i,)) for i in range(60)]
        for t in th: t.start()
        for t in th: t.join()
        self.assertEqual((len(ok), errs[:2]), (60, []))

    def test_stop_strings_in_a_batch_slot(self):
        """#454: a stop string cuts the answer in --batch mode too, and the slot is freed for the next request."""
        self.start(2)
        body = {"messages": [{"role": "user", "content": "hi LONGREPLY"}], "max_tokens": 64, "reasoning_effort": "none",
                "stop": ["la la"]}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            c = json.loads(r.read().decode())["choices"][0]
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("ok, ", "stop"))
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")

    def test_engine_turns_batching_off(self):
        self.start(4, fit=0)
        self.assertEqual(self.engine.batch, 0)
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")

    def test_concurrent_requests_share_the_slots(self):
        self.start(2)
        # the first one decodes long enough for the others to arrive while it runs (also on a busy PC)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a slot"]
        reply = {t: "ok, " + "la " * 15 + "done." if "LONGREPLY" in t else "ok, done." for t in texts}
        out, errors, seen, terminal_seen = {}, [], [], []

        def go(t):
            try:
                out[t] = self.chat(t)
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            m = self.get("/metrics")["live"]
            seen.append(m)
            terminal_seen.append(self.get("/v1/telemetry"))
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        for t in texts:
            self.assertEqual(out[t]["choices"][0]["message"]["content"], reply[t])
        # the slots were reported, and a request was admitted while another decoded in a slot (the fake logs how many
        # slots were active at each admission)
        self.assertTrue(any(m.get("parallel") == 2 and len(m.get("slots", [])) == 2 for m in seen))
        self.assertTrue(any(t["work"]["requests"] for t in terminal_seen))
        self.assertTrue(any(s.get("request_id") for t in terminal_seen for s in t["work"]["slots"]))
        self.assertTrue(any(isinstance(r.get("first_engine_token_s"), (int, float)) and
                            r["first_engine_token_s"] > 0
                            for t in terminal_seen for r in t["work"]["requests"]
                            if r["state"] == "decoding"), "live per-request first engine token was not observed")
        for t in terminal_seen:
            self.assertEqual(t["quality"]["request_correlation"], "reported")
            self.assertNotIn("input", json.dumps(t))
        admitted = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertIn(1, admitted)
        # every request recorded its own row; nothing is left running
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)
            self.assertEqual(self.svc.live_reqs, {})
            self.assertFalse(self.svc.status["busy"])
        self.assertEqual(sorted(r["output_tokens"] for r in self.svc.history),
                         sorted(len(reply[t]) + 1 for t in texts))
        self.assertTrue(all(isinstance(r.get("first_engine_token_s"), (int, float)) and
                            r["first_engine_token_s"] > 0 for r in self.svc.history))
        clean = Endpoint(self.base).snapshot()
        self.assertTrue(all(isinstance(r.get("first_engine_token_s"), (int, float))
                            for r in clean["recent"][:3]))
        # never more than two in the slots at once (the fake logs how many were active at each admission)
        active = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertTrue(all(a <= 1 for a in active), active)


class SlotRead(FakeEngineCase):
    """INFO slot_read=1: the engine reads a conversation's next turn in the slot that holds it.  The server asks for it
    (BGEN ... slot_read=1), takes an admission that answers without a token, and - while several conversations are
    going on - sends the turn to its slot even when nothing else runs at that moment."""

    def tokens(self, ids, max_new=64):
        return [t for t in self.engine.generate_batched(list(ids), max_new, {}, threading.Event()) if t is not None]

    def two_chats(self):
        """Two conversations decoded at once, each left in a slot -> (prompt, reply) of the second."""
        a, b = list(b"first LONGREPLY chat " + b"a" * 600), list(b"second chat " + b"b" * 600)
        out = {}
        ta = threading.Thread(target=lambda: out.__setitem__("a", self.tokens(a)))
        ta.start()
        time.sleep(0.15)
        out["b"] = self.tokens(b)
        ta.join(30)
        self.assertEqual(bytes(out["a"][:-1]), b"ok, " + b"la " * 15 + b"done.")
        self.assertEqual(bytes(out["b"][:-1]), b"ok, done.")
        return b, out["b"]

    def test_the_next_turn_is_read_in_its_slot_and_gives_the_whole_reply(self):
        self.start(2, slot_cache=True, more=("--slotread",))
        prompt, reply = self.two_chats()
        turn = prompt + reply + list(b" and then?")
        before = len(self.log.read_text())
        got = self.tokens(turn)
        self.assertEqual(bytes(got[:-1]), b"ok, done.")   # every token of the reply, the first one too
        new = self.log.read_text()[before:].splitlines()
        # in its slot although no other request was running, and read there
        self.assertEqual([x.split()[0] for x in new], ["BGEN", "SLOTREAD"])
        self.assertEqual(new[1].split()[2], str(len(turn) - len(prompt) - len(reply) + 1))
        slot = int(new[0].split()[1])
        self.assertEqual(self.engine.slot_held[slot], turn + got[:-1])   # what the turn after it continues from
        self.assertEqual(self.engine.last["prompt_ms"], 4.0)             # the admission's 1.0 and the slot's read=3.0
        self.assertEqual(self.engine.last["generated"], len(got))

    def test_one_conversation_alone_keeps_the_solo_path(self):
        self.start(2, slot_cache=True, more=("--slotread",))
        prompt = list(b"the only chat " + b"c" * 600)
        reply = self.tokens(prompt)
        self.assertEqual(bytes(self.tokens(prompt + reply + list(b" more?"))[:-1]), b"ok, done.")
        self.assertEqual([x.split()[0] for x in self.log.read_text().splitlines()], ["GEN", "GEN"])

    def test_an_engine_that_does_not_say_slot_read_is_served_as_before(self):
        self.start(2, slot_cache=True)
        prompt, reply = self.two_chats()
        before = len(self.log.read_text())
        self.assertEqual(bytes(self.tokens(prompt + reply + list(b" and then?"))[:-1]), b"ok, done.")
        self.assertEqual(self.log.read_text()[before:].split()[0], "GEN")
        self.assertFalse(any(x.endswith(" sr") for x in self.log.read_text().splitlines()))



class BatchDraftCounters(FakeEngineCase):
    """#5890: with --batch-mtp the engine's BDONE line carries the slot's own draft counters (drafts=<checked>:<kept>), and the response's
    draft_n / draft_n_accepted read them; an engine that does not say it leaves them as before."""

    def tokens(self, ids, max_new=64):
        return [t for t in self.engine.generate_batched(list(ids), max_new, {}, threading.Event()) if t is not None]

    def two_chats(self):
        """Two conversations at once, so the second one runs in a batch slot -> the second one's engine record right after its reply."""
        a, b = list(b"first LONGREPLY chat " + b"a" * 600), list(b"second chat " + b"b" * 600)
        ta = threading.Thread(target=lambda: self.tokens(a))
        ta.start()
        time.sleep(0.15)
        self.tokens(b)
        last = dict(self.engine.last)
        ta.join(30)
        return last

    def test_a_batch_slot_request_reports_its_drafts(self):
        self.start(2, more=("--drafts",))
        last = self.two_chats()
        self.assertGreater(last["drafts_offered"], 0)
        self.assertEqual((last["drafts_offered"], last["drafts_accepted"]), (2 * last["generated"], last["generated"]))

    def test_an_engine_that_does_not_say_drafts_is_read_as_before(self):
        self.start(2)
        last = self.two_chats()
        self.assertFalse(last.get("drafts_offered"))


class EngineOwnedDefaults(unittest.TestCase):
    """The parallel stack, the GDN speedups, the Q8_0 hyper-connection read and the Metal fp16 windows are the engine's own defaults
    (src/core/arch_defaults.cpp, generate.cpp): the server adds none of them, and a value the config or the shell sets still reaches the engine."""
    NAMES = ("STRATA_CKPT_POOL", "STRATA_CKPT_POOL_READY", "STRATA_SLOT_CKPT_MOVE", "STRATA_SLOT_COPY_DIRECT", "STRATA_SLOT_COPY_BATCHSYNC",
             "STRATA_BATCH_GDN_GROUPS", "STRATA_BATCH_ATTN_ROWS", "STRATA_BATCH_SELF_COMMIT", "STRATA_QSA_SLOTS",
             "STRATA_GDN_TC", "STRATA_GDN_CONVL2", "STRATA_GDN_CHUNKED", "STRATA_HC_Q8", "STRATA_METAL_F16")

    def env_for(self, cfg, base=None):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, base or {}, clear=False):
            for k in self.NAMES:
                if not (base and k in base):
                    os.environ.pop(k, None)
            return server.child_env(cfg)

    def test_server_adds_none(self):
        for cfg in ({"parallel": 8, "args": []}, {"args": ["--batch", "4"]}, {"parallel": 8, "args": [], "backend": "hip"}, {}):
            env = self.env_for(cfg)
            for k in self.NAMES:
                self.assertNotIn(k, env, (k, cfg))

    def test_explicit_values_reach_the_engine(self):
        env = self.env_for({"parallel": 8, "args": [], "env": {"STRATA_BATCH_GDN_GROUPS": "0"}}, {"STRATA_CKPT_POOL": "0"})
        self.assertEqual(env["STRATA_BATCH_GDN_GROUPS"], "0")
        self.assertEqual(env["STRATA_CKPT_POOL"], "0")


class SlotTurnAt(FakeEngineCase):
    """With batch slots every GEN and BGEN names the prompt's last turn (turn_at), as one request's GEN does: the
    engine reads a prompt in calls that stop there, and Inkling 2's greedy answer depends on that grouping."""

    def raw(self):
        return [line.split() for line in self.rawlog.read_text().splitlines()]

    def start_raw(self, slots):
        self.rawlog = Path(tempfile.mkdtemp()) / "raw.log"
        self.addCleanup(lambda: self.rawlog.parent.exists() and __import__("shutil").rmtree(self.rawlog.parent))
        self.start(slots, more=("--rawlog", str(self.rawlog)))

    def expected(self, f):
        return self.engine.turn_key([int(x) for x in f[-1].split(",")]).strip()

    def test_a_request_alone_carries_turn_at(self):
        self.start_raw(2)
        self.chat("hello there", max_tokens=8)
        (f,) = self.raw()
        self.assertEqual(f[0], "GEN", f)
        self.assertTrue(self.expected(f).startswith("turn_at="), "the template's turn opener is in the prompt")
        self.assertIn(self.expected(f), f)

    def test_admissions_carry_turn_at(self):
        self.start_raw(2)
        BatchLegAccounting.queued_chats(self)   # two requests waiting at once: both go to slots
        bgen = [f for f in self.raw() if f[0] == "BGEN"]
        self.assertGreaterEqual(len(bgen), 2, self.raw())
        for f in bgen:
            self.assertIn(self.expected(f), f)


class StrataPinWithBatch(FakeEngineCase):
    """Named Host-RAM prefix pinning (`strata_pin`, `PIN_CUR`, `PIN_LOAD`, `GEN 0 prefill=1`) under `--batch`."""

    def post(self, body):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode())

    def test_strata_pin_works_with_batch_and_both_parallel_slots_reuse_pin(self):
        self.start(2, more=("--pins",))
        meta_sys = "Meta static instructions carefully followed across rooms. " * 3
        alter_sys = "Alter ego static system persona instructions. " * 3
        anchor = "<!-- PIN_END -->"
        tail = " Dynamic timestamp: 2026-11-30."

        st1, r1 = self.post({
            "model": "x", "max_tokens": 0, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": meta_sys + anchor + tail},
                         {"role": "user", "content": "warmup"}],
            "strata_pin": {"name": "meta", "prefill_only": True, "resident": "ram", "anchor": anchor},
        })
        self.assertEqual(st1, 200, r1)
        self.assertEqual(r1["strata_pin"]["name"], "meta")
        self.assertEqual(r1["strata_pin"]["status"], "pinned")
        pinned_tokens = r1["strata_pin"]["tokens"]
        self.assertGreater(pinned_tokens, 32)

        st2, r2 = self.post({
            "model": "x", "max_tokens": 16, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": alter_sys},
                         {"role": "user", "content": "hello"}],
            "strata_pin": {"name": "alter_ego", "prefill_only": False, "resident": "ram"},
        })
        self.assertEqual(st2, 200, r2)
        self.assertEqual(r2["strata_pin"]["name"], "alter_ego")
        self.assertEqual(r2["strata_pin"]["status"], "pinned")

        results = {}
        def run_req(tag):
            results[tag] = self.post({
                "model": "x", "max_tokens": 64, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": meta_sys + f"persona={tag} " + tail},
                             {"role": "user", "content": f"LONGREPLY {tag}"}],
            })

        t1 = threading.Thread(target=run_req, args=("a",))
        t2 = threading.Thread(target=run_req, args=("b",))
        t1.start()
        time.sleep(0.15)
        t2.start()
        t1.join(30)
        t2.join(30)
        for tag in ("a", "b"):
            st, body = results[tag]
            self.assertEqual(st, 200, (tag, body))
            self.assertEqual(body["usage"]["prompt_tokens_details"]["cached_tokens"], pinned_tokens, (tag, body))
        lines = self.log.read_text().splitlines()
        self.assertEqual([l.split()[0] for l in lines[:3]], ["GEN", "GEN", "GEN"])
        self.assertTrue(any(l.startswith("BGEN ") for l in lines), lines)

    def test_strata_pin_preempted_and_retried_under_batch(self):
        self.start(2, more=("--pins", "--slow-prefill"))
        long_sys = "Static instructions prefix repeated to trigger multiple chunks. " * 6
        out = {}

        def run_warm():
            out["warm"] = self.post({
                "model": "x", "max_tokens": 1,
                "messages": [{"role": "system", "content": long_sys},
                             {"role": "user", "content": "warmup"}],
                "strata_pin": {"name": "preempt_batch", "prefill_only": True},
            })

        t = threading.Thread(target=run_warm, daemon=True)
        t.start()
        deadline = time.monotonic() + 10.0
        while self.engine.progress is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNotNone(self.engine.progress, "prefill warmup did not start emitting PP progress")
        real = self.chat("urgent interactive query", max_tokens=16)
        self.assertEqual(real["choices"][0]["message"]["content"], "ok, done.")
        t.join(30)
        self.assertIn("warm", out)
        st, body = out["warm"]
        self.assertEqual(st, 200, body)
        self.assertGreaterEqual(body["strata_pin"]["preempted"], 1)
        self.assertEqual(body["strata_pin"]["status"], "pinned")

    def test_strata_pin_cache_mode_under_batch_no_pin_cur_and_preempt_skips(self):
        self.start(2, more=("--pins", "--slow-prefill"))
        room_sys = "Ephemeral room cache warmup prefix for batch engine. " * 6

        # 1) Preempted mid-prefill under --batch: skips immediately without retrying or calling PIN_CUR
        out = {}

        def run_warm():
            out["warm"] = self.post({
                "model": "x", "max_tokens": 1,
                "messages": [{"role": "system", "content": room_sys},
                             {"role": "user", "content": "warmup"}],
                "strata_pin": {"name": "room-cache-preempt", "resident": "cache", "prefill_only": True},
            })

        t = threading.Thread(target=run_warm, daemon=True)
        t.start()
        deadline = time.monotonic() + 10.0
        while self.engine.progress is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNotNone(self.engine.progress, "prefill warmup did not start emitting PP progress")
        real = self.chat("urgent interactive query", max_tokens=16)
        self.assertEqual(real["choices"][0]["message"]["content"], "ok, done.")
        t.join(30)
        self.assertIn("warm", out)
        st, body = out["warm"]
        self.assertEqual(st, 200, body)
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "preempted")
        self.assertEqual(body["strata_pin"]["preempted"], 1)
        self.assertEqual(body["usage"]["prompt_tokens"], 0)
        self.assertEqual(body["usage"]["total_tokens"], 0)

        # 2) Idle warm completes without PIN_CUR
        st_ok, body_ok = self.post({
            "model": "x", "max_tokens": 16,
            "messages": [{"role": "system", "content": "Short idle cache warm."},
                         {"role": "user", "content": "warmup"}],
            "strata_pin": {"name": "room-cache-ok", "resident": "cache"},
        })
        self.assertEqual(st_ok, 200, body_ok)
        self.assertIs(body_ok["strata_pin"]["skipped"], False)
        self.assertEqual(body_ok["strata_pin"]["pin_ms"], 0.0)
        self.assertGreater(body_ok["strata_pin"]["tokens"], 0)
        self.assertEqual(body_ok["usage"]["prompt_tokens"], body_ok["strata_pin"]["tokens"])

        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("PIN_CUR") for l in lines), lines)
        # 3 GEN lines total: 1 preempted warm (no retry) + 1 interactive chat + 1 idle warm
        gen_lines = [l for l in lines if l.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 3, lines)
        self.assertEqual(sum(1 for l in gen_lines if l == gen_lines[0]), 1, lines)

        # 3) While a batch decode slot is active, resident="cache" fails fast with skipped=True, reason="busy"
        busy_out = {}
        t_busy = threading.Thread(target=lambda: busy_out.__setitem__("chat", self.chat("LONGREPLY busy", max_tokens=64)))
        t_busy.start()
        deadline = time.monotonic() + 10.0
        while not any(self.engine.slot_busy) and self.svc.real_requests_pending == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        st_busy, body_busy = self.post({
            "model": "x", "max_tokens": 1,
            "messages": [{"role": "system", "content": "Short busy cache warm."},
                         {"role": "user", "content": "warmup"}],
            "strata_pin": {"name": "room-cache-busy", "resident": "cache"},
        })
        t_busy.join(30)
        self.assertEqual(st_busy, 200, body_busy)
        self.assertIs(body_busy["strata_pin"]["skipped"], True)
        self.assertEqual(body_busy["strata_pin"]["reason"], "busy")
        self.assertEqual(body_busy["usage"]["prompt_tokens"], 0)
        self.assertIn("done.", busy_out["chat"]["choices"][0]["message"]["content"])

    def test_load_saved_pins_reloads_and_busy_slot_refuses_direct_pin(self):
        self.start(2, more=("--pins",))
        pins_dir = Path(self.tmp.name) / "cfg.pins"
        pins_dir.mkdir(parents=True, exist_ok=True)
        (pins_dir / "saved.bin").write_text(json.dumps([101, 102, 103, 104]), encoding="utf-8")
        (pins_dir / "disk").mkdir(parents=True, exist_ok=True)
        (pins_dir / "disk" / "saved-xhigh.bin").write_text(json.dumps([201, 202, 203, 204, 205]), encoding="utf-8")
        self.svc.config_path = str(Path(self.tmp.name) / "cfg.json")
        self.svc.load_saved_pins()

        # Next request starting with either RAM pin or disk pin tokens reuses them in batch mode.
        r_hit = self.engine.generate_batched([101, 102, 103, 104, 105, 106], 8, {}, threading.Event())
        toks = [t for t in r_hit if t is not None]
        self.assertTrue(toks)
        self.assertEqual(self.engine.last["reused"], 4)
        r_disk = self.engine.generate_batched([201, 202, 203, 204, 205, 206], 8, {}, threading.Event())
        self.assertTrue([t for t in r_disk if t is not None])
        self.assertEqual(self.engine.last["reused"], 5)

        # While two batch slots are active, direct PIN_CUR refuses cleanly without breaking active decodes.
        out = {}
        t1 = threading.Thread(target=lambda: out.__setitem__("a", self.chat("LONGREPLY one", max_tokens=64)))
        t2 = threading.Thread(target=lambda: out.__setitem__("b", self.chat("LONGREPLY two", max_tokens=64)))
        t1.start()
        time.sleep(0.1)
        t2.start()
        deadline = time.monotonic() + 10.0
        while sum(1 for v in self.engine.slot_busy if v) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(sum(1 for v in self.engine.slot_busy if v), 1)
        with self.assertRaisesRegex(ValueError, "idle"):
            self.engine.pin_cur("during_decode")
        t1.join(30)
        t2.join(30)
        self.assertIn("done.", out["a"]["choices"][0]["message"]["content"])
        self.assertIn("done.", out["b"]["choices"][0]["message"]["content"])

    def test_batch_warm_start_atomic_prefill_pin_cur_and_reload(self):
        """Real StrataEngine --batch warm_start runs prefill_only + PIN_CUR atomically, reloads via PIN_LOAD,
        and never pins a user's prompt when preempted mid-prefill."""
        self.start(2, more=("--pins",))
        cfg_path = Path(self.tmp.name) / "cfg.json"
        self.svc.config_path = str(cfg_path)
        self.svc.warm_start = True
        warm_ids = list(range(300, 300 + server.WARM_MIN_TOKENS + 16))
        self.svc.warm_path().write_text(json.dumps(warm_ids), encoding="utf-8")

        # 1) Cold start (no .bin yet): prefill=1 + PIN_CUR writes .bin and pins in RAM
        self.svc.start_warm()
        for t in list(threading.enumerate()):
            if t.name == "warm-start":
                t.join(10)
        bins = sorted(Path(self.tmp.name).glob("cfg.warm-start-*.bin"))
        self.assertEqual(len(bins), 1)
        self.assertEqual(json.loads(bins[0].read_text(encoding="utf-8")), warm_ids)

        # Next batched request starting with warm_ids hits RESUME len(warm_ids)
        toks = [t for t in self.engine.generate_batched(warm_ids + [999, 998], 4, {}, threading.Event())
                if t is not None]
        self.assertTrue(toks)
        self.assertEqual(self.engine.last["reused"], len(warm_ids))

        # 2) Restarted engine with existing .bin: PIN_LOAD reloads without prefilling
        self.engine.unpin_slot("_warm_start")
        self.svc.start_warm()
        for t in list(threading.enumerate()):
            if t.name == "warm-start":
                t.join(10)
        toks2 = [t for t in self.engine.generate_batched(warm_ids + [997, 996], 4, {}, threading.Event())
                 if t is not None]
        self.assertTrue(toks2)
        self.assertEqual(self.engine.last["reused"], len(warm_ids))

        # 3) Preempted mid-prefill: user request sets warm_stop -> warm_start aborts without calling PIN_CUR
        self.engine.unpin_slot("_warm_start")
        bins[0].unlink()
        self.tearDown()
        self.start(2, more=("--pins", "--slow-prefill"))
        cfg_path2 = Path(self.tmp.name) / "cfg.json"
        self.svc.config_path = str(cfg_path2)
        self.svc.warm_start = True
        self.svc.warm_path().write_text(json.dumps(warm_ids), encoding="utf-8")
        self.svc.start_warm()
        deadline = time.monotonic() + 10.0
        while self.engine.progress is None and time.monotonic() < deadline:
            time.sleep(0.01)
        real = self.chat("urgent interactive query", max_tokens=16)
        self.assertEqual(real["choices"][0]["message"]["content"], "ok, done.")
        for t in list(threading.enumerate()):
            if t.name == "warm-start":
                t.join(10)
        # No .bin file created -> user's prompt was NEVER pinned as _warm_start!
        self.assertEqual(list(Path(self.tmp.name).glob("cfg.warm-start-*.bin")), [])


class MaxActiveDecodeParsing(unittest.TestCase):
    """P0-a: CLI / config / env parsing for --max-active-decode and --decode-quantum."""

    def test_parse_max_active_decode(self):
        p = server.parse_max_active_decode
        self.assertIsNone(p(None))
        self.assertIsNone(p(0))
        self.assertIsNone(p("0"))
        self.assertIsNone(p("off"))
        self.assertIsNone(p("NONE"))
        self.assertEqual(p("auto"), "auto")
        self.assertEqual(p(" AUTO "), "auto")
        self.assertEqual(p(2), 2)
        self.assertEqual(p("4"), 4)
        for bad in (True, False, -1, 1025, "1025", "fast", 2.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                p(bad)

    def test_parse_decode_quantum(self):
        p = server.parse_decode_quantum
        self.assertIsNone(p(None))
        self.assertEqual(p(0), 0)
        self.assertEqual(p("0"), 0)
        self.assertEqual(p("off"), 0)
        self.assertEqual(p(8), 8)
        self.assertEqual(p("64"), 64)
        self.assertEqual(p(4096), 4096)
        for bad in (True, False, -1, 1, 7, 4097, "7", "auto"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                p(bad)

    def test_configured_decode_cap_env_fallback_and_cfg_precedence(self):
        import os
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_MAX_ACTIVE_DECODE", None)
            os.environ.pop("STRATA_DECODE_QUANTUM", None)
            self.assertEqual(server.configured_decode_cap({}), (None, None))
            os.environ["STRATA_MAX_ACTIVE_DECODE"] = "auto"
            os.environ["STRATA_DECODE_QUANTUM"] = "32"
            self.assertEqual(server.configured_decode_cap({}), ("auto", 32))
            self.assertEqual(server.configured_decode_cap({"max_active_decode": 2, "decode_quantum": 0}), (2, 0))


class MaxActiveDecode(FakeEngineCase):
    """P0-a: decouple resident KV slots (--batch 4) from simultaneous Engine::step() rows."""

    def start_capped(self, slots=4, max_active=2, quantum=0, more=()):
        self.start(slots, reuse=True, more=("--log-steps", *more))
        self.engine.max_active_decode = server.parse_max_active_decode(max_active)
        self.engine.decode_quantum = server.parse_decode_quantum(quantum)

    def step_counts(self):
        return [int(line.split()[1]) for line in self.log.read_text().splitlines() if line.startswith("STEP ")]

    def test_turn_boundary_cap_limits_active_rows_and_preserves_4_resident_kv_slots(self):
        self.start_capped(slots=4, max_active=2, quantum=0, more=("--partial-cached",))
        prompts = [f"room{i}_" + chr(ord("a") + i) * 64 + " LONGREPLY" for i in range(4)]
        out, errors = {}, []

        def run(i):
            try:
                out[i] = self.chat(prompts[i], max_tokens=64)
            except Exception as e:
                errors.append((i, repr(e)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        want = "ok, " + "la " * 15 + "done."
        for i in range(4):
            self.assertEqual(out[i]["choices"][0]["message"]["content"], want)
        steps = self.step_counts()
        self.assertTrue(steps, "expected batched STEP lines")
        self.assertLessEqual(max(steps), 2, f"engine stepped >2 rows simultaneously: {steps}")
        self.assertIn(2, steps, f"expected 2-way active decode concurrency: {steps}")
        # All 4 resident KV slots hold distinct conversations and are matched on the next turn without eviction.
        self.assertEqual(sum(1 for h in self.engine.slot_held if h), 4)
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_paused, set())
        self.assertEqual(len(self.engine.decode_waiters), 0)
        for b in range(4):
            follow_up = list(self.engine.slot_held[b]) + [ord("?"), ord("!")]
            with self.engine.slot_cv:
                self.assertEqual(self.engine.pick_slot(follow_up), b)

    def test_quantum_time_slicing_fairness_exact_output_and_guard_a_slot_held(self):
        self.start_capped(slots=4, max_active=2, quantum=12, more=("--partial-cached", "--readfield", "--drafts"))
        prompts = [f"chat{i}_" + chr(ord("w") + i) * 48 + " LONGREPLY" for i in range(4)]
        out, errors = {}, []
        saw_paused = []

        def run(i):
            try:
                out[i] = self.chat(prompts[i], max_tokens=64)
            except Exception as e:
                errors.append((i, repr(e)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
        poll_end = time.monotonic() + 20.0
        while any(t.is_alive() for t in threads) and time.monotonic() < poll_end:
            m = self.get("/metrics")["live"]
            if any(s["state"] == "paused" for s in m.get("slots", [])):
                saw_paused.append(m)
            time.sleep(0.02)
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        want = "ok, " + "la " * 15 + "done."
        for i in range(4):
            self.assertEqual(out[i]["choices"][0]["message"]["content"], want)
            # Original prompt reuse (3 from FAKE_BATCH --reuse), NOT resumed leg's len(prompt)+out-1.
            self.assertEqual(out[i]["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
            self.assertEqual(out[i]["timings"]["predicted_n"], 55)
            # Multi-leg draft totals summed across quantums (2*55 offered, 55 accepted minus admission tokens).
            self.assertGreater(out[i]["timings"]["draft_n"], 0)
        log_lines = self.log.read_text().splitlines()
        steps = self.step_counts()
        self.assertTrue(steps)
        self.assertLessEqual(max(steps), 2, f"engine stepped >2 rows simultaneously: {steps}")
        bstops = [l for l in log_lines if l.startswith("BSTOP ")]
        self.assertGreaterEqual(len(bstops), 2, f"expected cooperative quantum BSTOP yields, got: {log_lines}")
        self.assertTrue(saw_paused, "expected /metrics to expose paused slots while time-slicing")
        self.assertTrue(any(m.get("max_active_decode") == 2 for m in saw_paused))
        # Guard (a): every slot_held matches exact prompt + reply[:-1] (54 reply tokens fed before EOS).
        reply_ids = list(want.encode())
        for b in range(4):
            self.assertEqual(self.engine.slot_held[b][-len(reply_ids):], reply_ids, f"slot {b} held tail drifted")
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_paused, set())
        self.assertEqual(self.engine.slot_busy, [False] * 4)

    def test_no_spurious_bstop_when_no_waiters(self):
        self.start_capped(slots=4, max_active=2, quantum=12, more=("--partial-cached",))
        out, errors = {}, []

        def run(i):
            try:
                out[i] = self.chat(f"solo2_{i} LONGREPLY", max_tokens=64)
            except Exception as e:
                errors.append((i, repr(e)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        bstops = [l for l in self.log.read_text().splitlines() if l.startswith("BSTOP ")]
        self.assertEqual(bstops, [], f"unexpected BSTOP with no queued decode waiters: {bstops}")

    def test_cancel_while_paused_and_mid_decode_cleans_permits_and_avoids_double_count(self):
        self.start_capped(slots=4, max_active=1, quantum=12, more=("--partial-cached",))
        p_a = list(b"reqA LONGREPLY " + b"a" * 32)
        p_b = list(b"reqB LONGREPLY " + b"b" * 32)
        p_c = list(b"reqC LONGREPLY " + b"c" * 32)
        cancel_a, cancel_b, cancel_c = threading.Event(), threading.Event(), threading.Event()
        got, last_snap, errs = {}, {}, []

        def worker(name, ids, cancel, stop_after=None):
            toks = []
            try:
                for tok in self.engine.generate_batched(ids, 64, {}, cancel):
                    if tok is not None:
                        toks.append(tok)
                        if stop_after is not None and len(toks) >= stop_after:
                            cancel.set()
            except Exception as e:
                errs.append((name, repr(e)))
            got[name] = toks
            last_snap[name] = dict(self.engine.last or {})

        ta = threading.Thread(target=worker, args=("a", p_a, cancel_a))
        tb = threading.Thread(target=worker, args=("b", p_b, cancel_b))
        tc = threading.Thread(target=worker, args=("c", p_c, cancel_c, 6))
        with self.engine.ctl:
            ta.start()
            tb.start()
            tc.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        # Wait until at least one request is paused in decode_waiters, then cancel b while paused!
        deadline = time.monotonic() + 5.0
        while not self.engine.decode_waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        # Let one quantum complete so a pauses with partial output, then cancel a while paused.
        deadline = time.monotonic() + 5.0
        while not self.engine.slot_paused and time.monotonic() < deadline:
            time.sleep(0.01)
        cancel_b.set()
        ta.join(30); tb.join(30); tc.join(30)
        # Wait briefly for any background BDONE cleanup from mid-decode cancel of c.
        deadline = time.monotonic() + 5.0
        while any(self.engine.slot_busy) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(errs, [])
        want = list(b"ok, " + b"la " * 15 + b"done.") + [257]
        self.assertEqual(got["a"], want)
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_paused, set())
        self.assertEqual(len(self.engine.decode_waiters), 0)
        self.assertEqual(self.engine.slot_busy, [False] * 4)
        # If b emitted tokens before pausing and being cancelled, generated must never exceed 2x actual tokens.
        if got["b"] and last_snap["b"].get("generated") is not None:
            self.assertLessEqual(last_snap["b"]["generated"], len(got["b"]) + 2)

    def test_queue_timeout_before_first_token_vs_cleared_across_quantums(self):
        # Part 1: queue_timeout expires while waiting for first decode permit (quantum=0).
        self.start_capped(slots=4, max_active=1, quantum=0, more=("--partial-cached",))
        p_long = list(b"hold LONGREPLY " + b"x" * 32)
        p_wait = list(b"wait LONGREPLY " + b"y" * 32)
        res = {}
        c1 = threading.Event()
        t1_started = threading.Event()
        c1._strata_queue_started = t1_started.set
        c2 = threading.Event()
        # Start t1 first and wait until it owns ctl and has sent GEN, then start t2 so t1 always promotes
        # and takes the single max_active=1 decode permit while t2 waits in decode_waiters and expires.
        t1 = threading.Thread(target=lambda: res.__setitem__(
            "1", [t for t in self.engine.generate_batched(p_long, 64, {}, c1) if t is not None]))
        def run_c2():
            try:
                res["2"] = ("ok", [t for t in self.engine.generate_batched(p_wait, 64, {}, c2) if t is not None])
            except Exception as e:
                res["2"] = ("err", e)
        t2 = threading.Thread(target=run_c2)
        t1.start()
        self.assertTrue(t1_started.wait(10.0), "t1 did not start")
        c2._strata_queue_deadline = time.monotonic() + 0.25
        t2.start()
        t1.join(30); t2.join(30)
        self.assertEqual(res["2"][0], "err", res)
        self.assertIsInstance(res["2"][1], server.QueueWaitExpired)
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_busy, [False] * 4)

        # Part 2: once first BGEN starts, deadline is cleared so later quantum pauses never expire.
        self.engine.decode_quantum = 12
        out_q, errs = {}, []
        t0 = time.monotonic()

        def run_with_deadline(name, ids):
            ev = threading.Event()
            ev._strata_queue_deadline = time.monotonic() + 0.9
            try:
                out_q[name] = [t for t in self.engine.generate_batched(ids, 64, {}, ev) if t is not None]
            except Exception as e:
                errs.append((name, repr(e)))

        t_a = threading.Thread(target=run_with_deadline, args=("a", p_long))
        t_b = threading.Thread(target=run_with_deadline, args=("b", p_wait))
        with self.engine.ctl:
            t_a.start()
            t_b.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        t_a.join(30); t_b.join(30)
        elapsed = time.monotonic() - t0
        self.assertGreater(elapsed, 0.9, "total quantum run must outlive original queue deadline")
        self.assertEqual(errs, [])
        want = list(b"ok, " + b"la " * 15 + b"done.") + [257]
        self.assertEqual(out_q["a"], want)
        self.assertEqual(out_q["b"], want)

    def test_auto_mode_all_cached_bypass_and_dynamic_vram_resize(self):
        self.start_capped(slots=4, max_active="auto", quantum=16, more=("--all-cached",))
        self.assertTrue(self.engine._is_all_cached())
        self.assertEqual(self.engine._effective_max_active_decode(), 4)
        # Shrinking VRAM makes cache partial -> auto cap engages immediately to 2.
        self.engine._vram(2048)
        self.assertFalse(self.engine._is_all_cached())
        self.assertEqual(self.engine._effective_max_active_decode(), 2)
        # Growing VRAM back to 100% cached -> auto cap relaxes back to 4.
        self.engine._vram(0)
        self.assertTrue(self.engine._is_all_cached())
        self.assertEqual(self.engine._effective_max_active_decode(), 4)

    def test_restart_preserves_cap_and_coalesce_respects_cap(self):
        self.start_capped(slots=4, max_active=2, quantum=16, more=("--partial-cached", "--co-read"))
        script = Path(self.tmp.name) / "fake_strata.py"
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine.restart()
        self.assertEqual(self.engine.max_active_decode, 2)
        self.assertEqual(self.engine.decode_quantum, 16)
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_paused, set())
        # Coalescing with cap=2 must never cause >2 simultaneous active decode rows.
        prompts = [f"co{i}_" + "z" * 48 + " LONGREPLY" for i in range(4)]
        out, errs = {}, []

        def run(i):
            try:
                out[i] = self.chat(prompts[i], max_tokens=64)
            except Exception as e:
                errs.append((i, repr(e)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
        for t in threads:
            t.join(30)
        self.assertEqual(errs, [])
        self.assertLessEqual(max(self.step_counts()), 2)

    def test_vram_relax_cascades_wakeup_to_all_waiters_and_restart_while_paused(self):
        # Part 1: _vram(0) raising auto cap 2->4 must wake BOTH queued waiters immediately (<0.5s, not 1.0s poll).
        self.start_capped(slots=4, max_active="auto", quantum=0, more=("--partial-cached",))
        prompts = [list(f"w{i} LONGREPLY ".encode() + b"q" * 32) for i in range(4)]
        out, errs = {}, []

        def run(i):
            try:
                out[i] = [t for t in self.engine.generate_batched(prompts[i], 64, {}, threading.Event()) if t is not None]
            except Exception as e:
                errs.append((i, repr(e)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
        deadline = time.monotonic() + 5.0
        while len(self.engine.decode_waiters) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(self.engine.decode_waiters), 2)
        t0 = time.monotonic()
        with self.engine.ctl:
            self.engine._vram(0)
        deadline = time.monotonic() + 5.0
        while len(self.engine.decode_waiters) > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        wake_s = time.monotonic() - t0
        self.assertEqual(len(self.engine.decode_waiters), 0)
        self.assertLess(wake_s, 0.5, f"both waiters must wake immediately without 1.0s timeout (took {wake_s:.3f}s)")
        for t in threads:
            t.join(30)
        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)

        # Part 2: restart() while a waiter is paused must fail it with EngineDied without clobbering new slot_live.
        self.engine.close()
        self.tmp.cleanup()
        self.start_capped(slots=4, max_active=1, quantum=0, more=("--partial-cached",))
        errs2 = {}

        def run2(i):
            try:
                [t for t in self.engine.generate_batched(prompts[i], 64, {}, threading.Event()) if t is not None]
                errs2[i] = None
            except Exception as e:
                errs2[i] = e

        t_a = threading.Thread(target=run2, args=(0,))
        t_b = threading.Thread(target=run2, args=(1,))
        with self.engine.ctl:
            t_a.start(); t_b.start()
            deadline = time.monotonic() + 5.0
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        deadline = time.monotonic() + 5.0
        while len(self.engine.decode_waiters) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(self.engine.decode_waiters), 1)
        script = Path(self.tmp.name) / "fake_strata.py"
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine.restart()
        t_a.join(30); t_b.join(30)
        self.assertTrue(any(isinstance(e, server.EngineDied) for e in errs2.values()), errs2)
        self.assertEqual(self.engine.slot_live, [None] * 4)
        self.assertEqual(self.engine.active_decode_slots, set())
        self.assertEqual(self.engine.slot_paused, set())


class BatchFastStreamDrainTests(FakeEngineCase):
    """Verify opt-in _strata_yield_batches non-blocking drain in generate_batched() preserves exact tokens and BDONE."""

    def test_parallel_batch_yield_parity_and_slot_cleanup(self):
        self.start(slots=4)
        prompts = [list(f"LONGREPLY req-{i}".encode("utf-8")) for i in range(4)]

        def collect(use_batches: bool):
            out = {}
            errs = []

            def run(idx):
                try:
                    cancel = threading.Event()
                    if use_batches:
                        cancel._strata_yield_batches = True
                    flat = []
                    for item in self.engine.generate_batched(prompts[idx], 80, {}, cancel):
                        if item is None:
                            continue
                        if isinstance(item, tuple):
                            self.assertTrue(use_batches)
                            flat.extend(item)
                        else:
                            flat.append(item)
                    out[idx] = flat
                except Exception as e:
                    errs.append(e)

            threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(30)
            self.assertEqual(errs, [])
            return out

        ref = collect(False)
        batched = collect(True)
        self.assertEqual(batched, ref)
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.slot_releasing, set())


class SharedPrefixCoalesceTests(FakeEngineCase):
    """Opt-in shared-prefix suffix coalescing, alone bounce prevention, cancel cleanup, and default-off behavior."""

    def _start_sp(self, slots=4, more=()):
        self.start(slots=slots, more=("--co-read", "--radix-prefix", "--shared-prefix-mib", "64", "--ctx", "65536", *more))

    def test_coalesce_shared_prefix_defaults_off_when_unset(self):
        self._start_sp(slots=4)
        shared = [(i % 200) + 10 for i in range(19000)]
        prompts = [shared + [((i + 1 + s * 31) % 200) + 10 for i in range(1000)] for s in range(4)]

        lead_cancel = threading.Event()
        waiter_cancels = [threading.Event() for _ in range(3)]
        bco_calls = []

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            self.assertFalse(self.engine._coalesce_shared_prefix_enabled())
            with mock.patch.object(self.engine, "_send_bco", side_effect=lambda s, p, payload_bytes=None: bco_calls.append((s, len(p)))):
                now = time.monotonic()
                with self.engine.slot_cv:
                    self.engine.arrivals.extend([now] * 4)
                    for idx in range(3):
                        self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels[idx]])
                # Default OFF (unset): 20K prompts (> COALESCE_TOKENS) MUST NOT coalesce, preserving baseline behavior.
                self.assertEqual(self.engine._coalesce(lead_cancel, prompts[0]), 0)
                self.assertEqual(bco_calls, [])
            for off_val in ("", "0", "false", "OFF", "no"):
                with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": off_val}):
                    self.assertFalse(self.engine._coalesce_shared_prefix_enabled())
            for on_val in ("1", "true", "TRUE", "on", "yes"):
                with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": on_val}):
                    self.assertTrue(self.engine._coalesce_shared_prefix_enabled())

    def test_coalesce_shared_prefix_suffix_budget_and_rollback(self):
        self._start_sp(slots=4)
        # 4 prompts of 20,000 tokens sharing 19,000 prefix + 1,000 unique suffix:
        # full len (20,000) > COALESCE_TOKENS (16,384), but 4 * 1,000 suffix = 4,000 <= 16,384!
        shared = [(i % 200) + 10 for i in range(19000)]
        prompts = [shared + [((i + 1 + s * 31) % 200) + 10 for i in range(1000)] for s in range(4)]

        lead_cancel = threading.Event()
        waiter_cancels = [threading.Event() for _ in range(3)]
        bco_calls = []

        def fake_send_bco(slot, prompt, payload_bytes=None):
            bco_calls.append((slot, len(prompt)))

        with mock.patch.object(self.engine, "_send_bco", side_effect=fake_send_bco):
            now = time.monotonic()
            with self.engine.slot_cv:
                self.engine.arrivals.extend([now] * 4)
                for idx in range(3):
                    self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels[idx]])
            # Opt-in ON: all 3 shared-prefix followers MUST be picked!
            with mock.patch.dict(server.os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked = self.engine._coalesce(lead_cancel, prompts[0])
            self.assertEqual(picked, 3)
            self.assertEqual(len(bco_calls), 3)
            # Every picked waiter got a pre-assigned slot and active_decode permit.
            preslots = [getattr(c, "_strata_preslot", None) for c in waiter_cancels]
            self.assertEqual(len({s for s in preslots if s is not None}), 3)
            # Clean up pre-assigned slots via cancel helper and verify zero leaks.
            for c in waiter_cancels:
                self.engine._release_preslot(c)
            self.assertFalse(any(self.engine.slot_busy))
            self.assertEqual(self.engine.slot_claims, set())
            self.assertEqual(self.engine.active_decode_slots, set())
            self.assertEqual(self.engine.slot_live, [None] * 4)

            # Explicit OFF: STRATA_COALESCE_SHARED_PREFIX=0 MUST reject 20K prompts (> COALESCE_TOKENS).
            bco_calls.clear()
            waiter_cancels2 = [threading.Event() for _ in range(3)]
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                for idx in range(3):
                    self.engine.wait_lens.append([len(prompts[idx + 1]), now, True, prompts[idx + 1], waiter_cancels2[idx]])
            with mock.patch.dict(server.os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "0"}):
                picked_off = self.engine._coalesce(lead_cancel, prompts[0])
            self.assertEqual(picked_off, 0)
            self.assertEqual(bco_calls, [])

            # Independent non-shared 20K prompts (lcp=0) MUST NOT coalesce even when shared-prefix is ON!
            indep_prompts = [[((i + 5 + s * 53) % 200) + 10 for i in range(20000)] for s in range(4)]
            indep_cancels = [threading.Event() for _ in range(3)]
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                for idx in range(3):
                    self.engine.wait_lens.append([len(indep_prompts[idx + 1]), now, True, indep_prompts[idx + 1], indep_cancels[idx]])
            with mock.patch.dict(server.os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_indep = self.engine._coalesce(lead_cancel, indep_prompts[0])
            self.assertEqual(picked_indep, 0)

            # 2-request shared-prefix burst (below COALESCE_MIN_REQS=3) still coalesces the waiting shared follower,
            # while a follower whose suffix overflows COALESCE_TOKENS is rejected cleanly.
            bco_calls.clear()
            ok_c, big_c = threading.Event(), threading.Event()
            big_prompt = shared + [42] * 16000  # eff_lead(1000) + ok(1000) + big(16000) = 18000 > 16384
            with self.engine.slot_cv:
                self.engine.arrivals.clear()
                self.engine.arrivals.append(now)
                self.engine.wait_lens.clear()
                self.engine.wait_lens.append([len(prompts[1]), now, True, prompts[1], ok_c])
                self.engine.wait_lens.append([len(big_prompt), now, True, big_prompt, big_c])
            with mock.patch.dict(server.os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                picked_two = self.engine._coalesce(lead_cancel, prompts[0])
            self.assertEqual(picked_two, 1)
            self.assertIsNotNone(getattr(ok_c, "_strata_preslot", None))
            self.assertIsNone(getattr(big_c, "_strata_preslot", None))
            self.engine._release_preslot(ok_c)

            # Already-cancelled waiter is skipped and never leaks a slot.
            bco_calls.clear()
            dead_c = threading.Event()
            dead_c.set()
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                self.engine.wait_lens.append([len(prompts[1]), now, True, prompts[1], dead_c])
            with mock.patch.dict(server.os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                self.assertEqual(self.engine._coalesce(lead_cancel, prompts[0]), 0)
            self.assertFalse(any(self.engine.slot_busy))

    def test_no_solo_gen_bounce_when_burst_arrives_within_coalesce_wait(self):
        self._start_sp(slots=4, more=("--bintok",))
        shared = [65 + (i % 26) for i in range(1500)]
        p0 = shared + [65 + ((i + 1) % 26) for i in range(60)]
        p1 = shared + [65 + ((i + 7) % 26) for i in range(60)]
        out, errs = {}, []

        def run(idx, prompt, delay_s):
            if delay_s:
                time.sleep(delay_s)
            try:
                out[idx] = [t for t in self.engine.generate_batched(prompt, 16, {}, threading.Event()) if t is not None]
            except Exception as e:
                errs.append((idx, repr(e)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 60):
            t0 = threading.Thread(target=run, args=(0, p0, 0.0))
            t1 = threading.Thread(target=run, args=(1, p1, 0.015))
            t0.start()
            t1.start()
            t0.join(30)
            t1.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 2)
        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"expected zero solo GEN bounce; log={lines}")
        self.assertTrue(any(l.startswith("BCO ") for l in lines), f"expected BCO coalescing; log={lines}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_coalesced_follower_reports_reused_and_cleans_up_on_cancel(self):
        self._start_sp(slots=4)
        # Verify _control() preserves engine-reported RESUME <reused> for a pre-assigned coalesced slot.
        q = server.queue.Queue()
        q.put("BCOK 1 20000")
        q.put("RESUME 19000")
        q.put("T 77")
        q.put("DONE 1 20000 10.0 1.0 length 0 0 19000 0 0 0 0 0.0 1000 0")
        q.put("BADM 1 1")
        live = {
            "slot": 1, "request_id": "req-co", "state": "reading", "prefill_started": True,
            "prompt_tokens": 20000, "prompt_total": 20000, "prompt_read": 0,
            "prompt_reused": 0, "initial_reused": None, "generated": 0,
            "started": time.time(), "first_token": None,
        }
        toks = []
        self.engine._ctl_mode, self.engine._ctl_result = "batch", None
        list(self.engine._control(threading.Event(), toks.append, lines_q=q, phase="admit", prompt_len=20000, live=live))
        self.assertEqual(toks, [77])
        self.assertEqual(live["prompt_reused"], 19000)
        self.assertEqual(live["initial_reused"], 19000)
        self.assertEqual(self.engine.last["reused"], 19000)

        # Verify cancelling a follower while waiting on ctl releases its _strata_preslot cleanly.
        cancel = threading.Event()
        with self.engine.slot_cv:
            self.engine.slot_busy[2] = True
            self.engine.slot_claims.add(2)
            self.engine.active_decode_slots.add(2)
            self.engine.slot_live[2] = dict(live, slot=2)
            cancel._strata_preslot = 2
            cancel._strata_preslot_gen = self.engine.gen
            cancel._strata_co = True
        with self.engine.ctl:
            cancel.set()
            res = None
            gen = self.engine._take_control(cancel, 20000, new=True, prompt=[1] * 20000)
            try:
                while True:
                    next(gen)
            except StopIteration as si:
                res = si.value
        self.assertFalse(res)
        self.assertFalse(self.engine.slot_busy[2])
        self.assertNotIn(2, self.engine.slot_claims)
        self.assertNotIn(2, self.engine.active_decode_slots)
        self.assertIsNone(self.engine.slot_live[2])

    def test_solo_wait_cancel_exits_without_sending_and_skips_when_disabled(self):
        self._start_sp(slots=4, more=("--bintok",))
        p = [65 + (i % 26) for i in range(1500)]
        cancel = threading.Event()

        def cancel_soon():
            time.sleep(0.025)
            cancel.set()
            with self.engine.slot_cv:
                self.engine.slot_cv.notify_all()

        t_cancel = threading.Thread(target=cancel_soon)
        t_cancel.start()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(server, "COALESCE_WAIT_MS", 200):
            toks = [t for t in self.engine.generate_batched(p, 16, {}, cancel) if t is not None]
        t_cancel.join(5)
        self.assertEqual(toks, [])
        sent = self.log.read_text().splitlines() if self.log.exists() else []
        self.assertEqual(sent, [], f"canceled request during solo wait must send nothing; log={sent}")
        # Verify ctl was released cleanly (can acquire immediately) and no slots leaked.
        self.assertTrue(self.engine.ctl.acquire(blocking=False))
        self.engine.ctl.release()
        self.assertEqual(self.engine.slot_claims, set())

        # Default OFF (unset) and explicit STRATA_COALESCE_SHARED_PREFIX=0: solo wait does NOT sleep COALESCE_WAIT_MS.
        for env_patch in (None, "0"):
            send_delays = []
            orig_send_gen = self.engine._send_gen

            def spy_send_gen(*a, **kw):
                send_delays.append(time.monotonic() - t0)
                return orig_send_gen(*a, **kw)

            t0 = time.monotonic()
            with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
                with mock.patch.dict(server.os.environ, {}, clear=False):
                    if env_patch is None:
                        server.os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
                    else:
                        server.os.environ["STRATA_COALESCE_SHARED_PREFIX"] = env_patch
                    with mock.patch.object(server, "COALESCE_WAIT_MS", 500):
                        out = [t for t in self.engine.generate_batched(p, 4, {}, threading.Event()) if t is not None]
            self.assertTrue(len(out) > 0)
            self.assertTrue(send_delays and send_delays[0] < 0.15,
                            f"solo wait must be gated on shared-prefix enable (env={env_patch!r}); GEN sent after {send_delays}")

    def test_no_double_sleep_after_solo_wait_wakes_for_burst(self):
        self._start_sp(slots=4, more=("--bintok",))
        shared = [65 + (i % 26) for i in range(1500)]
        p0 = shared + [65 + ((i + 1) % 26) for i in range(60)]
        p1 = shared + [65 + ((i + 7) % 26) for i in range(60)]
        p2 = shared + [65 + ((i + 13) % 26) for i in range(60)]
        out, errs = {}, []
        skip_waits = []
        leader_sleeps = []
        bgen_delays = []
        orig_coalesce = self.engine._coalesce
        orig_send_gen = self.engine._send_gen
        orig_sleep = server.time.sleep

        def spy_coalesce(cancel, lead_prompt, skip_wait=False):
            skip_waits.append(skip_wait)
            if skip_wait:
                with mock.patch.object(server.time, "sleep", side_effect=lambda s: (leader_sleeps.append(s), orig_sleep(s))):
                    return orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)
            return orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)

        def spy_send_gen(cmd, *a, **kw):
            if cmd == "BGEN":
                bgen_delays.append(time.monotonic() - t0_wall)
            return orig_send_gen(cmd, *a, **kw)

        def run(idx, prompt, delay_s):
            if delay_s:
                orig_sleep(delay_s)
            try:
                out[idx] = [t for t in self.engine.generate_batched(prompt, 8, {}, threading.Event()) if t is not None]
            except Exception as e:
                errs.append((idx, repr(e)))

        t0_wall = time.monotonic()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
            with mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce):
                with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
                    with mock.patch.object(server, "COALESCE_WAIT_MS", 300):
                        t0 = threading.Thread(target=run, args=(0, p0, 0.0))
                        t1 = threading.Thread(target=run, args=(1, p1, 0.02))
                        t2 = threading.Thread(target=run, args=(2, p2, 0.02))
                        t0.start()
                        t1.start()
                        t2.start()
                        t0.join(30)
                        t1.join(30)
                        t2.join(30)
        self.assertEqual(errs, [])
        self.assertEqual(len(out), 3)
        self.assertTrue(skip_waits and skip_waits[0] is True, f"leader must pass skip_wait=True; got {skip_waits}")
        self.assertEqual(leader_sleeps, [], f"_coalesce must not sleep again when skip_wait=True; slept {leader_sleeps}")
        self.assertTrue(bgen_delays and bgen_delays[0] < 0.15,
                        f"leader must send BGEN immediately upon waking (~20ms), not after 300ms; got {bgen_delays}")

    def test_cold_cache_unconfirmed_follower_recoalesces_waiting_siblings(self):
        self._start_sp(slots=4)
        shared = [(i % 200) + 10 for i in range(19000)]
        prompts = [shared + [((i + 1 + s * 31) % 200) + 10 for i in range(1000)] for s in range(4)]

        c0, c1, c2, c3 = [threading.Event() for _ in range(4)]
        bco_sent = []

        def fake_send_bco(slot, prompt, payload_bytes=None):
            bco_sent.append((slot, len(prompt)))

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}), \
             mock.patch.object(self.engine, "_send_bco", side_effect=fake_send_bco):
            now = time.monotonic()
            # Leader occupies slot 0; followers 1..3 wait in wait_lens.
            with self.engine.slot_cv:
                self.engine._claim_slot(0)
                self.engine.active_decode_slots.add(0)
                self.engine.arrivals.extend([now] * 4)
                self.engine.wait_lens.append([len(prompts[1]), now, True, prompts[1], c1])
                self.engine.wait_lens.append([len(prompts[2]), now, True, prompts[2], c2])
                self.engine.wait_lens.append([len(prompts[3]), now, True, prompts[3], c3])
            # Cold-cache leader coalesces followers 1..3 into preslots 1, 2, 3.
            self.assertEqual(self.engine._coalesce(c0, prompts[0], skip_wait=True), 3)
            s1, s2, s3 = c1._strata_preslot, c2._strata_preslot, c3._strata_preslot
            self.assertEqual(len({s1, s2, s3}), 3)
            self.assertEqual(self.engine.slot_co_ok, set())

            # Engine skipped BCO (lead_resumed == 0 -> no BCOK emitted!).
            # Follower 1 takes ctl (leaves wait_lens), sees s1 NOT in slot_co_ok, and re-coalesces followers 2 & 3!
            bco_sent.clear()
            with self.engine.slot_cv:
                self.engine.wait_lens = [e for e in self.engine.wait_lens if e[4] is not c1]
            self.assertNotIn(s1, self.engine.slot_co_ok)
            re_picked = self.engine._coalesce(c1, prompts[1], skip_wait=True)
            self.assertEqual(re_picked, 2)
            self.assertEqual({s for s, _ in bco_sent}, {s2, s3})
            self.assertEqual(len(self.engine.active_decode_slots), 4)

            # Now simulate BCOK confirming s2 and s3: subsequent _coalesce() must NOT re-BCO confirmed slots!
            bco_sent.clear()
            with self.engine.slot_cv:
                self.engine.slot_co_ok.add(s2)
                self.engine.slot_co_ok.add(s3)
            self.assertEqual(self.engine._coalesce(c1, prompts[1], skip_wait=True), 0)
            self.assertEqual(bco_sent, [])

            # Clean up all slots cleanly.
            for c in (c1, c2, c3):
                self.engine._release_preslot(c)
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = False
                self.engine.slot_claims.discard(0)
                self.engine.active_decode_slots.discard(0)
            self.assertEqual(self.engine.slot_co_ok, set())
            self.assertEqual(self.engine.slot_claims, set())
            self.assertEqual(self.engine.active_decode_slots, set())

    def test_tokenizing_reqs_burst_captures_all_followers_with_zero_coalesce_wait(self):
        self._start_sp(slots=4, more=("--bintok",))
        shared = [65 + (i % 26) for i in range(19000)]
        prompts = [shared + [65 + ((i + 1 + s * 5) % 26) for i in range(200)] for s in range(4)]
        cancels = [threading.Event() for _ in range(4)]
        out, errs = {}, []
        bco_batches = []
        orig_coalesce = self.engine._coalesce

        def spy_coalesce(cancel, lead_prompt, skip_wait=False):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)
            bco_batches.append(n)
            return n

        # All 4 HTTP requests arrive together and register in-flight tokenization before thread 0 enters generate_batched.
        for c in cancels:
            self.engine.begin_tokenizing(c)
        self.assertEqual(self.engine._tokenizing_reqs, 4)

        def run(idx, tok_delay_s):
            try:
                if tok_delay_s:
                    time.sleep(tok_delay_s)
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 8, {}, cancels[idx]) if t is not None]
            except Exception as e:
                errs.append((idx, repr(e)))
            finally:
                self.engine.end_tokenizing(cancels[idx])

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
            with mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce):
                with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    threads = [
                        threading.Thread(target=run, args=(0, 0.0)),
                        threading.Thread(target=run, args=(1, 0.015)),
                        threading.Thread(target=run, args=(2, 0.030)),
                        threading.Thread(target=run, args=(3, 0.045)),
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        lines = self.log.read_text().splitlines()
        self.assertFalse(any(l.startswith("GEN ") for l in lines), f"leader must not take solo GEN during burst; log={lines}")
        self.assertTrue(bco_batches and bco_batches[0] == 3, f"leader must capture all 3 followers in ONE BCO batch; got {bco_batches}")
        # Verify the first 3 BCO commands preceded the first BGEN command in engine stdin log.
        first_bgen = next(i for i, l in enumerate(lines) if l.startswith("BGEN "))
        bcos_before = [l for l in lines[:first_bgen] if l.startswith("BCO ")]
        self.assertEqual(len(bcos_before), 3, f"expected 3 BCOs before first BGEN; log={lines[:10]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_tokenizing_reqs_single_stream_zero_wait_solo_gen(self):
        self._start_sp(slots=4, more=("--bintok",))
        p = [65 + (i % 26) for i in range(1500)]
        cancel = threading.Event()
        coalesce_calls = []
        send_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(*a, **kw):
            send_delays.append(time.monotonic() - t0)
            return orig_send_gen(*a, **kw)

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
            with self.engine.track_tokenizing(cancel):
                self.assertEqual(self.engine._tokenizing_reqs, 1)
                t0 = time.monotonic()
                with mock.patch.object(self.engine, "_coalesce", side_effect=lambda *a, **kw: (coalesce_calls.append(1), 0)[1]):
                    with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
                        with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                            out = [t for t in self.engine.generate_batched(p, 4, {}, cancel) if t is not None]
        self.assertTrue(len(out) > 0)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertEqual(coalesce_calls, [], "lone single-stream request must bypass _coalesce and take solo GEN")
        self.assertTrue(send_delays and send_delays[0] < 0.05, f"expected 0-wait solo GEN, delayed {send_delays}")
        lines = self.log.read_text().splitlines()
        self.assertTrue(any(l.startswith("GEN ") for l in lines), f"expected solo GEN; log={lines}")

    def test_tokenizing_reqs_error_and_leader_cancel_wake_immediately(self):
        self._start_sp(slots=4, more=("--bintok",))
        p = [65 + (i % 26) for i in range(1500)]
        sib_cancel = threading.Event()
        lead_cancel = threading.Event()
        bgen_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(cmd, *a, **kw):
            if cmd == "BGEN":
                bgen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        def failing_sibling():
            try:
                with self.engine.track_tokenizing(sib_cancel):
                    time.sleep(0.015)
                    raise ValueError("bad request during prepare")
            except ValueError:
                pass

        t_sib = threading.Thread(target=failing_sibling)
        t_sib.start()
        # Wait briefly until sibling registered in _tokenizing_reqs.
        deadline = time.monotonic() + 2.0
        while self.engine._tokenizing_reqs == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(self.engine._tokenizing_reqs, 1)

        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
            with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
                with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    out = [t for t in self.engine.generate_batched(p, 4, {}, lead_cancel) if t is not None]
        t_sib.join(5)
        self.assertTrue(len(out) > 0)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(bgen_delays and bgen_delays[0] < 0.08,
                        f"sibling error must wake leader immediately (not hit 150ms cap); got {bgen_delays}")

        # Leader canceled while waiting in _coalesce() for a sibling's _tokenizing_reqs exits without sending BGEN.
        sent_before = len(self.log.read_text().splitlines())
        slow_sib = threading.Event()
        self.engine.begin_tokenizing(slow_sib)
        lead_cancel2 = threading.Event()

        def cancel_leader():
            time.sleep(0.015)
            lead_cancel2.set()
            with self.engine.slot_cv:
                self.engine.slot_cv.notify_all()

        t_c = threading.Thread(target=cancel_leader)
        t_c.start()
        try:
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    out2 = [t for t in self.engine.generate_batched(p, 4, {}, lead_cancel2) if t is not None]
        finally:
            t_c.join(5)
            self.engine.end_tokenizing(slow_sib)
        self.assertEqual(out2, [])
        sent_after = len(self.log.read_text().splitlines())
        self.assertEqual(sent_after, sent_before, "canceled leader in _coalesce must send nothing to engine")
        self.assertTrue(self.engine.ctl.acquire(blocking=False))
        self.engine.ctl.release()
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())

    def test_tokenizing_prefix_sig_skips_150ms_wait_for_independent_long_prompts(self):
        self._start_sp(slots=4, more=("--bintok",))
        # 4 independent 64K prompts with distinct 4 KiB prefix_sig and est_tokens=64000 (> COALESCE_TOKENS // 2).
        # Leader finishes tokenizing while 3 siblings are still tokenizing: leader MUST skip the
        # 150 ms _tokenizing_reqs wait immediately (< 20 ms) instead of blocking!
        lead_prompt = [65 + (i % 26) for i in range(4500)]
        cancels = [threading.Event() for _ in range(4)]
        sigs = [hash(f"indep-doc-{idx}-" + ("x" * 4096)) for idx in range(4)]
        for idx, c in enumerate(cancels):
            self.engine.begin_tokenizing(c, prefix_sig=sigs[idx], est_tokens=64000)
        self.assertEqual(self.engine._tokenizing_reqs, 4)

        bgen_delays = []
        orig_send_gen = self.engine._send_gen

        def spy_send_gen(cmd, *a, **kw):
            if cmd == "BGEN":
                bgen_delays.append(time.monotonic() - t0)
            return orig_send_gen(cmd, *a, **kw)

        try:
            t0 = time.monotonic()
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                with mock.patch.object(self.engine, "_send_gen", side_effect=spy_send_gen):
                    with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                        out = [t for t in self.engine.generate_batched(lead_prompt, 4, {}, cancels[0]) if t is not None]
        finally:
            for c in cancels:
                self.engine.end_tokenizing(c)

        self.assertTrue(len(out) > 0)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(bgen_delays, "expected leader BGEN")
        self.assertLess(
            bgen_delays[0], 0.020,
            f"independent 64K burst with distinct prefix_sig must skip 150 ms wait (< 20 ms); delayed {bgen_delays[0]*1000:.1f} ms",
        )
        # Also verify direct _coalesce() returns 0 in < 20 ms while 3 distinct long siblings remain tokenizing.
        sib_cancels = [threading.Event() for _ in range(3)]
        lead_c = threading.Event()
        lead_c._strata_prefix_sig = hash("lead-unique-" + ("a" * 4096))
        for idx, sc in enumerate(sib_cancels):
            self.engine.begin_tokenizing(sc, prefix_sig=hash(f"other-unique-{idx}-" + ("b" * 4096)), est_tokens=64000)
        try:
            t_co = time.monotonic()
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
                with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    picked = self.engine._coalesce(lead_c, lead_prompt, skip_wait=True)
            dt_co = time.monotonic() - t_co
        finally:
            for sc in sib_cancels:
                self.engine.end_tokenizing(sc)
        self.assertEqual(picked, 0)
        self.assertLess(dt_co, 0.020, f"_coalesce() must skip 150 ms wait for distinct long prompts; took {dt_co*1000:.1f} ms")

    def test_tokenizing_prefix_sig_waits_and_coalesces_shared_32k_burst(self):
        self._start_sp(slots=4, more=("--bintok",))
        # 4 shared-prefix long prompts (> COALESCE_TOKENS) with identical first 4 KiB prefix_sig and est_tokens=32000.
        # Matching prefix_sig MUST keep the leader waiting for all 3 followers and capture them in ONE BCO batch!
        shared = [65 + (i % 26) for i in range(4000)]
        prompts = [shared + [65 + ((i + 1 + s * 5) % 26) for i in range(500)] for s in range(4)]
        cancels = [threading.Event() for _ in range(4)]
        shared_sig = hash("shared-32k-prefix-" + ("z" * 4096))
        for c in cancels:
            self.engine.begin_tokenizing(c, prefix_sig=shared_sig, est_tokens=32000)
        self.assertEqual(self.engine._tokenizing_reqs, 4)

        out, errs, bco_batches = {}, [], []
        orig_coalesce = self.engine._coalesce

        def spy_coalesce(cancel, lead_prompt, skip_wait=False):
            n = orig_coalesce(cancel, lead_prompt, skip_wait=skip_wait)
            bco_batches.append(n)
            return n

        def run(idx, tok_delay_s):
            try:
                if tok_delay_s:
                    time.sleep(tok_delay_s)
                out[idx] = [t for t in self.engine.generate_batched(prompts[idx], 8, {}, cancels[idx]) if t is not None]
            except Exception as e:
                errs.append((idx, repr(e)))
            finally:
                self.engine.end_tokenizing(cancels[idx])

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "1"}):
            with mock.patch.object(self.engine, "_coalesce", side_effect=spy_coalesce):
                with mock.patch.object(server, "COALESCE_WAIT_MS", 0):
                    threads = [
                        threading.Thread(target=run, args=(0, 0.0)),
                        threading.Thread(target=run, args=(1, 0.020)),
                        threading.Thread(target=run, args=(2, 0.040)),
                        threading.Thread(target=run, args=(3, 0.060)),
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(30)

        self.assertEqual(errs, [])
        self.assertEqual(len(out), 4)
        self.assertEqual(self.engine._tokenizing_reqs, 0)
        self.assertTrue(
            bco_batches and bco_batches[0] == 3,
            f"shared 32K burst with matching prefix_sig must capture all 3 followers in ONE BCO batch; got {bco_batches}",
        )
        lines = self.log.read_text().splitlines()
        first_bgen = next(i for i, l in enumerate(lines) if l.startswith("BGEN "))
        bcos_before = [l for l in lines[:first_bgen] if l.startswith("BCO ")]
        self.assertEqual(len(bcos_before), 3, f"expected 3 BCOs before first BGEN; log={lines[:10]}")
        self.assertEqual(self.engine.slot_claims, set())
        self.assertEqual(self.engine.active_decode_slots, set())


def _make_mini_bpe_tokenizer(raw: bool = False, pre: str = "qwen4"):
    """Build a small real strata_tokenizer.Tokenizer (byte-level BPE + specials) in memory without external packs."""
    import strata_tokenizer as st

    if raw:
        # Gemma4-style raw UTF-8 vocab: ASCII printable + newline + <0x00>..<0xFF> + specials
        tokens = [f"<0x{b:02X}>" for b in range(256)]
        token_types = [6] * 256
        seen = set(tokens)
        for ch in ["\n", st.SPACE] + [chr(c) for c in range(33, 127)]:
            if ch not in seen:
                seen.add(ch)
                tokens.append(ch)
                token_types.append(1)
        merges = []
        for a, b in [("t", "h"), ("th", "e"), ("i", "n"), ("e", "r"), ("r", "o"), ("ro", "w"),
                     (st.SPACE, "t"), (st.SPACE + "t", "h"), (st.SPACE + "th", "e"),
                     (st.SPACE, st.SPACE), (st.SPACE * 2, st.SPACE * 2),
                     ("\n", "\n")]:
            ab = a + b
            if ab not in seen:
                seen.add(ab)
                tokens.append(ab)
                token_types.append(1)
            merges.append(f"{a} {b}")
        for sp, ty in (("<|im_start|>", 3), ("<|im_end|>", 3), ("<|endoftext|>", 3), ("<think>", 4), ("</think>", 4)):
            tokens.append(sp)
            token_types.append(ty)
        return st.Tokenizer(tokens, merges, token_types, pre="gemma4")

    b2u = st.BYTE_TO_UNICODE
    tokens = [b2u[b] for b in range(256)]
    token_types = [1] * 256
    seen = set(tokens)

    def m(s: str) -> str:
        return "".join(b2u[b] for b in s.encode("utf-8"))

    # Realistic multi-byte BPE merges (words, leading-space words, punctuation+newline, CJK bytes)
    pairs = [
        ("t", "h"), ("th", "e"), ("i", "n"), ("e", "r"), ("o", "n"), ("a", "n"),
        ("r", "o"), ("ro", "w"), ("m", "e"), ("me", "t"), ("met", "r"), ("metr", "i"), ("metri", "c"),
        (" ", "t"), (" t", "h"), (" th", "e"), (" ", "s"), (" s", "t"), (" st", "a"), (" sta", "t"),
        (" ", "q"), (" q", "u"), (" qu", "e"), (" que", "r"), (" quer", "y"),
        ("s", "u"), ("su", "p"), ("sup", "er"), ("f", "r"), ("fr", "a"), ("fra", "g"),
        (".", "\n"), ("\n", "\n"), ("\n", "/"), ("/", "/"), (" ", " "), ("  ", "  "),
        ("\t", "\t"), ("\r", "\n"),
    ]
    merges = []
    for a_raw, b_raw in pairs:
        a, b = m(a_raw), m(b_raw)
        ab = a + b
        if ab not in seen:
            seen.add(ab)
            tokens.append(ab)
            token_types.append(1)
        merges.append(f"{a} {b}")
    # Also add a multi-byte UTF-8 CJK merge on raw UTF-8 bytes of "你" and "好"
    for ch in ("你", "好", "世", "界"):
        bs = ch.encode("utf-8")
        u0, u1, u2 = b2u[bs[0]], b2u[bs[1]], b2u[bs[2]]
        if u0 + u1 not in seen:
            seen.add(u0 + u1)
            tokens.append(u0 + u1)
            token_types.append(1)
            merges.append(f"{u0} {u1}")
        if u0 + u1 + u2 not in seen:
            seen.add(u0 + u1 + u2)
            tokens.append(u0 + u1 + u2)
            token_types.append(1)
            merges.append(f"{u0 + u1} {u2}")
    for sp, ty in (("<|im_start|>", 3), ("<|im_end|>", 3), ("<|endoftext|>", 3), ("<think>", 4), ("</think>", 4)):
        tokens.append(sp)
        token_types.append(ty)
    return st.Tokenizer(tokens, merges, token_types, pre=pre)


class SharedPrefixTokCacheTests(unittest.TestCase):
    def _make_service(self, tok, max_context: int = 1 << 20):
        tpl = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
        eng = server.MockEngine(tok, "ok", max_context=max_context)
        return Service(eng, tok, tpl)

    def test_32k_shared_prefix_bit_exact_with_real_bpe_and_fast_path(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        self.assertIsNotNone(svc.prompts)

        # Single-message ~130 KiB shared prefix: PromptEncoder only has <|im_start|> at char 12,
        # so opt-in STRATA_SHARED_PREFIX_TOK_CACHE=1 reuses the ~130 KiB prefix and encodes only the short tail.
        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 37} is ok latency={(i * 13) % 997}.{(i * 7) % 100:02d}ms.\n"
            for i in range(2100)
        )
        self.assertGreater(len(shared), 120_000)

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            prime_msgs = [{"role": "user", "content": shared + "Acknowledge READY."}]
            prime_ids = svc.encode_prompt(prime_msgs, None, {})
            self.assertEqual(prime_ids, tok.encode(svc.render_prompt(prime_msgs, None, {}), parse_special=True))
            self.assertEqual(svc._shared_prefix_tok_hits, 0)

            encoded_lens = []
            orig_encode = tok.encode

            def spy_encode(text, *a, **kw):
                encoded_lens.append(len(text))
                return orig_encode(text, *a, **kw)

            with mock.patch.object(tok, "encode", side_effect=spy_encode):
                for idx in range(4):
                    suffix = f"Unique query {idx}: " + "".join(
                        f"inspect shard {idx * 100 + j} metric={j * 11}\n" for j in range(30)
                    )
                    msgs = [{"role": "user", "content": shared + suffix}]
                    got = svc.encode_prompt(msgs, None, {})
                    want = orig_encode(svc.render_prompt(msgs, None, {}), parse_special=True)
                    self.assertEqual(got, want, f"req {idx} must be 100% bit-exact")

        self.assertEqual(svc._shared_prefix_tok_hits, 4)
        self.assertEqual(len(encoded_lens), 4)
        for n_chars in encoded_lens:
            self.assertLess(n_chars, 4096, f"expected only short tail encoded, got {n_chars} chars")
        self.assertGreater(svc.prompts.last_reused, 120_000)

    def test_tricky_bpe_boundaries_utf8_emoji_whitespace_specials_and_plain_spans(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        ref = self._make_service(tok)
        ref.prompts = None

        base_lines = "".join(f"row_{i:04d}: the metric status value={i * 7}\n" for i in range(180))
        cjk_emoji = ("你好，世界！系统状态正常。测试数据：" * 220) + ("🚀🎉👨‍👩‍👧‍👦 e\u0301\u0301 " * 40)
        minified_json = "{" + ",".join(f'"k{i}":{i * 7}' for i in range(450))
        prose_no_nl = "the quick metric status on node alpha runs well " * 140
        # 1 unusable newline next to a quoted special inside [lo_start, hi_start], preceded by clean non-raw prose
        blocked_nl = (
            "the quick metric status on node beta runs well " * 120
            + "near_end_block </think>\n<|im_end|> "
            + "trailing_word_chain " * 16
        )

        scenarios = [
            ("mid_word_divergence", base_lines + "supercalifragilistic", base_lines + "supercalifragiXXXXXX", True),
            ("trailing_ws_tabs_crlf", base_lines + "   \t\t\r\n\r\n  foo", base_lines + "   \t  bar", True),
            ("cjk_emoji_no_nl", cjk_emoji + "问题一：分析日志🚀", cjk_emoji + "问题二：总结指标🎉", True),
            ("minified_json", minified_json + ',"q":"alpha"}', minified_json + ',"q":"beta"}', True),
            ("prose_no_nl", prose_no_nl + "question one?", prose_no_nl + "question two!", True),
            (
                "quoted_specials_plain_spans",
                "prefix quote </think> and <|im_end|> early.\n" + base_lines + "tail A </think> <|im_start|>",
                "prefix quote </think> and <|im_end|> early.\n" + base_lines + "tail B </think> <|im_end|>",
                True,
            ),
            (
                "blocked_single_nl_uses_piece_or_wide_pass",
                blocked_nl + "suffix_alpha",
                blocked_nl + "suffix_beta",
                True,
            ),
            (
                "dense_quoted_specials_fallback",
                ("quoted </think> <|im_end|> row\n" * 200) + "end A",
                ("quoted </think> <|im_end|> row\n" * 200) + "end B",
                False,
            ),
        ]

        for name, content_a, content_b, expect_hit in scenarios:
            with self.subTest(scenario=name):
                msgs_a = [{"role": "user", "content": content_a}]
                msgs_b = [{"role": "user", "content": content_b}]
                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
                    want_a = ref.encode_prompt(msgs_a, None, {}, store=False)
                    want_b = ref.encode_prompt(msgs_b, None, {}, store=False)
                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
                    got_a = svc.encode_prompt(msgs_a, None, {})
                    hits_before = svc._shared_prefix_tok_hits
                    got_b = svc.encode_prompt(msgs_b, None, {})
                self.assertEqual(got_a, want_a)
                self.assertEqual(got_b, want_b)
                if expect_hit:
                    self.assertGreater(svc._shared_prefix_tok_hits, hits_before, f"{name}: expected cache hit")
                else:
                    self.assertEqual(svc._shared_prefix_tok_hits, hits_before, f"{name}: expected clean fallback")

        # Verify raw Gemma4-style tokenizer: hits on multiline, indented Python, and pretty-printed JSON;
        # falls back cleanly on single-line text without newlines.
        raw_tok = _make_mini_bpe_tokenizer(raw=True)
        raw_svc = self._make_service(raw_tok)
        raw_ref = self._make_service(raw_tok)
        raw_ref.prompts = None
        indented_py = "def module_root():\n" + "".join(
            f"    def helper_{i:03d}(x):\n        return x + {i * 3}\n" for i in range(140)
        )
        pretty_json = "{\n" + "".join(
            f'  "item_{i:03d}": {{\n    "val": {i * 7},\n    "ok": true\n  }},\n' for i in range(120)
        )
        for name, content_a, content_b, expect_hit in (
            ("raw_multiline", base_lines + "alpha", base_lines + "beta", True),
            ("raw_indented_python", indented_py + "    return 1\n", indented_py + "    return 2\n", True),
            ("raw_pretty_json", pretty_json + '  "end": 1\n}', pretty_json + '  "end": 2\n}', True),
            ("raw_singleline_fallback", prose_no_nl + "alpha", prose_no_nl + "beta", False),
        ):
            with self.subTest(scenario=name):
                msgs_a = [{"role": "user", "content": content_a}]
                msgs_b = [{"role": "user", "content": content_b}]
                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
                    want_b = raw_ref.encode_prompt(msgs_b, None, {}, store=False)
                with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
                    raw_svc.encode_prompt(msgs_a, None, {})
                    hits_before = raw_svc._shared_prefix_tok_hits
                    got_b = raw_svc.encode_prompt(msgs_b, None, {})
                self.assertEqual(got_b, want_b)
                if expect_hit:
                    self.assertGreater(raw_svc._shared_prefix_tok_hits, hits_before, f"{name}: expected cache hit")
                else:
                    self.assertEqual(raw_svc._shared_prefix_tok_hits, hits_before, f"{name}: expected clean fallback")

    def test_deepseek_v3_and_inkling2_pretokenizers_and_newline_slash_edge(self):
        # 1) Multi-pass DEEPSEEK3_SEQUENCE (`deepseek-v3`): digits + CJK + ASCII punctuation + code.
        ds_tok = _make_mini_bpe_tokenizer(pre="deepseek-v3")
        ds_svc = self._make_service(ds_tok)
        ds_ref = self._make_service(ds_tok)
        ds_ref.prompts = None
        ds_shared = "".join(
            f"节点{i:04d}: metric={i * 123 + 7}, path=/srv/node_{i % 19}/log_{i}.txt, status=ok!\n"
            for i in range(120)
        )
        ds_m1 = [{"role": "user", "content": ds_shared + "查询一：输出摘要 123456"}]
        ds_m2 = [{"role": "user", "content": ds_shared + "查询二：输出详情 987654"}]
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
            want_ds = ds_ref.encode_prompt(ds_m2, None, {}, store=False)
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            ds_svc.encode_prompt(ds_m1, None, {})
            hits_before = ds_svc._shared_prefix_tok_hits
            got_ds = ds_svc.encode_prompt(ds_m2, None, {})
        self.assertEqual(got_ds, want_ds)
        self.assertGreater(ds_svc._shared_prefix_tok_hits, hits_before)

        # 2) GPT4O_PATTERN (`inkling2`), including `\n/` comments & paths where `[\r\n/]*` can cross `\n` into `/`.
        ink_tok = _make_mini_bpe_tokenizer(pre="inkling2")
        with tempfile.TemporaryDirectory() as td:
            ink_tpl_path = Path(td) / "inkling.jinja"
            ink_tpl_path.write_text(
                "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor -%}"
                "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif -%}",
                encoding="utf-8",
            )
            ink_tpl = ChatTemplate(ink_tpl_path)
            ink_svc = Service(server.MockEngine(ink_tok, "ok", max_context=1 << 20), ink_tok, ink_tpl)
            ink_ref = Service(server.MockEngine(ink_tok, "ok", max_context=1 << 20), ink_tok, ink_tpl)
            ink_ref.prompts = None
            ink_shared = "".join(
                f"row_{i:04d}: it's checked.\n// comment line {i} /usr/local/bin/item_{i}\n"
                for i in range(130)
            )
            # Also verify `\n/` is explicitly rejected by `_is_safe_tok_split_boundary` for non-raw tokenizers.
            nl_slash_idx = ink_shared.index("\n/") + 1
            self.assertFalse(server._is_safe_tok_split_boundary(ink_shared, nl_slash_idx, False))
            ink_m1 = [{"role": "user", "content": ink_shared + "/tail/alpha\nquestion A"}]
            ink_m2 = [{"role": "user", "content": ink_shared + "/tail/beta\nquestion B"}]
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
                want_ink = ink_ref.encode_prompt(ink_m2, None, {}, store=False)
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
                ink_svc.encode_prompt(ink_m1, None, {})
                hits_before = ink_svc._shared_prefix_tok_hits
                got_ink = ink_svc.encode_prompt(ink_m2, None, {})
            self.assertEqual(got_ink, want_ink)
            self.assertGreater(ink_svc._shared_prefix_tok_hits, hits_before)

    def test_generic_tokenizer_without_token_bytes_and_bos_fallback(self):
        # 1) Generic decode() path (ByteTokenizer has no `token_bytes`; disable `prompts` to exercise direct path).
        btok = ByteTokenizer()
        svc = self._make_service(btok)
        svc.prompts = None
        shared = "".join(f"line_{i:04d}: 你好 🚀 metric={i}\n" for i in range(260))
        m1 = [{"role": "user", "content": shared + "suffix one"}]
        m2 = [{"role": "user", "content": shared + "suffix two"}]
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            svc.encode_prompt(m1, None, {})
            got = svc.encode_prompt(m2, None, {})
        want = btok.encode(svc.render_prompt(m2, None, {}), parse_special=True)
        self.assertEqual(got, want)
        self.assertEqual(svc._shared_prefix_tok_hits, 1)

        # 2) BOS-prepending tokenizer: anchor mismatch must fall back cleanly to full encode on the first attempt.
        class BosTokenizer:
            SPECIALS = ByteTokenizer.SPECIALS

            def __init__(self):
                self._inner = ByteTokenizer()
                self.calls = []

            def encode(self, text, parse_special=False, plain=()):
                self.calls.append(len(text))
                return [999] + self._inner.encode(text, parse_special=parse_special, plain=plain)

            def decode(self, ids, errors="replace"):
                body = ids[1:] if ids and ids[0] == 999 else ids
                return self._inner.decode(body, errors=errors)

        bos_tok = BosTokenizer()
        bos_svc = self._make_service(bos_tok)
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            bos_svc.encode_prompt(m1, None, {})
            bos_tok.calls.clear()
            got_bos = bos_svc.encode_prompt(m2, None, {})
        want_bos = [999] + btok.encode(bos_svc.render_prompt(m2, None, {}), parse_special=True)
        self.assertEqual(got_bos, want_bos)
        self.assertEqual(bos_svc._shared_prefix_tok_hits, 0)
        # At most 1 rejected tail encode + 1 full fallback encode (never 16x tail retries).
        self.assertLessEqual(len(bos_tok.calls), 2, f"unexpected retry storm: {bos_tok.calls}")

        # 3) Shared-prefix cache hits stay bit-exact and forget_prompt removes cached entries.
        bpe_tok = _make_mini_bpe_tokenizer()
        bpe_svc = self._make_service(bpe_tok)
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            d1 = bpe_svc.encode_prompt(m1, None, {})
            d2 = bpe_svc.encode_prompt(m2, None, {})
        self.assertEqual(d1, bpe_tok.encode(bpe_svc.render_prompt(m1, None, {}), parse_special=True))
        self.assertEqual(d2, bpe_tok.encode(bpe_svc.render_prompt(m2, None, {}), parse_special=True))
        self.assertEqual(bpe_svc._shared_prefix_tok_hits, 1)
        bpe_svc.forget_prompt(d2)
        self.assertFalse(any(e.ids == d2 for e in bpe_svc._shared_prefix_tok_cache.values()))

    def test_opt_in_env_var_defaults_off_and_toggles_cache(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        shared = "".join(f"row_{i:04d}: the metric status ok\n" for i in range(200))
        m1 = [{"role": "user", "content": shared + "one"}]
        m2 = [{"role": "user", "content": shared + "two"}]

        # Unset MUST default to OFF (False) and preserve baseline tokenization path.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHARED_PREFIX_TOK_CACHE", None)
            self.assertFalse(server._shared_prefix_tok_cache_enabled())
            id1 = svc.encode_prompt(m1, None, {})
            id2 = svc.encode_prompt(m2, None, {})
            self.assertEqual(len(svc._shared_prefix_tok_cache), 0)
            self.assertEqual(svc._shared_prefix_tok_hits, 0)
            self.assertEqual(id1, tok.encode(svc.render_prompt(m1, None, {}), parse_special=True))
            self.assertEqual(id2, tok.encode(svc.render_prompt(m2, None, {}), parse_special=True))

        for off_val in ("", "0", "false", "OFF", "no"):
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": off_val}):
                self.assertFalse(server._shared_prefix_tok_cache_enabled())
        for on_val in ("1", "true", "TRUE", "yes", "on", "ON"):
            with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": on_val}):
                self.assertTrue(server._shared_prefix_tok_cache_enabled())

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "0"}):
            id1 = svc.encode_prompt(m1, None, {})
            id2 = svc.encode_prompt(m2, None, {})
            self.assertEqual(len(svc._shared_prefix_tok_cache), 0)
            self.assertEqual(svc._shared_prefix_tok_hits, 0)
            self.assertEqual(id1, tok.encode(svc.render_prompt(m1, None, {}), parse_special=True))
            self.assertEqual(id2, tok.encode(svc.render_prompt(m2, None, {}), parse_special=True))

    def test_bounded_lru_memory_cap_forget_store_false_and_clear(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            for idx in range(12):
                body = f"doc_{idx:02d}:\n" + (f"the metric row {idx} status ok\n" * 200)
                svc.encode_prompt([{"role": "user", "content": body}], None, {})
            self.assertLessEqual(len(svc._shared_prefix_tok_cache), server._PREFIX_TOK_CACHE_MAX_ENTRIES)
            self.assertLessEqual(svc._shared_prefix_tok_bytes, server._PREFIX_TOK_CACHE_MAX_BYTES)

            # store=False must reuse without inserting a new entry.
            shared = "doc_11:\n" + ("the metric row 11 status ok\n" * 200)
            keys_before = list(svc._shared_prefix_tok_cache.keys())
            got = svc.encode_prompt([{"role": "user", "content": shared + "temp_count"}], None, {}, store=False)
            self.assertEqual(set(svc._shared_prefix_tok_cache.keys()), set(keys_before))
            # Mutating returned ids must not corrupt cached entries.
            got.append(123456)

            # forget_prompt removes refused prompt from _shared_prefix_tok_cache.
            refused_msgs = [{"role": "user", "content": shared + "refused_prompt"}]
            refused_ids = svc.encode_prompt(refused_msgs, None, {}, store=True)
            self.assertTrue(any(e.ids == refused_ids for e in svc._shared_prefix_tok_cache.values()))
            svc.forget_prompt(refused_ids)
            self.assertFalse(any(e.ids == refused_ids for e in svc._shared_prefix_tok_cache.values()))

            # _read_tokenizer clears the cache completely.
            svc._read_tokenizer(tok)
            self.assertEqual(len(svc._shared_prefix_tok_cache), 0)
            self.assertEqual(svc._shared_prefix_tok_bytes, 0)

    def test_byte_budget_prevents_sibling_eviction_churn(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        shared = "".join(f"row_{i:04d}: the metric status ok value={i * 5}\n" for i in range(600))
        base_msgs = [{"role": "user", "content": shared + "base_tail"}]
        base_prompt = svc.render_prompt(base_msgs, None, {})
        base_bytes = sys.getsizeof(base_prompt)

        # Tight byte cap that fits 2 prompts (base + 1 sibling), not 3: near-duplicate siblings must NOT
        # evict the already-indexed base entry when inserting them would overflow the byte budget.
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}), \
             mock.patch.object(server, "_PREFIX_TOK_CACHE_MAX_BYTES", int(base_bytes * 2.3)):
            svc.encode_prompt(base_msgs, None, {})
            self.assertEqual(len(svc._shared_prefix_tok_cache), 1)
            base_key, base_entry = next(iter(svc._shared_prefix_tok_cache.items()))
            for idx in range(5):
                msgs = [{"role": "user", "content": shared + f"sibling_tail_{idx}"}]
                got = svc.encode_prompt(msgs, None, {})
                want = tok.encode(svc.render_prompt(msgs, None, {}), parse_special=True)
                self.assertEqual(got, want)
            self.assertIn(base_key, svc._shared_prefix_tok_cache)
            self.assertIsNotNone(base_entry.cum_bytes)
            self.assertLessEqual(svc._shared_prefix_tok_bytes, server._PREFIX_TOK_CACHE_MAX_BYTES)
            self.assertEqual(svc._shared_prefix_tok_hits, 5)

            # A distinct prompt still inserts normally and enforces the byte budget.
            other_body = "distinct_doc:\n" + ("different telemetry row ok\n" * 800)
            svc.encode_prompt([{"role": "user", "content": other_body}], None, {})
            self.assertLessEqual(svc._shared_prefix_tok_bytes, server._PREFIX_TOK_CACHE_MAX_BYTES)

    def test_concurrent_4_threads_32k_shared_prefix_lock_safety_and_update_tokenizing(self):
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)

        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 29} is ok value={i * 19}\n"
            for i in range(1500)
        )
        prime_msgs = [{"role": "user", "content": shared + "READY"}]
        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            svc.encode_prompt(prime_msgs, None, {})

            # Guard lock ordering: current thread MUST NEVER hold _prompt_cache_lock inside tok.encode() or update_tokenizing().
            class TrackingLock:
                def __init__(self):
                    self._lock = threading.Lock()
                    self.owner = None

                def __enter__(self):
                    self._lock.acquire()
                    self.owner = threading.get_ident()
                    return self

                def __exit__(self, *exc):
                    self.owner = None
                    self._lock.release()
                    return False

            tlock = TrackingLock()
            svc._prompt_cache_lock = tlock
            lock_violations = []
            slot_cv = threading.Condition()
            updates = []

            def fake_update_tokenizing(cancel, prefix_sig=None, est_tokens=None):
                if tlock.owner == threading.get_ident():
                    lock_violations.append("update_tokenizing held _prompt_cache_lock")
                with slot_cv:
                    updates.append((cancel, prefix_sig, est_tokens))
                    slot_cv.notify_all()

            svc.engine.update_tokenizing = fake_update_tokenizing
            orig_encode = tok.encode

            def checked_encode(text, *a, **kw):
                if tlock.owner == threading.get_ident():
                    lock_violations.append("tok.encode held _prompt_cache_lock")
                return orig_encode(text, *a, **kw)

            suffixes = [f"Worker {w}: " + "".join(f"query {w}_{j}\n" for j in range(25)) for w in range(4)]
            expected = [
                orig_encode(svc.render_prompt([{"role": "user", "content": shared + s}], None, {}), parse_special=True)
                for s in suffixes
            ]
            barrier = threading.Barrier(4)
            results = {}
            errors = []
            cancels = [threading.Event() for _ in range(4)]

            def worker(idx: int):
                try:
                    barrier.wait(timeout=5)
                    msgs = [{"role": "user", "content": shared + suffixes[idx]}]
                    results[idx] = svc.encode_prompt(msgs, None, {}, cancel=cancels[idx])
                except Exception as e:
                    errors.append((idx, repr(e)))

            with mock.patch.object(tok, "encode", side_effect=checked_encode):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(lock_violations, [])
        self.assertEqual(len(results), 4)
        for i in range(4):
            self.assertEqual(results[i], expected[i], f"thread {i} ids mismatch")
            self.assertIsNotNone(getattr(cancels[i], "_strata_prefix_sig", None))
        # All 4 concurrent shared-prefix requests report identical prefix_sig to update_tokenizing().
        sigs = {sig for _, sig, _ in updates}
        self.assertEqual(len(updates), 4)
        self.assertEqual(len(sigs), 1)
        self.assertGreaterEqual(svc._shared_prefix_tok_hits, 4)

    def test_cold_start_4_thread_singleflight_and_error_cancel_safety(self):
        # Part A: Cold-start 4-thread burst with ZERO priming — only the leader encodes the full prompt;
        # all 3 followers wait on single-flight and hit _shared_prefix_tok_cache with 100% bit-exact IDs.
        tok = _make_mini_bpe_tokenizer()
        svc = self._make_service(tok)
        shared = "".join(
            f"row_{i:04d}: the metric status on node_{i % 37} is ok latency={(i * 13) % 997}.{(i * 7) % 100:02d}ms.\n"
            for i in range(2100)
        )
        suffixes = [f"Cold worker {w}: " + "".join(f"item {w}_{j}\n" for j in range(20)) for w in range(4)]
        orig_encode = tok.encode
        orig_encode_marked = tok.encode_marked
        expected = [
            orig_encode(svc.render_prompt([{"role": "user", "content": shared + s}], None, {}), parse_special=True)
            for s in suffixes
        ]

        full_calls = []
        tail_calls = []
        calls_lock = threading.Lock()

        def spy_encode_marked(text, *a, **kw):
            if len(text) > 100_000:
                time.sleep(0.03)
                with calls_lock:
                    full_calls.append(len(text))
            return orig_encode_marked(text, *a, **kw)

        def spy_encode(text, *a, **kw):
            with calls_lock:
                if len(text) > 100_000:
                    full_calls.append(len(text))
                else:
                    tail_calls.append(len(text))
            return orig_encode(text, *a, **kw)

        barrier = threading.Barrier(4)
        results, errors = {}, []

        def cold_worker(idx: int):
            try:
                barrier.wait(timeout=5)
                results[idx] = svc.encode_prompt([{"role": "user", "content": shared + suffixes[idx]}], None, {})
            except Exception as e:
                errors.append((idx, repr(e)))

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            with mock.patch.object(tok, "encode_marked", side_effect=spy_encode_marked), \
                 mock.patch.object(tok, "encode", side_effect=spy_encode):
                threads = [threading.Thread(target=cold_worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        for i in range(4):
            self.assertEqual(results[i], expected[i], f"cold thread {i} ids mismatch")
        self.assertEqual(len(full_calls), 1, f"expected exactly 1 full encode by leader, got {full_calls}")
        self.assertGreaterEqual(svc._shared_prefix_tok_hits, 3)
        self.assertEqual(len(tail_calls), 3)
        self.assertTrue(all(n < 4096 for n in tail_calls), f"unexpected long tails: {tail_calls}")
        self.assertEqual(svc._shared_prefix_inflight, {})

        # Part B: Leader exception wakes all waiting followers cleanly with zero deadlock.
        svc_err = self._make_service(tok)
        leader_entered = threading.Event()
        fail_once = {"flag": True}

        def failing_leader_marked(text, *a, **kw):
            if len(text) > 100_000 and fail_once["flag"]:
                fail_once["flag"] = False
                leader_entered.set()
                time.sleep(0.03)
                raise RuntimeError("simulated leader failure")
            return orig_encode_marked(text, *a, **kw)

        err_out = {}
        err_excs = {}

        def run_err(idx: int):
            if idx > 0:
                leader_entered.wait(timeout=5)
            try:
                err_out[idx] = svc_err.encode_prompt([{"role": "user", "content": shared + suffixes[idx]}], None, {})
            except Exception as e:
                err_excs[idx] = e

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            with mock.patch.object(tok, "encode_marked", side_effect=failing_leader_marked):
                ts = [threading.Thread(target=run_err, args=(i,)) for i in range(3)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=15)

        self.assertEqual(len(err_excs), 1)
        self.assertIsInstance(next(iter(err_excs.values())), RuntimeError)
        self.assertEqual(len(err_out), 2)
        for idx, got in err_out.items():
            self.assertEqual(got, expected[idx])
        self.assertEqual(svc_err._shared_prefix_inflight, {})

        # Part C: Follower cancel raises ClientGone promptly without deadlocking while leader is blocked.
        svc_can = self._make_service(tok)
        leader_started = threading.Event()
        release_leader = threading.Event()

        def blocking_leader_marked(text, *a, **kw):
            if len(text) > 100_000:
                leader_started.set()
                release_leader.wait(timeout=5)
            return orig_encode_marked(text, *a, **kw)

        leader_res = {}
        follower_exc = []
        follower_dt = []
        follower_cancel = threading.Event()

        def run_leader():
            leader_res[0] = svc_can.encode_prompt([{"role": "user", "content": shared + suffixes[0]}], None, {})

        def run_follower():
            leader_started.wait(timeout=5)
            t0 = time.monotonic()
            try:
                svc_can.encode_prompt(
                    [{"role": "user", "content": shared + suffixes[1]}], None, {}, cancel=follower_cancel
                )
            except Exception as e:
                follower_exc.append(e)
            finally:
                follower_dt.append(time.monotonic() - t0)

        with mock.patch.dict(os.environ, {"STRATA_SHARED_PREFIX_TOK_CACHE": "1"}):
            with mock.patch.object(tok, "encode_marked", side_effect=blocking_leader_marked):
                tl = threading.Thread(target=run_leader)
                tf = threading.Thread(target=run_follower)
                tl.start()
                tf.start()
                self.assertTrue(leader_started.wait(timeout=5))
                time.sleep(0.03)
                follower_cancel.set()
                tf.join(timeout=5)
                release_leader.set()
                tl.join(timeout=15)

        self.assertEqual(len(follower_exc), 1)
        self.assertIsInstance(follower_exc[0], server.ClientGone)
        self.assertLess(follower_dt[0], 0.25, f"canceled follower waited too long: {follower_dt[0]:.3f}s")
        self.assertEqual(leader_res.get(0), expected[0])
        self.assertEqual(svc_can._shared_prefix_inflight, {})


if __name__ == "__main__":
    unittest.main()
