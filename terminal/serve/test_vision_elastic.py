"""The elastic image encoder (the vision section's "elastic": true with "vram_elastic"): the first picture makes the
expert cache keep the encoder's VRAM free and then starts it, later pictures use it as it is, an idle encoder stops and
the cache takes its VRAM back, a POST /v1/vram reserve stacks on the encoder's share, and the engine's load never starts
it on its own."""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ClientGone, EngineDied, ModelBusy, QueueWaitExpired, Service, Vision
from serve.test_vram import VramEngine

ROOT = Path(__file__).resolve().parents[1]
IMAGE = {"type": "image", "source": "x.png"}


class ElasticVision:
    """An encoder process stand-in: starts, stops, and turns every picture into three image tokens."""
    def __init__(self, d, elastic=True):
        self.elastic, self.elastic_mib, self.elastic_idle_s = elastic, 2048, 60.0
        self.up, self.starts, self.unloads = False, 0, 0
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")

    def alive(self):
        return self.up

    def restart(self):
        self.up, self.starts = True, self.starts + 1

    def unload(self):
        self.up, self.unloads = False, self.unloads + 1

    def encode(self, source):
        assert self.up, "a picture reached an encoder that was not started"
        return self.rows, 3


class Elastic(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp()
        self.tok = ByteTokenizer()
        self.engine = VramEngine(self.tok)
        self.engine.loaded = True
        self.vision = ElasticVision(d)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.svc.free_vram_mib = lambda: None               # (not this PC's card)
        self.addCleanup(self.drop_embeddings)

    def drop_embeddings(self):
        path = getattr(getattr(self.svc, "embeddings", None), "path", None)
        if path is not None:
            path.unlink(missing_ok=True)

    def picture(self):
        self.svc.prepare([{"role": "user", "content": [{"type": "text", "text": "what is it"}, IMAGE]}], None, {})

    def test_the_first_picture_makes_room_then_starts_the_encoder(self):
        self.picture()
        self.assertEqual(self.engine.calls, [2048])         # the cache keeps the encoder's share free first
        self.assertEqual(self.vision.starts, 1)
        self.assertTrue(self.svc.vision_held)
        self.picture()                                      # the next one uses the running encoder
        self.assertEqual(self.engine.calls, [2048])
        self.assertEqual(self.vision.starts, 1)

    def test_an_idle_encoder_stops_and_the_cache_grows_back_whole(self):
        self.picture()
        self.assertEqual(self.svc._vision_idle_down(), "busy")             # a picture came just now
        self.svc.last_image_at = time.time() - 61
        with self.svc.fifo:                                                # a request holds the turn
            self.assertEqual(self.svc._vision_idle_down(), "busy")
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertFalse(self.vision.up)
        self.assertFalse(self.svc.vision_held)
        self.assertEqual(self.engine.calls, [2048, 0])      # 0, not None: the full size, not the start's reserve
        self.assertEqual(self.svc._vision_idle_down(), "nothing")
        self.picture()                                      # and the next picture starts it again
        self.assertEqual(self.vision.starts, 2)
        self.assertEqual(self.engine.calls, [2048, 0, 2048])

    def test_a_vram_reserve_stacks_on_the_encoders_share(self):
        self.svc.vram(4000)
        self.picture()
        self.assertEqual(self.engine.calls, [4000, 6048])
        self.svc.vram(1000)                                 # asked while the encoder runs
        self.assertEqual(self.engine.calls[-1], 3048)
        self.svc.last_image_at = 0
        self.svc._vision_idle_down()
        self.assertEqual(self.engine.calls[-1], 1000)       # back to the asked reserve, not to 0

    def test_an_engine_that_cannot_shrink_still_gets_its_encoder(self):
        self.engine.elastic = False
        self.picture()
        self.assertEqual(self.vision.starts, 1)
        self.assertFalse(self.svc.vision_held)
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertEqual(self.engine.calls, [2048])         # the refused shrink only: nothing to give back

    def test_an_encoder_that_fails_to_start_is_a_503_not_a_dropped_connection(self):
        def fail():
            raise RuntimeError("the vision encoder did not start: cudaMalloc failed: out of memory")
        self.vision.restart = fail
        with self.assertRaises(EngineDied) as e:            # the handlers answer EngineDied with a 503
            self.picture()
        self.assertIn("the image encoder failed to start", str(e.exception))
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertEqual(self.engine.calls, [2048, 0])      # the share made for it goes back

    def test_the_stop_is_logged_when_the_cache_never_made_room(self):
        self.engine.elastic = False                         # a layer split: the engine refuses --vram-elastic
        self.picture()
        self.svc.last_image_at = 0
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertIn("the image encoder stopped after 60 s without a picture", out.getvalue())
        self.assertNotIn("expert cache", out.getvalue())

    def test_the_qwen36_engine_is_not_sent_a_command_it_does_not_have(self):
        # the Qwen3.6 engine path reports no vram_elastic and has no VRAM command: it answered "VRAM 2048" with its usage text, and the log said
        # "the expert cache did not make room for the image encoder (expected: GEN <max_new> ...)" at every picture (0.2.15 release test, boston)
        del self.engine.info["vram_elastic"]
        usage = "expected: GEN <max_new> [key=value ...] <id,id,...>"
        self.engine.vram = lambda reserve, timeout=120.0: (self.engine.calls.append(reserve), (_ for _ in ()).throw(ValueError(usage)))[1]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.picture()
            self.svc.last_image_at = 0
            self.assertEqual(self.svc._vision_idle_down(), "down")
            self.picture()
        self.assertEqual(self.engine.calls, [])             # never asked
        self.assertEqual(self.vision.starts, 2)             # the encoder starts all the same
        self.assertNotIn("expected: GEN", out.getvalue())
        self.assertNotIn("did not make room", out.getvalue())
        with self.assertRaises(ValueError) as e:            # POST /v1/vram: the server's own sentence, not the engine's usage text
            self.svc.vram(4000)
        self.assertEqual(str(e.exception), "this engine cannot resize its VRAM use")
        self.assertEqual(self.engine.calls, [])

    def test_the_load_never_starts_an_elastic_encoder(self):
        self.assertFalse(self.svc._vision_down())
        self.svc.vision = ElasticVision(tempfile.mkdtemp(), elastic=False)
        self.assertTrue(self.svc._vision_down())            # a non-elastic encoder that is down is started again

    def test_an_unload_lets_go_of_the_share(self):
        self.picture()
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertFalse(self.svc.vision_held)
        self.assertFalse(self.vision.up)

    def test_an_encoder_on_the_cpu_starts_and_stops_without_vram(self):
        self.vision.on_cpu = True
        self.picture()
        self.assertEqual(self.vision.starts, 1)
        self.assertEqual(self.engine.calls, [])             # it takes no VRAM, so the cache is left as it is
        self.assertFalse(self.svc.vision_held)
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertFalse(self.vision.up)
        self.assertEqual(self.engine.calls, [])

    def test_the_config_keys(self):
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True, "elastic_mib": 3000,
                    "elastic_idle_s": 30}, lazy=False)          # elastic: nothing starts with the server
        self.assertTrue(v.elastic and v.elastic_mib == 3000 and v.elastic_idle_s == 30 and not v.alive())
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": True}, lazy=True)
        self.assertFalse(v.elastic)
        self.assertEqual((v.elastic_mib, v.elastic_idle_s), (1024 if sys.platform == "darwin" else 2048, 120.0))
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": False}, lazy=False)
        self.assertTrue(v.elastic and v.on_cpu and not v.alive())   # on the CPU by default
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "elastic": False}, lazy=True)
        self.assertFalse(v.elastic)                         # and kept running when the config says so

    def test_the_ask_follows_the_image_limit(self):
        """Without the person's own elastic_mib the cache keeps the reader's need at its image limit free, never less than 2,048 MiB off macOS."""
        base = {"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "linux"):
            for limit, ask in ((None, 2048), (1024, 2048), (4096, 2048), (16384, 3674), (0, 3674)):
                cfg = dict(base) if limit is None else {**base, "max_tokens": limit}
                self.assertEqual(Vision(cfg, lazy=True).elastic_mib, ask, limit)
            self.assertEqual(Vision({**base, "max_tokens": 16384, "elastic_mib": 2500}, lazy=True).elastic_mib, 2500)
            self.assertEqual(Vision({**base, "max_tokens": 1024, "elastic_mib": 5000}, lazy=True).elastic_mib, 5000)


class OnDemandReader(unittest.TestCase):
    """The reader that starts with the first picture: no room on the card -> the CPU reader reads it, the cache grows back at once,
    and the next start tries the card again; pictures already encoded start nothing."""

    def vision(self, d, cfg=None):
        v = Vision(cfg or {"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "cpu_exe": "cpu-reader", "elastic": True}, lazy=True)
        v.started = []

        def start_reader():
            exe = v.spawn[0][0]
            v.started.append(exe)
            if exe.endswith("gpu-reader") and v.gpu_fails:
                raise RuntimeError("cudaMalloc failed: out of memory")
            v.proc = mock.Mock()
            v.proc.poll.return_value = None
            v.stopped = False
        v.gpu_fails = False
        v._start_reader = start_reader
        v.close = lambda: None
        return v

    def service(self, v, elastic_engine=True):
        tok = ByteTokenizer()
        engine = VramEngine(tok, elastic=elastic_engine)
        engine.loaded = True
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        return svc, engine

    def test_a_gpu_reader_that_does_not_start_is_the_cpu_reader_for_this_start_only(self):
        v = self.vision(tempfile.mkdtemp())
        v.gpu_fails = True
        svc, engine = self.service(v)
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu", "cpu"])
        self.assertTrue(v.on_cpu)
        self.assertEqual(engine.calls, [v.elastic_mib, 0])  # the cache made room, then took it back: the CPU reader needs none
        self.assertFalse(svc.vision_held)
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")   # the idle stop ends the CPU reader too ...
        self.assertEqual(engine.calls, [v.elastic_mib, 0])  # ... and has no VRAM to give back
        self.assertFalse(v.on_cpu)                          # the next start tries the card again
        v.gpu_fails = False
        svc._vision_up()                                    # the card is tried again, and works now
        self.assertEqual(v.started[-1].split("-")[0], "gpu")
        self.assertFalse(v.on_cpu)
        self.assertTrue(svc.vision_held)

    def test_no_room_and_a_cache_that_cannot_shrink_goes_straight_to_the_cpu_reader(self):
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v, elastic_engine=False)
        svc.free_vram_mib = lambda: 900
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["cpu"])   # the card was not tried
        self.assertIn("this picture is read on the CPU", out.getvalue())
        self.assertFalse(svc.vision_held)

    def test_room_enough_and_a_cache_that_cannot_shrink_still_tries_the_card(self):
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v, elastic_engine=False)
        svc.free_vram_mib = lambda: 5000
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu"])
        svc2, _ = self.service(self.vision(tempfile.mkdtemp()), elastic_engine=False)
        svc2.free_vram_mib = lambda: None                   # unknown: the card is tried (and the CPU reader is there if it fails)
        svc2._vision_up()
        self.assertEqual([x.split("-")[0] for x in svc2.vision.started], ["gpu"])

    def test_a_cpu_reader_starts_without_asking_the_cache_for_vram(self):
        """An on-demand CPU reader by choice (no "gpu" in the vision section) uses no VRAM: its start asks the expert cache for nothing,
        whether the engine can shrink its cache or not, and logs no missing room.  A GPU reader still asks."""
        cpu = {"exe": "cpu-reader", "mmproj": "m", "model": "t", "elastic": True}
        for elastic_engine in (True, False):
            with self.subTest(elastic_engine=elastic_engine):
                v = self.vision(tempfile.mkdtemp(), cpu)
                svc, engine = self.service(v, elastic_engine=elastic_engine)
                svc.free_vram_mib = lambda: None            # (not this PC's card)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    svc._vision_up()
                self.assertEqual([x.split("-")[0] for x in v.started], ["cpu"])
                self.assertEqual(engine.calls, [])             # the cache was not asked
                self.assertFalse(svc.vision_held)
                self.assertIn("the image encoder started in", out.getvalue())
                self.assertIn("on the CPU", out.getvalue())
                self.assertNotIn("did not make room", out.getvalue())
                svc.last_image_at = 0
                self.assertEqual(svc._vision_idle_down(), "down")
                self.assertEqual(engine.calls, [])             # nothing to give back at the stop either
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v)
        svc.free_vram_mib = lambda: None
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu"])
        self.assertEqual(engine.calls, [v.elastic_mib])         # the GPU reader: the cache keeps its share free first
        self.assertTrue(svc.vision_held)

    def test_a_non_elastic_gpu_reader_keeps_the_cpu_reader_for_good(self):
        v = Vision({"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "cpu_exe": "cpu-reader"}, lazy=True)
        started = []

        def start_reader():
            started.append(v.spawn[0][0])
            if started[-1].endswith("gpu-reader"):
                raise RuntimeError("no kernel image")
        v._start_reader = start_reader
        v._start()
        v.unload()
        self.assertEqual([x.split("-")[0] for x in started], ["gpu", "cpu"])
        self.assertTrue(v.on_cpu)                           # as before: the card is not tried again

    def test_pictures_already_encoded_start_no_reader(self):
        d = Path(tempfile.mkdtemp())
        v = self.vision(d)
        png = bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10]) + b"rest"
        v.dir = d
        v.cache["k"] = (d / "x.sve", 3)
        import hashlib
        v.cache[hashlib.sha256(png).hexdigest()[:32]] = (d / "x.sve", 3)
        self.assertTrue(v.all_cached([png]))
        self.assertFalse(v.all_cached([png + b"x"]))
        self.assertFalse(v.all_cached(["/no/such/file.png"]))   # an error is encode()'s to report


class OnDemandByDefault(unittest.TestCase):
    """An NVIDIA GPU reader on one GPU starts on demand without the config saying so; everything else keeps its reader as it was."""
    BASE = {"args": ["--max-context", "8192", "--vision"], "gpu": 0,
            "vision": {"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True, "max_tokens": 1024}}

    def setUp(self):
        # these tests describe a PC (x86 Linux/Windows); Spark and macOS have their own tests below
        p_mach = mock.patch("platform.machine", return_value="x86_64")
        p_plat = mock.patch.object(sys, "platform", "linux")
        p_mach.start()
        p_plat.start()
        self.addCleanup(p_plat.stop)
        self.addCleanup(p_mach.stop)

    def cfg(self, **over):
        import copy
        c = copy.deepcopy(self.BASE)
        for k, v in over.items():
            if k == "vision":
                c["vision"].update(v)
            else:
                c[k] = v
        return c

    def test_the_spark_class_keeps_the_reader_loaded_by_default(self):
        """Linux on Arm with an NVIDIA GPU reader on one GPU (a DGX Spark): resident, as the AMD reader and the Mac's are (owner 2026-11-11)."""
        import sys
        from serve.server import apply_vision_defaults, vision_on_demand_by_default as f
        for machine in ("aarch64", "arm64", "AARCH64"):
            with self.subTest(machine=machine), mock.patch("platform.machine", return_value=machine), mock.patch.object(sys, "platform", "linux"):
                self.assertFalse(f(self.cfg()))
                c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
                self.assertNotIn("elastic", c["vision"])                                    # no key written: the reader starts with the server
                self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "700")   # the resident path's reserve, not 2,048
                self.assertFalse(f(self.cfg(vision={"exe": "component:engine/strata-vision"})))
                self.assertFalse(f(self.cfg(backend="cuda")))

    def test_the_spark_class_still_takes_an_explicit_elastic_key_either_way(self):
        import sys
        from serve.server import apply_vision_defaults
        with mock.patch("platform.machine", return_value="aarch64"), mock.patch.object(sys, "platform", "linux"):
            c = apply_vision_defaults(self.cfg(vision={"elastic": True}))
            self.assertIs(c["vision"]["elastic"], True)                                     # the old behaviour is still reachable
            self.assertEqual(c["args"], self.BASE["args"])
            c = apply_vision_defaults(self.cfg(vision={"elastic": False}))
            self.assertIs(c["vision"]["elastic"], False)

    def test_other_hosts_keep_the_on_demand_default(self):
        import sys
        import serve.server as S
        f = S.vision_on_demand_by_default
        for system, machine in (("linux", "x86_64"), ("linux", "AMD64"), ("win32", "AMD64"), ("win32", "ARM64")):    # a PC, and Windows on Arm (not this rule)
            with self.subTest(system=system, machine=machine), mock.patch("platform.machine", return_value=machine), mock.patch.object(sys, "platform", system):
                self.assertTrue(f(self.cfg()))
        with mock.patch("platform.machine", return_value="arm64"), mock.patch.object(sys, "platform", "darwin"):
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=32 * (1 << 30)):
                self.assertFalse(f(self.cfg()))                                            # > 24 GiB Mac stays resident
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=None):
                self.assertFalse(f(self.cfg()))                                            # unknown RAM stays resident
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
                self.assertTrue(f(self.cfg()))                                             # <= 24 GiB Mac defaults on demand

    def test_the_spark_class_does_not_change_the_amd_rule(self):
        import sys
        import serve.server as S
        with mock.patch("platform.machine", return_value="aarch64"), mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(S, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertTrue(S.vision_on_demand_by_default(self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip")))

    def test_the_plain_nvidia_config_is_on_demand(self):
        from serve.server import apply_vision_defaults, vision_on_demand_by_default
        c = apply_vision_defaults(self.cfg())
        self.assertTrue(c["vision"]["elastic"])
        self.assertIs(c["vram_elastic"], True)                                      # owner 11-11: the cache makes the room when a picture comes
        self.assertEqual(c["args"], self.BASE["args"])                               # ... and nothing is held back before it
        c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "700")    # setup's reserve stays as written
        c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "1536"]))
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "1536")   # a chosen reserve is kept
        # a config that names the shrinking cache itself keeps the old rule: the reader's room in the reserve
        c = apply_vision_defaults(self.cfg(vram_elastic=False, args=["--vision", "--vram-reserve-mib", "700"]))
        self.assertIs(c["vram_elastic"], False)
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "2048")
        c = apply_vision_defaults(self.cfg(vram_elastic=False))
        self.assertEqual(c["args"][-2:], ["--vram-reserve-mib", "2048"])
        import serve.server as S
        with mock.patch.object(S, "VISION_NO_RESERVE_BY_DEFAULT", False):              # the switch back: the old rule everywhere
            c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
            self.assertNotIn("vram_elastic", c)
            self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "2048")
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "component:engine/strata-vision.exe"})))
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "C:/e/strata-vision.exe"})))
        bs = chr(92)
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "C:" + bs + "e" + bs + "strata-vision.exe"})))

    def test_the_amd_reader_with_its_cpu_reader_is_on_demand_when_asked(self):
        import serve.server as S
        f = S.vision_on_demand_by_default
        amd = self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip")
        self.assertFalse(f(amd))                                  # off by default on AMD (no slots gained: see the constant's note)
        with mock.patch.object(S, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertTrue(f(amd))
            got = S.apply_vision_defaults(amd)
            self.assertTrue(got["vision"]["elastic"])
            self.assertNotIn("vram_elastic", got)                 # AMD: no shrinking cache, the room stays in the reserve
            self.assertEqual(got["args"][-2:], ["--vram-reserve-mib", "2048"])
        with mock.patch.object(__import__("serve.server").server, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip", gpu=[0, 1])))
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-sycl", "cpu_exe": "/e/strata-vision"}, backend="sycl")))

    def test_what_stays_as_it_was(self):
        from serve.server import vision_on_demand_by_default as f
        self.assertFalse(f(self.cfg(vision={"gpu": False})))                         # the CPU reader
        self.assertFalse(f(self.cfg(vision={"elastic": False})))                     # the person said no
        self.assertFalse(f(self.cfg(vision={"cuda_device": 1})))                     # a reader on its own card
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-hip"}, backend="hip")))              # AMD without its CPU reader
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision"}, backend="hip")))
        self.assertFalse(f(self.cfg(backend="sycl", vision={"exe": "/e/strata-vision-sycl"})))
        self.assertFalse(f(self.cfg(gpu=[0, 1])))                                     # a layer split
        self.assertFalse(f(self.cfg(args=["--vision", "--kv-grow"])))
        self.assertTrue(f(self.cfg(args=["--vision", "--resident-budget-gib", "30"])))   # no cache to shrink is needed
        self.assertFalse(f(self.cfg(parallel=4)))
        c = self.cfg()
        c.pop("vision")
        self.assertFalse(f(c))
        c = self.cfg(vision={"elastic": True})                                        # already asked for: untouched
        from serve.server import apply_vision_defaults
        self.assertEqual(apply_vision_defaults(c)["args"], self.BASE["args"])   # already asked for: untouched


class PolyElasticVision(unittest.TestCase):
    """strata-poly elastic vision uses startup reserve (not transient vram_free_mib), restores with None,
    does not misclassify strata --batch as strata-poly, and drains active batch requests."""

    def _make(self, info, exe="strata", args=(), batch=0):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        eng.exe = exe
        eng.args = list(args)
        eng.batch = batch
        eng.info = dict(info)
        vis = ElasticVision(d)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def test_strata_batch_is_not_misclassified_as_poly(self):
        svc, eng, _ = self._make({"vram_elastic": 1, "batch_slots": 4, "vram_free_mib": 4096}, exe="/e/strata", batch=4)
        self.assertFalse(svc._is_poly_engine())
        self.assertEqual(svc._engine_reserve(), 0)
        svc._vision_up()
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(eng.calls, [2048, 0])

    def test_poly_uses_info_reserve_mib_not_vram_free_mib_and_restores_none(self):
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "batch_slots": 4, "co_read": 0, "sessions": 1, "reserve_mib": 512, "vram_free_mib": 6144},
            exe="/e/strata-poly", batch=4,
        )
        self.assertTrue(svc._is_poly_engine())
        self.assertIsNone(svc._engine_reserve())
        svc._vision_up()
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(eng.calls, [2560, None])

    def test_poly_falls_back_to_cli_reserve_arg_when_info_lacks_reserve_mib(self):
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "co_read": 0, "sessions": 1, "vram_free_mib": 5000},
            exe="/e/strata-poly", args=["--model", "m.gguf", "--vram-reserve-mib", "768"],
        )
        svc._vision_up()
        self.assertEqual(eng.calls, [2816])

    def test_batch_idle_down_waits_and_vision_up_respects_cancel(self):
        import threading
        from serve.server import ClientGone
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "batch_slots": 4, "co_read": 0, "sessions": 1, "reserve_mib": 512},
            exe="/e/strata-poly", batch=4,
        )
        svc._vision_up()
        svc.last_image_at = 0
        svc.live_reqs = 1
        self.assertEqual(svc._vision_idle_down(), "busy")
        svc.live_reqs = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        svc.live_reqs = 1
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            svc._vision_up(cancel)


class BatchQuiesceEngine(VramEngine):
    """Instrumented --batch strata-poly stand-in that rejects VRAM while batch slots are active
    (mirroring engine/src/poly/main.cpp) and records any GPU overlap between BGEN and vision work."""

    def __init__(self, tok, batch=2, reserve_mib=256, step_delay_s=0.004):
        super().__init__(tok, elastic=True)
        self.loaded = True
        self.exe = "/e/strata-poly"
        self.args = ["--max-context", "4096", "--batch", str(batch)]
        self.batch = batch
        self.info = {
            "vram_elastic": 1,
            "batch_slots": batch,
            "co_read": 0,
            "sessions": 1,
            "reserve_mib": reserve_mib,
        }
        self.step_delay_s = step_delay_s
        self._mu = threading.Lock()
        self.active_bgen = 0
        self.max_concurrent_bgen = 0
        self.vision_phase: str | None = None
        self.overlaps: list[str] = []
        self.vram_errors: list[str] = []
        self.fail_vram_once: str | None = None
        self.bgen_entered = threading.Event()
        self.bgen_gate: threading.Event | None = None

    def vram(self, reserve_mib, timeout=120.0, device=None):
        with self._mu:
            if self.active_bgen > 0:
                msg = "VRAM: not while batch slots are writing"
                self.overlaps.append(f"vram({reserve_mib}) with active_bgen={self.active_bgen}")
                self.vram_errors.append(msg)
                raise ValueError(msg)
            self.vision_phase = f"vram({reserve_mib})"
            err = self.fail_vram_once
            if err is not None:
                self.fail_vram_once = None
        try:
            if self.step_delay_s:
                time.sleep(self.step_delay_s)
            if err is not None:
                raise ValueError(err)
            return super().vram(reserve_mib, timeout=timeout, device=device)
        finally:
            with self._mu:
                if self.active_bgen > 0:
                    self.overlaps.append(f"bgen entered during vram({reserve_mib})")
                self.vision_phase = None

    def generate(self, prompt_ids, max_new=16, sampling=None, cancel=None, **kwargs):
        with self._mu:
            if self.vision_phase is not None:
                self.overlaps.append(f"bgen started during {self.vision_phase}")
            self.active_bgen += 1
            if self.active_bgen > self.max_concurrent_bgen:
                self.max_concurrent_bgen = self.active_bgen
        self.bgen_entered.set()
        try:
            gate = self.bgen_gate
            if gate is not None:
                gate.wait(timeout=5.0)
            for tok in self.reply.generate(prompt_ids, max_new=max_new, sampling=sampling, cancel=cancel):
                if self.step_delay_s:
                    time.sleep(self.step_delay_s)
                with self._mu:
                    if self.vision_phase is not None:
                        self.overlaps.append(f"bgen active during {self.vision_phase}")
                yield tok
        finally:
            with self._mu:
                self.active_bgen -= 1


class TrackedElasticVision(ElasticVision):
    """Elastic encoder stand-in that asserts zero active BGEN slots during start, encode_all, and unload."""

    def __init__(self, d, engine: BatchQuiesceEngine, elastic_mib=1024, delay_s=0.01):
        super().__init__(d, elastic=True)
        self.engine = engine
        self.elastic_mib = elastic_mib
        self.delay_s = delay_s
        self.encodes = 0
        self.encode_started = threading.Event()
        self.encode_gate: threading.Event | None = None

    def _enter_gpu(self, phase: str):
        with self.engine._mu:
            if self.engine.active_bgen > 0:
                self.engine.overlaps.append(f"{phase} with active_bgen={self.engine.active_bgen}")
            self.engine.vision_phase = phase

    def _exit_gpu(self, phase: str):
        with self.engine._mu:
            if self.engine.active_bgen > 0:
                self.engine.overlaps.append(f"bgen overlapped {phase}")
            self.engine.vision_phase = None

    def restart(self):
        self._enter_gpu("vision.restart")
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            super().restart()
        finally:
            self._exit_gpu("vision.restart")

    def unload(self):
        self._enter_gpu("vision.unload")
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            super().unload()
        finally:
            self._exit_gpu("vision.unload")

    def encode_all(self, sources, cancel=None):
        self._enter_gpu("vision.encode_all")
        self.encode_started.set()
        try:
            if self.encode_gate is not None:
                self.encode_gate.wait(timeout=5.0)
            if self.delay_s:
                time.sleep(self.delay_s)
            self.encodes += len(sources)
            return [super(TrackedElasticVision, self).encode(src) for src in sources]
        finally:
            self._exit_gpu("vision.encode_all")


class BatchVisionQuiesceAndDarwinSizing(unittest.TestCase):
    """macOS Metal elastic_mib sizing, --batch 2 vision quiesce gate, non-blocking idle teardown, and idle_unload_s."""

    def _make_batch(self, batch=2, reserve_mib=256, elastic_mib=1024, step_delay_s=0.004, vision_delay_s=0.01):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=batch, reserve_mib=reserve_mib, step_delay_s=step_delay_s)
        vis = TrackedElasticVision(d, eng, elastic_mib=elastic_mib, delay_s=vision_delay_s)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def _run_text(self, svc, prompt="hello", cancel=None):
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": prompt}], None, {}, max_new=8)
        return list(svc.run(ids, thinking, None, max_new, {}, cancel or threading.Event()))

    def test_darwin_elastic_ask_mib_and_small_ram_auto_on_defaults(self):
        import serve.server as S

        base = {"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}
        mac_cfg = {
            "exe": "/e/strata-poly",
            "backend": "metal",
            "args": ["--max-context", "262144", "--vision", "--batch", "2"],
            "vision": {"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True, "max_tokens": 1024},
        }
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            self.assertEqual(Vision(base, lazy=True).elastic_mib, 1024)
            self.assertFalse(Vision(base, lazy=True).elastic_release_after_encode)
            self.assertTrue(Vision({**base, "elastic_release_after_encode": True}, lazy=True).elastic_release_after_encode)
            for non_true in ("false", "true", 1, 0, None):
                self.assertFalse(Vision({**base, "elastic_release_after_encode": non_true}, lazy=True).elastic_release_after_encode)
            self.assertEqual(Vision({**base, "elastic_mib": 2500}, lazy=True).elastic_mib, 2500)
            self.assertEqual(Vision({**base, "elastic_mib": 768}, lazy=True).elastic_mib, 768)

            # > 24 GiB Macs and unknown RAM keep default toggle OFF.
            for ram_bytes in (25 * (1 << 30), 32 * (1 << 30), 64 * (1 << 30), None):
                with self.subTest(ram_bytes=ram_bytes), mock.patch.object(S, "_darwin_total_ram_bytes", return_value=ram_bytes):
                    self.assertFalse(S.vision_on_demand_by_default(mac_cfg))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "args": ["--max-context", "8192", "--vision"]}))
                    untouched = S.apply_vision_defaults({**mac_cfg, "vision": dict(mac_cfg["vision"])})
                    self.assertNotIn("elastic", untouched["vision"])
                    self.assertNotIn("elastic_release_after_encode", untouched["vision"])

            # <= 24 GiB Macs (16 GiB, 24 GiB) auto-enable elastic + immediate post-encode release,
            # including with --batch 2 and --kv-grow, without injecting vram_elastic or --vram-reserve-mib.
            for ram_bytes in (16 * (1 << 30), 24 * (1 << 30)):
                with self.subTest(ram_bytes=ram_bytes), mock.patch.object(S, "_darwin_total_ram_bytes", return_value=ram_bytes):
                    self.assertTrue(S.vision_on_demand_by_default(mac_cfg))
                    self.assertTrue(S.vision_on_demand_by_default({**mac_cfg, "backend": None}))
                    self.assertTrue(S.vision_on_demand_by_default({**mac_cfg, "args": ["--max-context", "262144", "--kv-grow"]}))
                    self.assertTrue(S.vision_on_demand_by_default({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "exe": "component:engine/strata-vision"},
                    }))

                    applied = S.apply_vision_defaults({**mac_cfg, "args": list(mac_cfg["args"]), "vision": dict(mac_cfg["vision"])})
                    self.assertIs(applied["vision"]["elastic"], True)
                    self.assertIs(applied["vision"]["elastic_release_after_encode"], True)
                    self.assertNotIn("vram_elastic", applied)
                    self.assertEqual(applied["args"], mac_cfg["args"])

                    # Explicit overrides are honored 100%.
                    opt_out_elastic = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic": False},
                    })
                    self.assertIs(opt_out_elastic["vision"]["elastic"], False)
                    self.assertNotIn("elastic_release_after_encode", opt_out_elastic["vision"])

                    explicit_elastic = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic": True},
                    })
                    self.assertIs(explicit_elastic["vision"]["elastic"], True)
                    self.assertNotIn("elastic_release_after_encode", explicit_elastic["vision"])

                    opt_out_release = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic_release_after_encode": False},
                    })
                    self.assertIs(opt_out_release["vision"]["elastic"], True)
                    self.assertIs(opt_out_release["vision"]["elastic_release_after_encode"], False)

                    # Non-metal backends, cuda_device, CPU reader, and non-strata-vision exe stay False.
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "backend": "cuda"}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "backend": "hip"}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "cuda_device": 0}}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "gpu": False}}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "exe": "/e/strata-vision-hip"}}))

        for plat in ("linux", "win32"):
            with self.subTest(platform=plat), mock.patch.object(sys, "platform", plat):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(base, 16384), 3674)
                self.assertEqual(Vision({**base, "elastic_mib": 1536}, lazy=True).elastic_mib, 1536)

    def test_batch_quiesce_blocks_new_bgen_during_vision_up_and_encode_all(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        slot0_gate = threading.Event()
        encode_gate = threading.Event()
        eng.bgen_gate = slot0_gate
        vis.encode_gate = encode_gate

        errors: list[Exception] = []

        def run_slot0():
            try:
                self._run_text(svc, "slot0")
            except Exception as e:
                errors.append(e)

        t0 = threading.Thread(target=run_slot0)
        t0.start()
        self.assertTrue(eng.bgen_entered.wait(timeout=2.0))

        # Image request enters prepare() while slot 0 is active -> sets _vision_quiescing and waits for slot 0.
        def run_img_prepare():
            try:
                svc.prepare([{"role": "user", "content": [{"type": "text", "text": "look"}, IMAGE]}], None, {})
            except Exception as e:
                errors.append(e)

        t_img = threading.Thread(target=run_img_prepare)
        t_img.start()
        deadline = time.monotonic() + 2.0
        while not svc._vision_quiescing and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])

        # Slot 1 text request arrives while quiescing -> must stay queued and NOT enter BGEN.
        eng.bgen_entered.clear()
        slot1_done = threading.Event()

        def run_slot1():
            try:
                self._run_text(svc, "slot1")
            except Exception as e:
                errors.append(e)
            finally:
                slot1_done.set()

        t1 = threading.Thread(target=run_slot1)
        t1.start()
        time.sleep(0.05)
        self.assertFalse(eng.bgen_entered.is_set(), "slot1 must not start BGEN while _vision_quiescing is held")

        # Release slot 0 -> image drains, runs _vision_up() + enters encode_all(), while slot 1 stays paused.
        slot0_gate.set()
        t0.join(timeout=2.0)
        self.assertTrue(vis.encode_started.wait(timeout=2.0))
        self.assertEqual(eng.calls, [256 + 1024])
        self.assertFalse(eng.bgen_entered.is_set(), "slot1 must not start BGEN during encode_all()")

        # Finish encode_all() -> quiesce clears and slot 1 runs cleanly.
        encode_gate.set()
        t_img.join(timeout=2.0)
        self.assertTrue(slot1_done.wait(timeout=2.0))
        t1.join(timeout=2.0)
        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.encodes, 1)

    def test_batch_quiesce_honors_waiting_text_cancel_and_deadline(self):
        svc, eng, _ = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, max_new=8)

        with svc._quiesce_batch():
            # Cancelled waiting text request exits cleanly without entering live_reqs or leaking queued count.
            cancel = threading.Event()
            cancel.set()
            events = list(svc.run(ids, thinking, None, max_new, {}, cancel))
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(events[-1][1]["finish"], "cancel")
            self.assertEqual(svc.live_reqs, {})
            self.assertEqual(svc.status["queued"], 0)

            # Queue deadline expiry raises QueueWaitExpired cleanly without leaking queued count.
            svc.queue_timeout_s = 0.05
            with self.assertRaises(QueueWaitExpired):
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            self.assertEqual(svc.live_reqs, {})
            self.assertEqual(svc.status["queued"], 0)
            self.assertEqual(svc.queue_timeouts, 1)

        self.assertEqual(eng.overlaps, [])
        self.assertFalse(svc._vision_quiescing)

    def test_non_blocking_idle_down_returns_busy_and_retries_after_transient_vram_failure(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        svc.prepare([{"role": "user", "content": [{"type": "text", "text": "pic"}, IMAGE]}], None, {})
        self.assertTrue(svc.vision_held)
        self.assertTrue(vis.alive())
        svc.last_image_at = 0.0

        # Active batch slot -> _vision_idle_down() returns "busy" immediately without setting _vision_quiescing.
        gate = threading.Event()
        eng.bgen_gate = gate
        t = threading.Thread(target=lambda: self._run_text(svc, "busy"))
        t.start()
        self.assertTrue(eng.bgen_entered.wait(timeout=2.0))
        self.assertEqual(svc._vision_idle_down(), "busy")
        self.assertFalse(svc._vision_quiescing)
        self.assertTrue(vis.alive())
        gate.set()
        t.join(timeout=2.0)

        # Transient vram() failure after v.unload(): keeps vision_held=True, clears quiescing, retries cleanly on next tick.
        eng.fail_vram_once = "transient vram error"
        with self.assertRaisesRegex(ValueError, "transient vram error"):
            svc._vision_idle_down()
        self.assertFalse(vis.alive())
        self.assertEqual(vis.unloads, 1)
        self.assertTrue(svc.vision_held)
        self.assertFalse(svc._vision_quiescing)

        # Next tick retries vram(None) without calling v.unload() a second time.
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [1280, None])
        self.assertEqual(svc._vision_idle_down(), "nothing")

        # If engine is unloaded while vision_held=True, _vision_idle_down() clears vision_held without calling vram().
        svc.vision_held = True
        eng.loaded = False
        calls_before = list(eng.calls)
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, calls_before)
        self.assertEqual(eng.overlaps, [])

    def test_vision_up_guards_idle_unload_during_quiesce_wait(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        svc.live_reqs[1] = ({"busy": True}, [])

        def unload_and_drain():
            deadline = time.monotonic() + 2.0
            while not svc._vision_quiescing and time.monotonic() < deadline:
                time.sleep(0.005)
            with svc.status_lock:
                eng.loaded = False
                svc.live_reqs.clear()
                svc._vision_cond.notify_all()

        t = threading.Thread(target=unload_and_drain)
        t.start()
        svc._vision_up()
        t.join(timeout=2.0)
        # Engine was unloaded before quiesce completed -> vram() must not be called.
        self.assertEqual(eng.calls, [])
        self.assertFalse(svc.vision_held)
        self.assertTrue(vis.alive())
        self.assertFalse(svc._vision_quiescing)

    def test_idle_unload_wakeup_with_text_only_does_not_launch_vision(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        self.assertEqual(svc.unload(), "unloaded")
        self.assertFalse(svc.loaded())
        self.assertFalse(vis.alive())
        self.assertEqual(vis.starts, 0)

        # Waking up with a text-only request restarts the engine and must NOT start strata-vision.
        events = self._run_text(svc, "wake up with text only")
        self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in events))
        self.assertTrue(svc.loaded())
        self.assertEqual(eng.starts, 1)
        self.assertEqual(vis.starts, 0)
        self.assertFalse(vis.alive())
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [])

    def test_concurrent_batch_2_text_vision_and_idle_down_stress(self):
        """Hammer --batch 2 text slots concurrently with elastic vision prepare() and _vision_idle_down():
        zero BGEN/vision overlaps and zero 'VRAM: not while batch slots are writing' errors."""
        svc, eng, vis = self._make_batch(batch=2, reserve_mib=256, elastic_mib=1024, step_delay_s=0.002, vision_delay_s=0.006)
        stop = threading.Event()
        errors: list[Exception] = []
        text_done = [0, 0]
        img_done = 0
        idle_downs = 0

        def text_worker(idx: int):
            try:
                for i in range(25):
                    self._run_text(svc, f"w{idx}-{i}")
                    text_done[idx] += 1
            except Exception as e:
                errors.append(e)

        def image_worker():
            nonlocal img_done
            try:
                for i in range(8):
                    ids, thinking, max_new = svc.prepare(
                        [{"role": "user", "content": [{"type": "text", "text": f"img-{i}"}, IMAGE]}], None, {}, max_new=8
                    )
                    list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
                    img_done += 1
                    time.sleep(0.005)
            except Exception as e:
                errors.append(e)

        def idle_worker():
            nonlocal idle_downs
            try:
                while not stop.is_set():
                    res = svc._vision_idle_down(force=True)
                    if res == "down":
                        idle_downs += 1
                    time.sleep(0.003)
            except Exception as e:
                errors.append(e)

        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.005))):
            threads = [
                threading.Thread(target=text_worker, args=(0,)),
                threading.Thread(target=text_worker, args=(1,)),
                threading.Thread(target=image_worker),
            ]
            t_idle = threading.Thread(target=idle_worker)
            for t in threads:
                t.start()
            t_idle.start()
            for t in threads:
                t.join(timeout=30.0)
                self.assertFalse(t.is_alive(), "worker thread deadlocked")
            stop.set()
            t_idle.join(timeout=5.0)
            self.assertFalse(t_idle.is_alive(), "idle worker deadlocked")

        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertEqual(text_done, [25, 25])
        self.assertEqual(img_done, 8)
        self.assertGreaterEqual(vis.starts, 1)
        self.assertGreaterEqual(vis.encodes, 8)
        self.assertIn(1280, eng.calls)
        self.assertEqual(svc._vision_idle_down(force=True) in ("down", "nothing"), True)
        self.assertIn(None, eng.calls)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_cached_image_fast_path_skips_quiesce_under_two_active_batch_streams(self):
        """A cached image (e.g. repeated turn or repeated OCR image) must NOT enter _quiesce_batch() or stall
        behind active --batch 2 text streams, and Vision.all_cached/encode_cached_all must honor max_size."""
        import base64
        import hashlib
        from PIL import Image as PILImage

        d = Path(tempfile.mkdtemp())
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=2, reserve_mib=512, step_delay_s=0.0)
        v = Vision({"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}, lazy=True)
        v.dir = d
        v.stopped = True
        v.restart = mock.Mock(side_effect=AssertionError("cached image must not restart vision encoder"))
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        svc.free_vram_mib = lambda: None

        # Pre-populate cache entry for a real data-URL PNG (same key Vision.encode() writes).
        png_buf = io.BytesIO()
        PILImage.new("RGB", (8, 8), (120, 40, 200)).save(png_buf, format="PNG")
        raw = png_buf.getvalue()
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        cached_img = {"type": "image", "source": data_url}
        norm = Vision.normalize(raw)
        key = hashlib.sha256(norm).hexdigest()[:32]
        sve = d / f"{key}.sve"
        sve.write_bytes(b"cached-rows")
        v.cache[key] = (sve, 4)
        self.assertTrue(v.all_cached([data_url]))

        # Hold TWO concurrent --batch 2 text streams mid-prompt-eval so live_reqs stays non-empty.
        gate = threading.Event()
        eng.bgen_gate = gate
        t_errors: list[Exception] = []

        def run_text(name: str):
            try:
                self._run_text(svc, name)
            except Exception as e:
                t_errors.append(e)

        t1 = threading.Thread(target=run_text, args=("stream-1",))
        t2 = threading.Thread(target=run_text, args=("stream-2",))
        t1.start()
        t2.start()
        deadline = time.monotonic() + 2.0
        while eng.active_bgen < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(eng.active_bgen, 2)
        self.assertEqual(len(svc.live_reqs), 2)

        # Cached user image AND cached tool image must both prepare immediately (<0.5s) while 2 batch slots are blocked!
        t0 = time.monotonic()
        ids, _, _ = svc.prepare(
            [{"role": "user", "content": [{"type": "text", "text": "read again"}, cached_img]}], None, {}, max_new=8
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5)
        self.assertGreater(len(ids), 0)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])
        v.restart.assert_not_called()

        t0_tool = time.monotonic()
        svc.prepare(
            [
                {"role": "user", "content": "check tool output"},
                {"role": "tool", "tool_call_id": "c1", "content": [cached_img]},
            ],
            None,
            {},
            max_new=8,
        )
        self.assertLess(time.monotonic() - t0_tool, 0.5)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])

        gate.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertEqual(t_errors, [])
        self.assertEqual(eng.overlaps, [])

        # Verify max_size consistency between Vision.all_cached() and Vision.encode_cached_all().
        buf = io.BytesIO()
        PILImage.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
        big_png = buf.getvalue()
        v_box = Vision(
            {"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "elastic": True, "max_size": [16, 16]},
            lazy=True,
        )
        v_box.dir = d
        scaled = Vision.normalize(big_png, (16, 16))
        self.assertNotEqual(scaled, Vision.normalize(big_png))
        skey = hashlib.sha256(scaled).hexdigest()[:32]
        v_box.cache[skey] = (d / f"{skey}.sve", 2)
        self.assertTrue(v_box.all_cached([big_png]))
        got = v_box.encode_cached_all([big_png])
        self.assertEqual(got, [(d / f"{skey}.sve", 2)])

    def test_two_active_batch_text_streams_and_uncached_vision_make_forward_progress(self):
        """Two concurrent --batch 2 text streams plus an incoming uncached vision request must never deadlock
        or hit a premature 30s timeout: active text streams make uninterrupted progress and vision runs cleanly."""
        svc, eng, vis = self._make_batch(batch=2, reserve_mib=512, elastic_mib=1024, step_delay_s=0.015, vision_delay_s=0.01)
        self.assertEqual(svc._quiesce_wait_s(), svc.vram_wait_s)
        svc.queue_timeout_s = 120.0
        self.assertEqual(svc._quiesce_wait_s(), 120.0)
        svc.queue_timeout_s = None

        errors: list[Exception] = []
        results: dict[str, list] = {}

        def run_text(name: str):
            try:
                results[name] = self._run_text(svc, f"prompt-{name}")
            except Exception as e:
                errors.append(e)

        def run_vision():
            try:
                time.sleep(0.02)
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "describe"}, IMAGE]}], None, {}, max_new=8
                )
                results["vision"] = list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        t0 = time.monotonic()
        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.015))):
            threads = [
                threading.Thread(target=run_text, args=("t1",)),
                threading.Thread(target=run_text, args=("t2",)),
                threading.Thread(target=run_vision),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "concurrent --batch 2 text + vision deadlocked")

        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertEqual(eng.max_concurrent_bgen, 2)
        for key in ("t1", "t2", "vision"):
            self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in results.get(key, [])))
        self.assertEqual(eng.calls, [512 + 1024])
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.encodes, 1)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_queued_batch_text_yields_keepalive_pings_during_vision_quiesce(self):
        """A --batch text stream waiting behind _vision_quiescing must yield SSE keep-alive pings."""
        import serve.server as S

        svc, eng, _ = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "queued"}], None, {}, max_new=8)
        events: list = []
        errors: list[Exception] = []

        def run_waiting():
            try:
                events.extend(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        with mock.patch.object(S, "QUEUE_BEAT_S", 0.03):
            with svc._quiesce_batch():
                t = threading.Thread(target=run_waiting)
                t.start()
                time.sleep(0.12)
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertGreaterEqual(sum(1 for k, _ in events if k == "ping"), 1)
        self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in events))
        self.assertEqual(svc.status["queued"], 0)
        self.assertEqual(svc.live_reqs, {})
        self.assertFalse(svc._vision_quiescing)


class ElasticReleaseAfterEncode(unittest.TestCase):
    """Immediate post-encode release (elastic_release_after_encode=True): unloads the encoder and restores VRAM
    before prepare() returns (before 256K prompt prefill), keeps cache hits fast, cleans up on encode/start
    errors, and respects --batch quiesce."""

    def _make_recording(self, *, release_after_encode=True):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        trace: list = []

        orig_vram = eng.vram

        def traced_vram(reserve_mib, timeout=120.0, device=None):
            trace.append(("vram", reserve_mib))
            return orig_vram(reserve_mib, timeout=timeout, device=device)

        eng.vram = traced_vram

        class CachingTraceVision(ElasticVision):
            def __init__(self, work_dir):
                super().__init__(work_dir, elastic=True)
                self.elastic_release_after_encode = release_after_encode
                self.cache: dict[str, tuple[Path, int]] = {}
                self.fail_encode: Exception | None = None

            def all_cached(self, sources):
                return all(s in self.cache for s in sources)

            def encode_cached_all(self, sources, cancel=None):
                if all(s in self.cache for s in sources):
                    return [self.cache[s] for s in sources]
                return None

            def restart(self):
                trace.append(("restart",))
                super().restart()

            def unload(self):
                trace.append(("unload",))
                super().unload()

            def encode(self, source):
                trace.append(("encode", source))
                if self.fail_encode is not None:
                    raise self.fail_encode
                res = super().encode(source)
                self.cache[source] = res
                return res

        vis = CachingTraceVision(d)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))
        return svc, eng, vis, trace

    def test_prepare_unloads_and_restores_vram_before_returning_and_skips_on_cache_hit(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)

        # First prepare(): vram(2048) -> restart -> encode -> unload -> vram(0), all before prepare() returns.
        ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "describe"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

        # Second prepare() with the same cached image: never starts encoder or touches VRAM.
        ids2, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "follow up"}, IMAGE]}], None, {})
        self.assertGreater(len(ids2), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(len(trace), 5)

    def test_encode_error_and_start_error_still_release_encoder_and_vram(self):
        # Case 1: encode() raises -> unload() + vram(0) still run, original ValueError propagates.
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.fail_encode = ValueError("corrupt image")
        with self.assertRaisesRegex(ValueError, "corrupt image"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "bad"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

        # Case 2: restart() fails after vram(2048) -> EngineDied propagates AND vram(0) still restores.
        svc2, eng2, vis2, _ = self._make_recording(release_after_encode=True)
        vis2.restart = mock.Mock(side_effect=RuntimeError("out of memory"))
        with self.assertRaises(EngineDied):
            svc2.prepare([{"role": "user", "content": [{"type": "text", "text": "oom"}, IMAGE]}], None, {})
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(eng2.calls, [2048, 0])

        # Case 3: tool image path releases encoder and VRAM after encoding too.
        svc3, eng3, vis3, _ = self._make_recording(release_after_encode=True)
        msgs = [{"role": "user", "content": "check"}, {"role": "tool", "tool_call_id": "t1", "content": [IMAGE]}]
        svc3._note_unreadable_tool_images(msgs)
        self.assertFalse(vis3.up)
        self.assertFalse(svc3.vision_held)
        self.assertEqual(vis3.starts, 1)
        self.assertEqual(vis3.unloads, 1)
        self.assertEqual(eng3.calls, [2048, 0])

        # Case 4: transient VRAM restore failure during release leaves vision_held=True for immediate
        # non-forced _vision_idle_down() retry (even with fresh last_image_at and subsequent cached turns),
        # while still returning "busy" if self.fifo is held by an active turn.
        svc4, eng4, vis4, _ = self._make_recording(release_after_encode=True)
        orig_vram4 = eng4.vram
        vram_attempt = {"n": 0}

        def flaky_vram(reserve_mib, timeout=120.0, device=None):
            vram_attempt["n"] += 1
            if vram_attempt["n"] == 2:
                raise ValueError("transient restore failure")
            return orig_vram4(reserve_mib, timeout=timeout, device=device)

        eng4.vram = flaky_vram
        ids4, _, _ = svc4.prepare([{"role": "user", "content": [{"type": "text", "text": "flaky"}, IMAGE]}], None, {})
        self.assertGreater(len(ids4), 0)
        self.assertFalse(vis4.up)
        self.assertTrue(svc4.vision_held)
        # Subsequent cached image refreshes last_image_at; non-forced retry must NOT be starved.
        svc4.prepare([{"role": "user", "content": [{"type": "text", "text": "cached"}, IMAGE]}], None, {})
        with svc4.fifo:
            self.assertEqual(svc4._vision_idle_down(), "busy")
        self.assertEqual(svc4._vision_idle_down(), "down")
        self.assertFalse(svc4.vision_held)
        self.assertEqual(eng4.calls, [2048, 0])

    def test_unload_failure_does_not_restore_vram_or_log_released_or_mask_error(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        vis.fail_encode = ValueError("corrupt image")
        vis.unload = mock.Mock(side_effect=RuntimeError("kill failed"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaisesRegex(ValueError, "corrupt image"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "bad"}, IMAGE]}], None, {})
        self.assertTrue(vis.up)
        self.assertTrue(svc.vision_held)
        self.assertEqual(eng.calls, [2048])
        self.assertIn("failed to unload", out.getvalue())
        self.assertNotIn("released the image encoder after encoding", out.getvalue())

    def test_cancel_mid_encode_all_still_releases_encoder_and_vram(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)

        def canceled_encode_all(sources, cancel=None):
            trace.append(("encode_all", list(sources)))
            raise ClientGone()

        vis.encode_all = canceled_encode_all
        with self.assertRaises(ClientGone):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cancel"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode_all", ["x.png"]), ("unload",), ("vram", 0)])

    def test_encode_timeout_with_dead_alive_still_calls_unload_to_reap_and_reset(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.proc = None
        vis._in_shm = None
        vis.on_cpu = False

        orig_unload = vis.unload

        def reap_unload():
            vis.proc = None
            vis._in_shm = None
            vis.on_cpu = False
            orig_unload()

        vis.unload = reap_unload

        def timeout_encode(source):
            trace.append(("encode", source))
            # Mimic Vision.encode() timeout: stopped=True (alive() == False), but proc/_in_shm/on_cpu still need cleanup.
            vis.up = False
            vis.proc = mock.Mock()
            vis._in_shm = mock.Mock()
            vis.on_cpu = True
            raise ValueError("the image could not be read: timed out")

        vis.encode = timeout_encode
        with self.assertRaisesRegex(ValueError, "timed out"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "slow"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertIsNone(vis.proc)
        self.assertIsNone(vis._in_shm)
        self.assertFalse(vis.on_cpu)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

    def test_cpu_only_release_after_encode_unloads_without_touching_vram(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.cpu_only = True
        vis.on_cpu = True

        ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cpu pic"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [])
        self.assertEqual(trace, [("restart",), ("encode", "x.png"), ("unload",)])

        # Second cached prepare(): neither starts nor unloads.
        svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cpu pic 2"}, IMAGE]}], None, {})
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [])

    def test_concurrent_batch_quiesce_around_post_encode_release(self):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=2, reserve_mib=512, step_delay_s=0.01)
        vis = TrackedElasticVision(d, eng, elastic_mib=1024, delay_s=0.01)
        vis.elastic_release_after_encode = True
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))

        errors: list[Exception] = []
        after_prepare_state: dict = {}

        def run_text(name: str):
            try:
                ids, thinking, max_new = svc.prepare([{"role": "user", "content": name}], None, {}, max_new=8)
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        def run_image():
            try:
                time.sleep(0.015)
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "pic"}, IMAGE]}], None, {}, max_new=8
                )
                after_prepare_state["alive"] = vis.alive()
                after_prepare_state["vision_held"] = svc.vision_held
                after_prepare_state["vram_calls"] = list(eng.calls)
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.01))):
            threads = [
                threading.Thread(target=run_text, args=("t1",)),
                threading.Thread(target=run_text, args=("t2",)),
                threading.Thread(target=run_image),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive(), "concurrent batch + post-encode release deadlocked")

        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertIs(after_prepare_state.get("alive"), False)
        self.assertIs(after_prepare_state.get("vision_held"), False)
        self.assertEqual(after_prepare_state.get("vram_calls"), [512 + 1024, None])
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_idle_down_cleans_up_dangling_proc_or_in_shm_when_not_alive_and_no_vram_held(self):
        for field in ("proc", "_in_shm"):
            for release_flag in (False, True):
                with self.subTest(field=field, release_after_encode=release_flag):
                    svc, eng, vis, _ = self._make_recording(release_after_encode=release_flag)
                    vis.up = False
                    vis.proc = None
                    vis._in_shm = None
                    # Keep on_cpu=True across unload() to verify mock ElasticVision still returns "nothing" on 2nd tick.
                    vis.on_cpu = True
                    svc.vision_held = False
                    svc.last_image_at = time.time() if release_flag else 0.0
                    setattr(vis, field, mock.Mock())

                    orig_unload = vis.unload

                    def cleanup_unload():
                        vis.proc = None
                        vis._in_shm = None
                        orig_unload()

                    vis.unload = cleanup_unload

                    self.assertEqual(svc._vision_idle_down(), "down")
                    self.assertEqual(vis.unloads, 1)
                    self.assertIsNone(vis.proc)
                    self.assertIsNone(vis._in_shm)
                    self.assertEqual(eng.calls, [])
                    self.assertEqual(svc._vision_idle_down(), "nothing")
                    self.assertEqual(vis.unloads, 1)

    def test_release_after_encode_clears_vision_held_when_engine_dies_during_vram_restore(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        orig_vram = eng.vram
        calls = {"n": 0}

        def dying_vram(reserve_mib, timeout=120.0, device=None):
            calls["n"] += 1
            if calls["n"] == 2:
                eng.loaded = False
                raise EngineDied("engine exited during VRAM restore")
            return orig_vram(reserve_mib, timeout=timeout, device=device)

        eng.vram = dying_vram
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "die"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc.vision_held)
        self.assertIn("failed to restore engine VRAM after encoding", out.getvalue())

    def test_multiple_uncached_tool_images_share_single_start_and_release_cycle(self):
        # 3 valid uncached tool images -> 1 start, 3 encodes, 1 unload, 2 VRAM calls ([2048, 0]).
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        msgs = [
            {"role": "user", "content": "inspect all three"},
            {"role": "tool", "tool_call_id": "t1", "content": [
                {"type": "image", "source": "a.png"},
                {"type": "image", "source": "b.png"},
            ]},
            {"role": "tool", "tool_call_id": "t2", "content": [
                {"type": "image", "source": "c.png"},
            ]},
        ]
        svc._note_unreadable_tool_images(msgs)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(
            trace,
            [("vram", 2048), ("restart",), ("encode", "a.png"), ("encode", "b.png"), ("encode", "c.png"), ("unload",), ("vram", 0)],
        )
        self.assertEqual(msgs[1]["content"][0]["type"], "image")
        self.assertEqual(msgs[1]["content"][1]["type"], "image")
        self.assertEqual(msgs[2]["content"][0]["type"], "image")

        # Mixed batch with one unreadable image in the middle still uses a single start/release cycle.
        svc2, eng2, vis2, trace2 = self._make_recording(release_after_encode=True)
        orig_encode2 = vis2.encode

        def fail_second(source):
            if source == "bad.png":
                trace2.append(("encode", source))
                raise ValueError("corrupt tool image")
            return orig_encode2(source)

        vis2.encode = fail_second
        msgs2 = [
            {"role": "user", "content": "check mixed"},
            {"role": "tool", "tool_call_id": "t1", "content": [
                {"type": "image", "source": "ok1.png"},
                {"type": "image", "source": "bad.png"},
                {"type": "image", "source": "ok2.png"},
            ]},
        ]
        svc2._note_unreadable_tool_images(msgs2)
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(vis2.starts, 1)
        self.assertEqual(vis2.unloads, 1)
        self.assertEqual(eng2.calls, [2048, 0])
        self.assertEqual(
            trace2,
            [("vram", 2048), ("restart",), ("encode", "ok1.png"), ("encode", "bad.png"), ("encode", "ok2.png"), ("unload",), ("vram", 0)],
        )
        self.assertEqual(msgs2[1]["content"][0]["type"], "image")
        self.assertEqual(msgs2[1]["content"][1], {"type": "text", "text": "[image omitted: corrupt tool image]"})
        self.assertEqual(msgs2[1]["content"][2]["type"], "image")

    def test_idle_down_logs_deferred_post_encode_release_on_retry(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        vis.up = True
        svc.vision_held = True
        svc.last_image_at = time.time()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(svc._vision_idle_down(), "down")
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [0])
        self.assertIn("the image encoder stopped after deferred post-encode release", out.getvalue())
        self.assertNotIn("without a picture", out.getvalue())


if __name__ == "__main__":
    unittest.main()
