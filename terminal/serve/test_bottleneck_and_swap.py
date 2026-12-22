"""serve/test_bottleneck_and_swap.py - Swap/memory-pressure telemetry, server bottleneck diagnostics,
and Monitor UI rendering (bottleneck banner + compact swap meter).

    python -m unittest terminal/serve/test_bottleneck_and_swap.py -v
"""
from __future__ import annotations

import ctypes
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")
sys.path.insert(0, str(ROOT))

from serve import prometheus, telemetry  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, diagnose_bottleneck, serve  # noqa: E402
from serve.test_prometheus import parse as parse_prometheus  # noqa: E402

GIB = 1024 ** 3


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


class SwapAndPressureTelemetry(unittest.TestCase):
    def test_read_swap_with_psutil(self):
        ps = SimpleNamespace(swap_memory=lambda: SimpleNamespace(used=2 * GIB, total=8 * GIB))
        self.assertEqual(telemetry.read_swap(ps), (2 * GIB, 8 * GIB))

    def test_read_swap_psutil_errors_and_missing_attr(self):
        for exc in (OSError("no proc"), RuntimeError("bad state")):
            ps = SimpleNamespace(swap_memory=lambda e=exc: (_ for _ in ()).throw(e))
            self.assertEqual(telemetry.read_swap(ps), (None, None))
        # Minimal fake psutil without swap_memory (like TelemetryNoDisks)
        self.assertEqual(telemetry.read_swap(SimpleNamespace()), (None, None))
        # Negative values rejected
        bad = SimpleNamespace(swap_memory=lambda: SimpleNamespace(used=-1, total=4 * GIB))
        self.assertEqual(telemetry.read_swap(bad), (None, None))

    def test_read_swap_darwin_sysctl_fallback(self):
        packed = struct.pack("<QQQII", 6 * GIB, 2 * GIB, 4 * GIB, 16384, 1)

        class FakeLib:
            def sysctlbyname(self, name, buf, size_ptr, newp, newlen):
                if name != b"vm.swapusage":
                    return -1
                ctypes.memmove(buf, packed, len(packed))
                size_ptr._obj.value = len(packed)
                return 0

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=FakeLib()), (4 * GIB, 6 * GIB))

        class FailingLib:
            def sysctlbyname(self, *args):
                return -1

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=FailingLib()), (None, None))

        class TruncatedLib:
            def sysctlbyname(self, name, buf, size_ptr, newp, newlen):
                size_ptr._obj.value = 8
                return 0

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=TruncatedLib()), (None, None))

        class RaisingLib:
            def sysctlbyname(self, *args):
                raise OSError("sysctl denied")

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=RaisingLib()), (None, None))

    def test_read_swap_linux_proc_meminfo_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "meminfo"
            p.write_text("MemTotal:       65536000 kB\nSwapTotal:       8388608 kB\nSwapFree:        6291456 kB\n",
                         encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (2 * GIB, 8 * GIB))

            # SwapFree > SwapTotal clamps used to 0
            p.write_text("SwapTotal:       1024 kB\nSwapFree:        2048 kB\n", encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (0, 1024 * 1024))

            # Malformed or missing SwapFree
            p.write_text("SwapTotal:       notanumber kB\n", encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (None, None))

        self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo="/nonexistent/meminfo"), (None, None))
        self.assertEqual(telemetry.read_swap(None, platform="win32"), (None, None))

    def test_read_memory_pressure_darwin(self):
        def make_lib(level, rc=0, size=4):
            class FakeLib:
                def sysctlbyname(self, name, out_ptr, size_ptr, newp, newlen):
                    if name != b"kern.memorystatus_vm_pressure_level" or rc != 0:
                        return -1
                    out_ptr._obj.value = level
                    size_ptr._obj.value = size
                    return 0
            return FakeLib()

        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1)), "normal")
        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(2)), "warn")
        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(4)), "critical")
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(99)))
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1, rc=-1)))
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1, size=2)))

    def test_read_memory_pressure_linux_psi(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "memory"
            p.write_text("some avg10=1.25 avg60=0.50 avg300=0.10 total=100\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
                         encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "normal")

            p.write_text("some avg10=5.00 avg60=2.00 avg300=1.00 total=200\n", encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "warn")

            p.write_text("some avg10=25.00 avg60=12.00 avg300=4.00 total=900\n", encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "critical")

            p.write_text("full avg10=50.00 avg60=12.00 avg300=4.00 total=900\n", encoding="ascii")
            self.assertIsNone(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)))

        self.assertIsNone(telemetry.read_memory_pressure(platform="linux", psi_path="/nonexistent/pressure"))
        self.assertIsNone(telemetry.read_memory_pressure(platform="win32"))

    def test_telemetry_sample_populates_swap_and_pressure_safely(self):
        t = telemetry.Telemetry.__new__(telemetry.Telemetry)
        t.gpu = SimpleNamespace(ok=lambda: False)
        t.gpus = [(0, t.gpu)]
        t.ps = SimpleNamespace(
            cpu_percent=lambda interval=None: 15.0,
            virtual_memory=lambda: SimpleNamespace(total=32 * GIB, available=16 * GIB),
            swap_memory=lambda: SimpleNamespace(used=3 * GIB, total=8 * GIB),
            disk_io_counters=lambda: None,
        )
        t.fallback = None
        t.cgroup = None
        t.quota = False
        t.extra = None
        t._disk_prev = None
        with mock.patch.object(telemetry, "read_memory_pressure", return_value="warn"):
            s = t.sample()
        self.assertEqual(s["swap_used"], 3 * GIB)
        self.assertEqual(s["swap_total"], 8 * GIB)
        self.assertEqual(s["memory_pressure"], "warn")

        # Even if helpers raise unexpectedly, sample() never crashes
        with mock.patch.object(telemetry, "read_swap", side_effect=ZeroDivisionError("boom")), \
                mock.patch.object(telemetry, "read_memory_pressure", side_effect=RuntimeError("boom")):
            s2 = t.sample()
        self.assertIsNone(s2["swap_used"])
        self.assertIsNone(s2["swap_total"])
        self.assertIsNone(s2["memory_pressure"])
        self.assertEqual(s2["cpu"], 15.0)

    def test_prometheus_exports_swap_bytes_when_present(self):
        m = {"engine": {"model": "m", "max_context": 1000},
             "live": {"state": "idle", "queued": 0},
             "totals": {"requests": 0},
             "hardware": {"ram_used": 8 * GIB, "ram_total": 32 * GIB,
                          "swap_used": 2 * GIB, "swap_total": 6 * GIB}}
        got = parse_prometheus(prometheus.render(m, prometheus.Latencies().snapshot()))
        lab = 'model_name="m"'
        self.assertEqual(got[("strata:swap_used_bytes", lab)], 2 * GIB)
        self.assertEqual(got[("strata:swap_total_bytes", lab)], 6 * GIB)

        # Absent / None: omitted cleanly
        m["hardware"]["swap_used"] = None
        m["hardware"]["swap_total"] = None
        got2 = parse_prometheus(prometheus.render(m, prometheus.Latencies().snapshot()))
        self.assertNotIn(("strata:swap_used_bytes", lab), got2)
        self.assertNotIn(("strata:swap_total_bytes", lab), got2)


class DiagnoseBottleneckTests(unittest.TestCase):
    def test_unloaded_takes_highest_precedence(self):
        d = diagnose_bottleneck(
            {"state": "unloaded", "queued": 3},
            {"swap_used": 8 * GIB, "ram_used": 31 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"},
            {},
        )
        self.assertEqual(d["code"], "unloaded")
        self.assertEqual(d["severity"], "ok")
        self.assertIn("unloaded", d["summary"].lower())
        self.assertEqual(d["details"]["queued"], 3)

    def test_swap_pressure_critical_active_and_idle(self):
        hw_crit_pressure = {"swap_used": 1 * GIB, "ram_used": 28 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"}
        d_act = diagnose_bottleneck({"state": "generating", "tok_s": 12.0}, hw_crit_pressure, {})
        self.assertEqual((d_act["code"], d_act["severity"]), ("swap_pressure", "critical"))
        self.assertIn("concurrency", d_act["summary"].lower())

        d_idle = diagnose_bottleneck({"state": "idle"}, hw_crit_pressure, {})
        self.assertEqual((d_idle["code"], d_idle["severity"]), ("swap_pressure", "warn"))

        # Swap >= 4 GiB and RAM >= 85% triggers critical even without OS pressure signal
        hw_swap_ram = {"swap_used": 4 * GIB, "ram_used": 28 * GIB, "ram_total": 32 * GIB, "memory_pressure": None}
        d_sr_act = diagnose_bottleneck({"state": "reading", "prompt_tokens": 500}, hw_swap_ram, {})
        self.assertEqual((d_sr_act["code"], d_sr_act["severity"]), ("swap_pressure", "critical"))
        d_sr_idle = diagnose_bottleneck({"state": "idle"}, hw_swap_ram, {})
        self.assertEqual((d_sr_idle["code"], d_sr_idle["severity"]), ("swap_pressure", "warn"))

    def test_swap_pressure_warn_and_upgrades(self):
        # Idle with mild swap (normal pressure) does NOT alarm
        hw_mild = {"swap_used": int(2.5 * GIB), "ram_used": int(26.5 * GIB), "ram_total": 32 * GIB, "memory_pressure": "normal"}
        self.assertEqual(diagnose_bottleneck({"state": "idle"}, hw_mild, {})["code"], "idle")

        # Idle with OS warn pressure DOES alarm as warn
        hw_os_warn = {"swap_used": int(0.5 * GIB), "ram_used": 20 * GIB, "ram_total": 32 * GIB, "memory_pressure": "warn"}
        d_os = diagnose_bottleneck({"state": "idle"}, hw_os_warn, {})
        self.assertEqual((d_os["code"], d_os["severity"]), ("swap_pressure", "warn"))

        # Active with mild swap + RAM >= 80%: warn
        d_act = diagnose_bottleneck({"state": "generating", "tok_s": 15.0}, hw_mild, {})
        self.assertEqual((d_act["code"], d_act["severity"]), ("swap_pressure", "warn"))

        # Active with mild swap + RAM unknown (None): warn
        hw_no_ram = {"swap_used": int(2.5 * GIB)}
        d_noram = diagnose_bottleneck({"state": "generating", "tok_s": 15.0}, hw_no_ram, {})
        self.assertEqual((d_noram["code"], d_noram["severity"]), ("swap_pressure", "warn"))

        # Upgraded to critical when active + disk_read >= 100 MB/s
        d_disk = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 80.0},
                                     {**hw_mild, "disk_read_mb": 120.0}, {})
        self.assertEqual((d_disk["code"], d_disk["severity"]), ("swap_pressure", "critical"))

        # Upgraded to critical when generating + tok_s < 6.0
        d_slow = diagnose_bottleneck({"state": "generating", "tok_s": 4.2}, hw_mild, {})
        self.assertEqual((d_slow["code"], d_slow["severity"]), ("swap_pressure", "critical"))

        # High swap but low RAM (< 80%) and normal pressure: not swap_pressure
        hw_low_ram = {"swap_used": 5 * GIB, "ram_used": 16 * GIB, "ram_total": 32 * GIB, "memory_pressure": "normal"}
        self.assertEqual(diagnose_bottleneck({"state": "generating", "tok_s": 25.0}, hw_low_ram, {})["code"], "healthy")

    def test_queue_wait(self):
        # Single-slot generating with 1 queued
        d1 = diagnose_bottleneck({"state": "generating", "queued": 1, "tok_s": 20.0}, {}, {})
        self.assertEqual((d1["code"], d1["severity"]), ("queue_wait", "warn"))
        self.assertIn("1", d1["summary"])

        # Idle with queued > 0
        d2 = diagnose_bottleneck({"state": "idle", "queued": 2}, {}, {})
        self.assertEqual((d2["code"], d2["severity"]), ("queue_wait", "warn"))
        self.assertIn("2", d2["summary"])

        # Parallel batch=4 with queued=1, waiting=0 does NOT report queue_wait
        d3 = diagnose_bottleneck({"state": "generating", "queued": 1, "waiting": 0, "parallel": 4, "tok_s": 30.0}, {}, {})
        self.assertEqual(d3["code"], "healthy")

        # Parallel batch=4 with waiting=2 DOES report queue_wait
        d4 = diagnose_bottleneck({"state": "generating", "queued": 0, "waiting": 2, "parallel": 4, "tok_s": 30.0}, {}, {})
        self.assertEqual((d4["code"], d4["severity"]), ("queue_wait", "warn"))
        self.assertIn("2", d4["summary"])

    def test_idle(self):
        d = diagnose_bottleneck({"state": "idle", "queued": 0}, {"ram_used": 10 * GIB, "ram_total": 32 * GIB}, {})
        self.assertEqual(d["code"], "idle")
        self.assertEqual(d["severity"], "ok")
        self.assertEqual(d["summary"], "Engine idle and ready.")

    def test_ssd_cold_experts(self):
        # Generating slow with high SSD read and low GPU util
        d_gen = diagnose_bottleneck({"state": "generating", "tok_s": 5.5},
                                    {"disk_read_mb": 220.0, "gpu_util": 40}, {})
        self.assertEqual((d_gen["code"], d_gen["severity"]), ("ssd_cold_experts", "warn"))
        self.assertIn("220", d_gen["summary"])
        self.assertIn("40%", d_gen["summary"])

        # Reading slow with high SSD read and GPU util None
        d_read = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 25.0, "prompt_total": 8192, "reused": 0},
                                     {"disk_read_mb": 300.0, "gpu_util": None}, {})
        self.assertEqual((d_read["code"], d_read["severity"]), ("ssd_cold_experts", "warn"))

        # High GPU util (>= 65) means not SSD-starved
        d_fast_gpu = diagnose_bottleneck({"state": "generating", "tok_s": 5.5},
                                         {"disk_read_mb": 220.0, "gpu_util": 80}, {})
        self.assertEqual(d_fast_gpu["code"], "healthy")

        # Good decode speed (>= 10 tok/s) means not bottlenecked
        d_fast_tok = diagnose_bottleneck({"state": "generating", "tok_s": 12.0},
                                         {"disk_read_mb": 220.0, "gpu_util": 40}, {})
        self.assertEqual(d_fast_tok["code"], "healthy")

    def test_cold_prefill(self):
        d = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 2048, "prompt_total": 8192, "reused": 0, "prefill_tok_s_mean": 120.0},
            {"gpu_util": 85},
            {},
        )
        self.assertEqual((d["code"], d["severity"]), ("cold_prefill", "warn"))
        self.assertIn("2,048 / 8,192", d["summary"])
        self.assertIn("0%", d["summary"])

        # Falls back to prompt_tokens when prompt_total is missing
        d_fb = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 1000, "prompt_tokens": 6000, "reused": 1000},
            {},
            {},
        )
        self.assertEqual(d_fb["code"], "cold_prefill")
        self.assertIn("17%", d_fb["summary"])

        # 50% or more cached -> NOT cold_prefill
        d_warm = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 5000, "prompt_total": 10000, "reused": 5000, "prefill_tok_s_mean": 200.0},
            {"gpu_util": 90},
            {},
        )
        self.assertEqual(d_warm["code"], "healthy")

        # Short prompt (< 4096) -> NOT cold_prefill
        d_short = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 512, "prompt_total": 2048, "reused": 0, "prefill_tok_s_mean": 200.0},
            {},
            {},
        )
        self.assertEqual(d_short["code"], "healthy")

    def test_healthy_and_edge_cases(self):
        d_gen = diagnose_bottleneck({"state": "generating", "tok_s": 42.3}, {"gpu_util": 94}, {})
        self.assertEqual((d_gen["code"], d_gen["severity"]), ("healthy", "ok"))
        self.assertIn("42.3 tok/s", d_gen["summary"])
        self.assertIn("GPU 94%", d_gen["summary"])

        d_read = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 450.0, "prompt_total": 512}, {}, {})
        self.assertEqual((d_read["code"], d_read["severity"]), ("healthy", "ok"))
        self.assertIn("450 tok/s", d_read["summary"])

        # Hostile/empty/weird inputs never raise
        d_weird = diagnose_bottleneck(
            {"state": "generating", "tok_s": float("nan"), "queued": -5, "prompt_total": True},
            {"ram_used": 100, "ram_total": 0, "swap_used": -10, "disk_read_mb": float("inf"),
             "gpu_util": -1, "memory_pressure": "bogus"},
            None,
        )
        self.assertEqual((d_weird["code"], d_weird["severity"]), ("healthy", "ok"))
        self.assertIsNone(d_weird["details"]["ram_pct"])
        self.assertIsNone(d_weird["details"]["swap_gib"])
        self.assertIsNone(d_weird["details"]["disk_read_mb"])
        self.assertIsNone(d_weird["details"]["memory_pressure"])
        self.assertEqual(d_weird["details"]["queued"], 0)
        self.assertEqual(diagnose_bottleneck(None, None, None)["code"], "idle")

        # Precedence: swap_pressure beats queue_wait
        d_prec = diagnose_bottleneck(
            {"state": "generating", "queued": 2, "tok_s": 5.0},
            {"swap_used": 6 * GIB, "ram_used": 30 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"},
            {},
        )
        self.assertEqual(d_prec["code"], "swap_pressure")


class LiveEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.hw_now = {
            "ram_used": 12 * GIB,
            "ram_total": 32 * GIB,
            "swap_used": 1 * GIB,
            "swap_total": 4 * GIB,
            "memory_pressure": "normal",
            "gpu_util": 10,
            "disk_read_mb": 0.0,
        }
        cls.svc.telemetry = SimpleNamespace(
            snapshot=lambda: {"now": dict(cls.hw_now), "history": {}, "static": {"psutil": True}}
        )
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get_json(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_metrics_and_status_expose_bottleneck_and_swap(self):
        code_m, metrics = self.get_json("/metrics")
        code_s, status = self.get_json("/status")
        self.assertEqual(code_m, 200)
        self.assertEqual(code_s, 200)
        self.assertEqual(metrics["bottleneck"]["code"], "idle")
        self.assertEqual(status["bottleneck"], metrics["bottleneck"])
        self.assertEqual(metrics["hardware"]["swap_used"], 1 * GIB)
        self.assertEqual(metrics["hardware"]["swap_total"], 4 * GIB)
        self.assertEqual(metrics["hardware"]["memory_pressure"], "normal")

        # Prometheus scrape includes swap gauges
        req = urllib.request.Request(self.base + "/metrics", headers={"Accept": "text/plain"})
        with urllib.request.urlopen(req, timeout=10) as r:
            prom = parse_prometheus(r.read().decode("utf-8"))
        names = {k[0]: v for k, v in prom.items()}
        self.assertEqual(names["strata:swap_used_bytes"], 1 * GIB)
        self.assertEqual(names["strata:swap_total_bytes"], 4 * GIB)

        # Severe memory pressure surfaces on both /metrics and /status even while idle
        prev = dict(self.hw_now)
        try:
            self.hw_now.update(ram_used=30 * GIB, swap_used=5 * GIB, memory_pressure="critical")
            _, metrics2 = self.get_json("/metrics")
            _, status2 = self.get_json("/status")
            self.assertEqual(metrics2["bottleneck"]["code"], "swap_pressure")
            self.assertEqual(metrics2["bottleneck"]["severity"], "warn")
            self.assertEqual(status2["bottleneck"], metrics2["bottleneck"])
        finally:
            self.hw_now.clear()
            self.hw_now.update(prev)


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorWebUi(unittest.TestCase):
    def run_dom(self, body: str):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (
            "const els = {};\n"
            "const $ = (id) => (els[id] ||= {id, hidden: false, textContent: '', dataset: {}, style: {}});\n"
            "const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toFixed(d));\n"
            "const gb = (b, d = 1) => (b == null ? '–' : fmt(b / 1073741824, d));\n"
            + function_source(app, "renderBottleneck")
            + function_source(app, "renderSwap")
            + body
        )
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        return json.loads(done.stdout)

    def test_render_bottleneck_states(self):
        got = self.run_dom("""
const out = {};
renderBottleneck(null);
out.null = {hidden: $('bottleneck-banner').hidden, sev: $('bottleneck-banner').dataset.severity, text: $('bottleneck-text').textContent};
renderBottleneck({code: 'idle', severity: 'ok', summary: 'Engine idle and ready.'});
out.idle = {hidden: $('bottleneck-banner').hidden, text: $('bottleneck-text').textContent};
renderBottleneck({code: 'swap_pressure', severity: 'critical', summary: 'Severe memory pressure.'});
out.crit = {hidden: $('bottleneck-banner').hidden, sev: $('bottleneck-banner').dataset.severity, text: $('bottleneck-text').textContent};
renderBottleneck({code: 'cold_prefill', severity: 'warn', summary: 'Cold prefill (2,048 / 8,192 tokens, 0% cached).'});
out.warn = {hidden: $('bottleneck-banner').hidden, sev: $('bottleneck-banner').dataset.severity, text: $('bottleneck-text').textContent};
renderBottleneck({code: 'healthy', severity: 'ok', summary: 'Generating at 40.0 tok/s · GPU 90%.'});
out.ok = {hidden: $('bottleneck-banner').hidden, sev: $('bottleneck-banner').dataset.severity, text: $('bottleneck-text').textContent};
renderBottleneck({code: 'healthy', severity: 'ok', summary: ''});
out.empty = {hidden: $('bottleneck-banner').hidden};
console.log(JSON.stringify(out));
""")
        self.assertTrue(got["null"]["hidden"])
        self.assertTrue(got["idle"]["hidden"])
        self.assertEqual(got["crit"], {"hidden": False, "sev": "critical", "text": "Severe memory pressure."})
        self.assertEqual(got["warn"], {"hidden": False, "sev": "warn", "text": "Cold prefill (2,048 / 8,192 tokens, 0% cached)."})
        self.assertEqual(got["ok"], {"hidden": False, "sev": "ok", "text": "Generating at 40.0 tok/s · GPU 90%."})
        self.assertTrue(got["empty"]["hidden"])

    def test_render_swap_states(self):
        got = self.run_dom(f"""
const GIB = {GIB};
const out = {{}};
const snap = () => ({{
  rowHidden: $('swap-row').hidden,
  progHidden: $('swap-progress').hidden,
  text: $('swap-text').textContent,
  width: $('swap-bar').style.width,
  tone: $('swap-progress').dataset.tone,
}});
renderSwap({{swap_used: null, swap_total: null}});
out.missing = snap();
renderSwap({{swap_used: 0, swap_total: 0}});
out.zero = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.normal = snap();
renderSwap({{swap_used: 2.5 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.warnSwap = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'warn'}});
out.warnPressure = snap();
renderSwap({{swap_used: 4.5 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.dangerSwap = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'critical'}});
out.dangerPressure = snap();
console.log(JSON.stringify(out));
""")
        self.assertTrue(got["missing"]["rowHidden"])
        self.assertTrue(got["missing"]["progHidden"])
        self.assertTrue(got["zero"]["rowHidden"])
        self.assertTrue(got["zero"]["progHidden"])
        self.assertEqual(got["normal"], {"rowHidden": False, "progHidden": False, "text": "1.0 / 8.0 GB", "width": "12.5%", "tone": ""})
        self.assertEqual(got["warnSwap"]["tone"], "warn")
        self.assertEqual(got["warnSwap"]["text"], "2.5 / 8.0 GB")
        self.assertEqual(got["warnPressure"]["tone"], "warn")
        self.assertEqual(got["warnPressure"]["text"], "1.0 / 8.0 GB · warn pressure")
        self.assertEqual(got["dangerSwap"]["tone"], "danger")
        self.assertEqual(got["dangerPressure"]["tone"], "danger")
        self.assertEqual(got["dangerPressure"]["text"], "1.0 / 8.0 GB · critical pressure")

    def test_markup_css_tokens_and_js_syntax(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        css = (WEB / "app.css").read_text(encoding="utf-8")
        tokens = (WEB / "tokens.css").read_text(encoding="utf-8")
        self.assertIn('id="bottleneck-banner"', html)
        self.assertIn('id="bottleneck-text"', html)
        self.assertLess(html.index('id="state-progress"'), html.index('id="bottleneck-banner"'))
        self.assertIn('id="swap-row"', html)
        self.assertIn('id="swap-text"', html)
        self.assertIn('id="swap-progress"', html)
        self.assertIn('id="swap-bar"', html)
        self.assertLess(html.index('id="ram-progress"'), html.index('id="swap-row"'))
        self.assertLess(html.index('id="swap-progress"'), html.index('id="temp-text"'))

        # Every --st-* var referenced by .bottleneck-banner rules must exist in tokens.css
        start = css.index(".bottleneck-banner")
        end = css.index(".metrics {", start)
        for var in re.findall(r"var\((--[a-z0-9-]+)\)", css[start:end]):
            self.assertIn(f"{var}:", tokens, f"CSS variable {var} missing from tokens.css")

        check = subprocess.run([NODE, "--check", str(WEB / "app.js")], capture_output=True, text=True, timeout=30)
        self.assertEqual(check.returncode, 0, check.stderr)


if __name__ == "__main__":
    unittest.main()
