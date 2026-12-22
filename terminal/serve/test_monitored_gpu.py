"""#4640: on a PC with two AMD cards, an "Automatic" start (or the person's own HIP_VISIBLE_DEVICES) ran the engine on card 1 while the
Monitor and the benchmark export read card 0, an idle card beside it. The Monitor's card now follows the engine's visible devices when the
config names no card; a config that names cards keeps them; an environment that does not say clearly leaves card 0.

    python -m pytest serve/test_monitored_gpu.py
"""
from __future__ import annotations

import ctypes
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server, telemetry


def amd_tree(d):
    """Two AMD cards as KFD numbers them (the CPU node skipped): HIP 0 is idle (renderD129), HIP 1 runs the engine (renderD128)."""
    nodes = Path(d) / "class/kfd/kfd/topology/nodes"
    for n, props in ((0, "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\ndrm_render_minor 0\n"),
                     (1, "simd_count 60\ngfx_target_version 90006\ndrm_render_minor 129\n"),
                     (2, "simd_count 128\ngfx_target_version 120001\ndrm_render_minor 128\n")):
        (nodes / str(n)).mkdir(parents=True)
        (nodes / str(n) / "properties").write_text(props)
    for minor, name, busy, used in ((129, "AMD Radeon Instinct MI50", 0, 1 << 30), (128, "AMD Radeon AI PRO R9700", 97, 20 << 30)):
        dev = Path(d) / f"class/drm/renderD{minor}/device"
        (dev / "hwmon" / "hwmon1").mkdir(parents=True)
        (dev / "gpu_busy_percent").write_text(f"{busy}\n")
        (dev / "mem_info_vram_used").write_text(f"{used}\n")
        (dev / "mem_info_vram_total").write_text(f"{32 << 30}\n")
        (dev / "product_name").write_text(name + "\n")


class MonitoredGpu(unittest.TestCase):
    def test_the_engine_s_visible_card_when_the_config_names_none(self):
        self.assertEqual(server.monitored_gpu([], {"HIP_VISIBLE_DEVICES": "1"}, "hip"), 1)
        self.assertEqual(server.monitored_gpu([], {"HIP_VISIBLE_DEVICES": "2,0"}, "hip"), 2)

    def test_the_config_s_cards_win(self):
        self.assertEqual(server.monitored_gpu([3, 1], {"HIP_VISIBLE_DEVICES": "1"}, "hip"), 3)

    def test_an_unclear_environment_leaves_card_0(self):
        for env, backend in (({}, "hip"), (None, "hip"), ({"HIP_VISIBLE_DEVICES": "GPU-abc"}, "hip"), ({"HIP_VISIBLE_DEVICES": "1,1"}, "hip"),
                             ({"CUDA_VISIBLE_DEVICES": "1"}, "cuda"),          # CUDA's own order is not the bus order the readers use
                             ({"HIP_VISIBLE_DEVICES": "1"}, "vulkan")):
            self.assertEqual(server.monitored_gpu([], env, backend), 0, (env, backend))
        self.assertEqual(server.monitored_gpu([], {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, "cuda"), 1)

    def test_the_monitor_reads_the_card_the_engine_runs_on(self):
        with tempfile.TemporaryDirectory() as d:
            amd_tree(d)
            with mock.patch.object(telemetry, "SYSFS", d):
                index = server.monitored_gpu([], {"HIP_VISIBLE_DEVICES": "1"}, "hip")
                reader = telemetry.gpu_reader(index, amd=True)
                self.assertIn("R9700", reader.name())
                self.assertEqual(reader.read()["util"], 97)
                self.assertIn("MI50", telemetry.gpu_reader(0, amd=True).name(), "card 0 is the idle one the Monitor used to read")

    def test_the_server_sets_its_card_through_monitored_gpu(self):
        src = Path(server.__file__).read_text(encoding="utf-8")
        self.assertIn('svc.gpu_index = monitored_gpu(gpu_list(cfg), env if a.engine == "strata" else None, cfg.get("backend"))', src)


class _FakeNvmlLib:
    """Minimal NVML ctypes stub mapping PCI bus IDs to physical NVML GPU indices."""

    def __init__(self, bdf_to_index: dict[bytes, int]):
        self._map = {k.lower(): v for k, v in bdf_to_index.items()}
        self._handles = {idx + 100: idx for idx in bdf_to_index.values()}

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetHandleByPciBusId_v2(self, pci_arg, out_handle):
        raw = pci_arg.value if isinstance(pci_arg, ctypes.c_char_p) else pci_arg
        if not isinstance(raw, (bytes, bytearray)):
            return 2
        idx = self._map.get(bytes(raw).lower())
        if idx is None:
            return 6  # NVML_ERROR_NOT_FOUND
        ctypes.cast(out_handle, ctypes.POINTER(ctypes.c_void_p)).contents.value = idx + 100
        return 0

    def nvmlDeviceGetIndex(self, handle, out_index):
        hval = handle.value if isinstance(handle, ctypes.c_void_p) else handle
        idx = self._handles.get(hval)
        if idx is None:
            return 2
        ctypes.cast(out_index, ctypes.POINTER(ctypes.c_uint)).contents.value = idx
        return 0


class _FakeGpuReader:
    def __init__(self, index: int, name: str, util: int, free_mib: int):
        self.index = index
        self._name = name
        self._util = util
        self._free_mib = free_mib

    def ok(self):
        return True

    def name(self):
        return self._name

    def read(self):
        total = 24 << 30
        used = total - (self._free_mib << 20)
        return {"util": self._util, "mem_used": used, "mem_total": total, "temp": 55, "power": 120.0}


class PciBusIdGpuSync(unittest.TestCase):
    def test_nvml_pci_bus_id_resolution_and_edge_cases(self):
        fake_lib = _FakeNvmlLib({b"0000:01:00.0": 0, b"0000:b8:00.0": 3, b"0000:c1:00.0": 5})
        with mock.patch.object(telemetry, "_load_nvml", return_value=fake_lib):
            self.assertEqual(telemetry.nvml_index_for_pci_bus_id("0000:b8:00.0"), 3)
            self.assertEqual(telemetry.nvml_index_for_pci_bus_id(" 0000:B8:00.0 "), 3)
            self.assertIsNone(telemetry.nvml_index_for_pci_bus_id("0000:ff:00.0"))
            self.assertIsNone(telemetry.nvml_index_for_pci_bus_id(""))
            self.assertIsNone(telemetry.nvml_index_for_pci_bus_id("0000:b8:00.\u2603"))
            self.assertEqual(telemetry.pci_bus_ids_to_gpu_indices("0000:b8:00.0"), [3])
            self.assertEqual(
                telemetry.pci_bus_ids_to_gpu_indices("0000:b8:00.0, 0000:01:00.0, 0000:b8:00.0"),
                [3, 0],
            )
            # All-or-nothing when any BDF cannot be resolved
            self.assertEqual(telemetry.pci_bus_ids_to_gpu_indices("0000:b8:00.0,0000:ff:00.0"), [])
            # AMD backend returns [] (HIP uses KFD order, not NVML)
            self.assertEqual(telemetry.pci_bus_ids_to_gpu_indices("0000:b8:00.0", amd=True), [])
            self.assertEqual(telemetry.pci_bus_ids_to_gpu_indices(" , "), [])

        with mock.patch.object(telemetry, "_load_nvml", return_value=None):
            self.assertIsNone(telemetry.nvml_index_for_pci_bus_id("0000:b8:00.0"))
            self.assertEqual(telemetry.pci_bus_ids_to_gpu_indices("0000:b8:00.0"), [])

    def test_sync_gpu_updates_free_vram_telemetry_helpers_and_lazy_ensure_loaded(self):
        fake_lib = _FakeNvmlLib({b"0000:01:00.0": 0, b"0000:b8:00.0": 3, b"0000:c1:00.0": 5})
        readers = {
            0: _FakeGpuReader(0, "GPU-0 Idle", util=1, free_mib=1000),
            1: _FakeGpuReader(1, "GPU-1 Helper", util=12, free_mib=8000),
            3: _FakeGpuReader(3, "GPU-3 Active", util=88, free_mib=18000),
            5: _FakeGpuReader(5, "GPU-5 Peer", util=44, free_mib=14000),
        }

        class _LazyEngine(server.MockEngine):
            def __init__(self, tok):
                super().__init__(tok, "ok")
                self.info = {}
                self.unloaded = True
                self._alive = False

            def alive(self):
                return self._alive

            def restart(self):
                self._alive = True
                self.unloaded = False
                self.info = {"gpu_pci": "0000:b8:00.0", "engine": "0.1.66"}

        tok = server.ByteTokenizer()
        eng = _LazyEngine(tok)
        svc = server.Service(eng, tok, server.ChatTemplate(Path(server.__file__).with_name("chat_template.jinja")))
        svc.gpu_index = 0
        svc.gpu_indices = [0]
        svc.backend = "cuda"
        svc._helper_gpus = [1]

        with mock.patch.object(telemetry, "_load_nvml", return_value=fake_lib), \
                mock.patch.object(telemetry, "monitor_reader", side_effect=lambda i, amd=False: readers[i]), \
                mock.patch.object(telemetry, "gpu_reader", side_effect=lambda i, amd=False: readers[i]):
            svc.start_telemetry()
            self.addCleanup(svc.telemetry.close)
            self.assertEqual(svc.gpu_index, 0)
            self.assertEqual(svc.free_vram_mib(), 1000)
            self.assertEqual(svc.telemetry.snapshot()["static"]["gpu_name"], "GPU-0 Idle")

            # Lazy ensure_loaded() restarts engine -> INFO gpu_pci=0000:b8:00.0 -> syncs GPU 3 + helper GPU 1
            svc.ensure_loaded()
            self.assertEqual(svc.gpu_index, 3)
            self.assertEqual(svc.gpu_indices, [3, 1])
            self.assertEqual(svc.free_vram_mib(), 18000)
            snap = svc.telemetry.snapshot()
            self.assertEqual(snap["static"]["gpu_name"], "GPU-3 Active + GPU-1 Helper")
            self.assertEqual(snap["static"]["gpu_count"], 2)
            sample = svc.telemetry.sample()
            self.assertEqual([g["index"] for g in sample["gpus"]], [3, 1])
            self.assertEqual(sample["gpus"][0]["util"], 88)

            # No-op _sync_gpu_from_engine() when already aligned must NOT invoke telemetry.set_gpus()
            with mock.patch.object(svc.telemetry, "set_gpus", wraps=svc.telemetry.set_gpus) as spy_set:
                self.assertFalse(svc._sync_gpu_from_engine())
                spy_set.assert_not_called()

            # Multi-child ReplicaEngine collects gpu_pci across replicas in order without duplicates
            rep = SimpleNamespace(engines=[
                SimpleNamespace(info={"gpu_pci": "0000:b8:00.0"}),
                SimpleNamespace(info={"gpu_pci": "0000:c1:00.0,0000:b8:00.0"}),
            ])
            self.assertEqual(svc._engine_gpu_pcis(rep), "0000:b8:00.0,0000:c1:00.0")
            self.assertTrue(svc._sync_gpu_from_engine(rep, helper_cards=[], backend="cuda"))
            self.assertEqual(svc.gpu_index, 3)
            self.assertEqual(svc.gpu_indices, [3, 5])

            # Partial ReplicaEngine (one child missing gpu_pci) is all-or-nothing -> returns "" and preserves indices
            partial_rep = SimpleNamespace(engines=[
                SimpleNamespace(info={"gpu_pci": "0000:01:00.0"}),
                SimpleNamespace(info={"engine": "0.1.66"}),
            ])
            self.assertEqual(svc._engine_gpu_pcis(partial_rep), "")
            with mock.patch.object(svc.telemetry, "set_gpus", wraps=svc.telemetry.set_gpus) as spy_set:
                self.assertFalse(svc._sync_gpu_from_engine(partial_rep, helper_cards=[], backend="cuda"))
                spy_set.assert_not_called()
            self.assertEqual((svc.gpu_index, svc.gpu_indices), (3, [3, 5]))

    def test_telemetry_set_gpus_purges_stale_state_and_discards_inflight_sample(self):
        in_read = threading.Event()
        release_read = threading.Event()
        gate_next = [False]

        class _GatedReader(_FakeGpuReader):
            def read(self):
                if gate_next[0]:
                    gate_next[0] = False
                    in_read.set()
                    release_read.wait(timeout=5.0)
                return super().read()

        r0 = _GatedReader(0, "GPU-0 Old", util=7, free_mib=1000)
        r3 = _FakeGpuReader(3, "GPU-3 New", util=91, free_mib=18000)
        readers = {0: r0, 3: r3}

        with mock.patch.object(telemetry, "monitor_reader", side_effect=lambda i, amd=False: readers[i]):
            tel = telemetry.Telemetry(gpu_index=0, gpu_indices=[0])
            self.addCleanup(tel.close)
            # Wait for initial GPU-0 sample to land in now + history
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = tel.snapshot()
                if snap["now"].get("gpu_util") == 7 and snap["history"].get("gpu_util"):
                    break
                time.sleep(0.01)
            self.assertEqual(tel.snapshot()["now"].get("gpu_util"), 7)
            self.assertEqual(tel.snapshot()["history"]["gpu_util"][-1], 7)

            # Force the next _loop() iteration to pause inside GPU-0's read()
            gate_next[0] = True
            self.assertTrue(in_read.wait(timeout=3.0), "expected sampler to enter gated GPU-0 read")

            # Rebind to GPU-3 while GPU-0's sample is still in-flight!
            tel.set_gpus(3, [3])
            mid = tel.snapshot()
            self.assertEqual(mid["static"]["gpu_name"], "GPU-3 New")
            self.assertNotIn("gpu_util", mid["now"])
            self.assertNotIn("gpu_mem_used", mid["now"])
            self.assertNotIn("gpus", mid["now"])
            self.assertNotIn("gpu_pcie_bottleneck", mid["now"])
            self.assertEqual(mid["history"].get("gpu_util", []), [])

            # Release GPU-0's stale in-flight sample: _loop() must discard it (never re-populate 7)
            # and immediately sample GPU-3 (91) without waiting 1 s.
            release_read.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                snap = tel.snapshot()
                if snap["now"].get("gpu_util") == 91:
                    break
                time.sleep(0.01)
            after = tel.snapshot()
            self.assertEqual(after["now"].get("gpu_util"), 91)
            self.assertNotIn(7, after["history"].get("gpu_util", []))
            self.assertIn(91, after["history"].get("gpu_util", []))

    def test_sync_gpu_noop_when_gpu_pci_missing_or_nvml_unavailable_or_split(self):
        tok = server.ByteTokenizer()
        eng = server.MockEngine(tok, "ok")
        eng.info = {"engine": "0.1.65"}  # older engine without gpu_pci
        svc = server.Service(eng, tok, server.ChatTemplate(Path(server.__file__).with_name("chat_template.jinja")))
        svc.gpu_index = 2
        svc.gpu_indices = [2]
        svc.backend = "cuda"

        self.assertFalse(svc._sync_gpu_from_engine())
        self.assertEqual((svc.gpu_index, svc.gpu_indices), (2, [2]))

        # Present gpu_pci but NVML unavailable -> preserve pre-launch gpu_index/gpu_indices
        eng.info["gpu_pci"] = "0000:b8:00.0"
        with mock.patch.object(telemetry, "_load_nvml", return_value=None):
            self.assertFalse(svc._sync_gpu_from_engine())
        self.assertEqual((svc.gpu_index, svc.gpu_indices), (2, [2]))

        # Split engine preserves its explicit decode_gpu/prefill_gpu assignment
        split_eng = SimpleNamespace(split_engine=True, info={"gpu_pci": "0000:b8:00.0"})
        fake_lib = _FakeNvmlLib({b"0000:b8:00.0": 3})
        with mock.patch.object(telemetry, "_load_nvml", return_value=fake_lib):
            self.assertFalse(svc._sync_gpu_from_engine(split_eng))
        self.assertEqual((svc.gpu_index, svc.gpu_indices), (2, [2]))


if __name__ == "__main__":
    unittest.main()
