"""#5457: the web Monitor's GPU temp, Power and PCIe cards say why they have no reading (the server's gpu_note, as the
card's line "not available" and its tooltip) also when the GPU has a name - a Mac always has one - and About shows the
reason beside the name. serve/web/app.js is run in node with stand-ins for the page's helpers (no browser)."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")
MAC_NOTE = ("no GPU temperature or power reading without root (powermetrics), and an Apple Silicon GPU sits on the "
            "die, so there is no PCIe link to show; the engine's own figures are in its log")


def run_node(source: str) -> object:
    done = subprocess.run([NODE, "-e", source], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


def gpu_cards_block(text: str) -> str:
    """renderMonitor's lines from the GPU load card to the PCIe card's sparkline."""
    start = text.index("  const per = (f) =>")
    return text[start:text.index('  spark("sp-pcie"', start)]


STUBS = """
const els = {};
const $ = (id) => (els[id] ||= {id, textContent: "", innerHTML: "", title: ""});
const esc = (s) => String(s);
const fmt = (n, d = 0) => (n == null ? "–" : Number(n).toFixed(d));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));
const spark = () => {};
"""


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class GpuNote(unittest.TestCase):
    def cards(self, hw, st, eng=None):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (STUBS + function_source(app, "setMetric") +
                  f"function run(hw, st, eng, h) {{\n{gpu_cards_block(app)}\n}}\n"
                  f"run({json.dumps(hw)}, {json.dumps(st)}, {json.dumps(eng or {})}, {{}});\n"
                  "console.log(JSON.stringify(Object.fromEntries(['temp', 'power', 'pcie', 'gpu', 'vram'].map(k => "
                  "[k, [$('mv-' + k).innerHTML, $('ms-' + k).textContent, $('ms-' + k).title, $('ml-' + k).title, $('mv-' + k).title]]))));")
        return run_node(script)

    MAC_HW = {"gpu_util": 95, "gpu_mem_used": 88_000_000_000, "gpu_mem_total": 131_000_000_000, "gpu_temp": None,
              "gpu_power": None, "gpus": [{"index": 0}]}
    MAC_ST = {"gpu_name": "Apple M5 Max", "gpu_note": MAC_NOTE}

    def test_a_named_mac_gpu_explains_its_three_empty_cards(self):
        cards = self.cards(self.MAC_HW, self.MAC_ST)
        for key in ("temp", "power", "pcie"):
            value, line, tip = cards[key][:3]
            self.assertEqual(value, "–", key)
            self.assertEqual(line, "not available", key)
            self.assertEqual(tip, MAC_NOTE, key)
        self.assertEqual(cards["gpu"][1], "Apple M5 Max", "the load card keeps the GPU's name")
        self.assertEqual(cards["gpu"][2], "", "and no reason: it has a reading")

    def test_a_card_with_a_reading_or_no_note_says_nothing_more(self):
        nvidia = {"gpu_util": 50, "gpu_temp": 61, "gpu_power": 210, "gpu_power_limit": 450, "gpu_pcie_gen": 4,
                  "gpu_pcie_width": 16, "gpu_pcie_rx_mb": 12.5, "gpus": [{"index": 0}]}
        cards = self.cards(nvidia, {"gpu_name": "NVIDIA GeForce RTX 4090"}, {"expert_slots": 64})
        self.assertEqual(cards["temp"][:3], ["61<small>°C</small>", "", ""])
        self.assertEqual(cards["power"][1:3], ["of 450 W limit", ""])
        self.assertEqual(cards["pcie"][2], "")
        self.assertEqual(cards["vram"][1:3], ["64 experts cached", ""])
        quiet = self.cards({"gpu_temp": None, "gpu_power": None, "gpus": [{"index": 0}]}, {"gpu_name": "Some GPU"})
        self.assertEqual(quiet["temp"][:3], ["–", "", ""], "no note: nothing invented")

    def test_mac_vram_card_shows_engine_and_alloc_alongside_resident_in_use(self):
        gib = 1073741824
        hw = {**self.MAC_HW, "gpu_mem_used": 6 * gib, "gpu_mem_total": 12 * gib, "gpu_mem_alloc": 11 * gib}
        cards = self.cards(hw, self.MAC_ST, {"vram_used_mib": 10240, "expert_slots": 256})
        val, sub, tip, label_tip, val_tip = cards["vram"]
        self.assertEqual(val, "6.0<small>/ 12 GB</small>")
        self.assertEqual(sub, "Engine 10.0 GB · Alloc 11.0 GB · 256 experts")
        self.assertIn("In use", tip)
        self.assertIn("Alloc", tip)
        self.assertEqual(label_tip, tip)
        self.assertEqual(val_tip, tip)

        # Partial fields omit null/0 parts cleanly
        cards_alloc_only = self.cards(hw, self.MAC_ST, {})
        self.assertEqual(cards_alloc_only["vram"][1], "Alloc 11.0 GB")

    def test_missing_vram_label_or_value_does_not_stop_other_cards(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        for missing in ("ml-vram", "mv-vram"):
            stubs = STUBS.replace("=> (els[id]", f'=> id === "{missing}" ? null : (els[id]')
            script = (stubs + function_source(app, "setMetric") +
                      f"function run(hw, st, eng, h) {{\n{gpu_cards_block(app)}\n}}\n"
                      'run({gpu_temp: 61}, {}, {vram_used_mib: 1024}, {});\n'
                      'console.log(JSON.stringify($("mv-temp").innerHTML));')
            self.assertEqual(run_node(script), "61<small>°C</small>", missing)

    def test_about_shows_the_reason_beside_a_named_gpu(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (STUBS + "const rows = {}; const facts = (el, r) => { rows[el.id] = r; }; const projectionText = () => null;\n"
                  "globalThis.location = {origin: 'http://127.0.0.1:8080'};\n" + function_source(app, "renderAbout") +
                  f"renderAbout({{}}, {json.dumps(self.MAC_HW)}, {json.dumps(self.MAC_ST)});\n"
                  "console.log(JSON.stringify(rows['facts-hw'].find(r => r[0] === 'GPU')[1]));")
        self.assertEqual(run_node(script), f"Apple M5 Max, 122 GB · {MAC_NOTE}")

    SERVER_IP = "192.168.1.42"

    def _about_hw(self, st):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        return (STUBS + "const rows = {}; const facts = (el, r) => { rows[el.id] = r; }; const projectionText = () => null;\n"
                "globalThis.location = {origin: 'http://127.0.0.1:8080'};\n" + function_source(app, "renderAbout") +
                f"renderAbout({{}}, {json.dumps({})}, {json.dumps(st)});\n"
                "const row = rows['facts-hw'].find(r => r[0] === 'Server');\n"
                "console.log(JSON.stringify(row ? row[1] : null));")

    def test_about_shows_the_server_ip(self):
        cards = run_node(self._about_hw({"gpu_name": "NVIDIA GeForce RTX 4090", "server_ip": self.SERVER_IP}))
        self.assertEqual(cards, self.SERVER_IP, "the PC's real network IP, beside GPU/CPU/RAM")

    def test_about_hides_the_server_row_without_an_ip(self):
        cards = run_node(self._about_hw({"gpu_name": "NVIDIA GeForce RTX 4090"}))
        self.assertIsNone(cards, "no server_ip from an older server: the row is left out")


if __name__ == "__main__":
    unittest.main()
