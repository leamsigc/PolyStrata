"""Monitor Recent requests card header badge: token-weighted average decode speed.

Runs serve/web/app.js's renderReqAvg() and renderMonitor()'s #req-avg update block under node with stand-ins (no browser,
no network) and checks that the badge markup, CSS, and display-only JS contract stay intact.

    python3 -m unittest terminal/serve/test_web_monitor_req_avg.py -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def run_node(source: str) -> object:
    done = subprocess.run([NODE, "-e", source], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    """One top-level function of a browser script, by its opening line to its closing brace in column 0."""
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def req_avg_update_block(text: str) -> str:
    """The lines of renderMonitor after req-totals that update #req-avg."""
    anchor = '  $("req-totals").textContent = renderTotals(totals);\n'
    start = text.index(anchor) + len(anchor)
    end = text.index("\n}\n", start)
    return text[start:end]


STUBS = (
    "const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toFixed(d));\n"
)


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class ReqAvgBadge(unittest.TestCase):
    def eval_avg(self, totals_js: str):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (
            STUBS
            + function_source(app, "renderReqAvg")
            + f"console.log(JSON.stringify(renderReqAvg({totals_js})));"
        )
        return run_node(script)

    def render_badge(self, totals_list_js: str):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        block = req_avg_update_block(app)
        script = (
            STUBS
            + "const els = {};\n"
            + "const $ = (id) => (els[id] ||= {id, hidden: true, textContent: '', title: ''});\n"
            + function_source(app, "renderReqAvg")
            + f"function applyTotals(totals) {{\n{block}\n}}\n"
            + f"const out = [];\nfor (const totals of {totals_list_js}) {{\n"
            + "  applyTotals(totals);\n"
            + "  const el = $('req-avg');\n"
            + "  out.push({hidden: el.hidden, text: el.textContent, title: el.title});\n"
            + "}\nconsole.log(JSON.stringify(out));"
        )
        return run_node(script)

    def test_normal_multi_request_totals(self):
        totals = {
            "requests": 12,
            "prompt_tokens": 90000,
            "reused": 5000,
            "output_tokens": 40000,
            "prompt_ms": 120000.0,
            "decode_ms": 1000000.0,
        }
        want_text = "Avg 40.0 tok/s"
        want_title = (
            "Token-weighted average decode speed across 12 requests "
            "(40000 tokens in 1000.0 s) · Prefill avg 708 tok/s"
        )
        got = self.eval_avg(json.dumps(totals))
        self.assertEqual(got, {"text": want_text, "title": want_title})

        [badge] = self.render_badge(json.dumps([totals]))
        self.assertEqual(badge, {"hidden": False, "text": want_text, "title": want_title})

    def test_missing_empty_zero_negative_and_nan_totals_stay_hidden(self):
        bad_cases_js = (
            "[null, undefined, {}, "
            "{requests: 0, output_tokens: 100, decode_ms: 1000}, "
            "{requests: 2, output_tokens: 100, decode_ms: 0}, "
            "{requests: 2, output_tokens: 0, decode_ms: 1000}, "
            "{requests: 2, output_tokens: 100, decode_ms: -1}, "
            "{requests: -1, output_tokens: 100, decode_ms: 1000}, "
            "{requests: 2, output_tokens: -5, decode_ms: 1000}, "
            "{requests: NaN, output_tokens: 100, decode_ms: 1000}, "
            "{requests: 2, output_tokens: NaN, decode_ms: 1000}, "
            "{requests: 2, output_tokens: 100, decode_ms: NaN}, "
            "{requests: 2, output_tokens: 1e308, decode_ms: 1e-10}]"
        )
        app = (WEB / "app.js").read_text(encoding="utf-8")
        direct = run_node(
            STUBS
            + function_source(app, "renderReqAvg")
            + f"console.log(JSON.stringify({bad_cases_js}.map(t => renderReqAvg(t))));"
        )
        self.assertTrue(all(x is None for x in direct), direct)

        # Also verify transitioning from a valid state back to invalid clears & hides the badge
        valid = {"requests": 3, "prompt_tokens": 500, "reused": 0, "output_tokens": 300, "prompt_ms": 500, "decode_ms": 6000}
        states = self.render_badge(f"[{json.dumps(valid)}, ...{bad_cases_js}]")
        self.assertFalse(states[0]["hidden"])
        self.assertEqual(states[0]["text"], "Avg 50.0 tok/s")
        for idx, state in enumerate(states[1:], start=1):
            self.assertTrue(state["hidden"], f"case {idx} should keep badge hidden")
            self.assertEqual(state["text"], "", f"case {idx} must not invent 0.0 tok/s")
            self.assertEqual(state["title"], "", f"case {idx} must clear tooltip")

    def test_full_cache_reuse_or_zero_prompt_ms_omits_prefill_avg(self):
        cases = [
            {"requests": 4, "prompt_tokens": 2000, "reused": 2000, "output_tokens": 500, "prompt_ms": 1000, "decode_ms": 10000},
            {"requests": 4, "prompt_tokens": 2000, "reused": 2500, "output_tokens": 500, "prompt_ms": 1000, "decode_ms": 10000},
            {"requests": 4, "prompt_tokens": 2000, "reused": 0, "output_tokens": 500, "prompt_ms": 0, "decode_ms": 10000},
            {"requests": 4, "output_tokens": 500, "decode_ms": 10000},
        ]
        want_title = "Token-weighted average decode speed across 4 requests (500 tokens in 10.0 s)"
        for totals in cases:
            with self.subTest(totals=totals):
                got = self.eval_avg(json.dumps(totals))
                self.assertEqual(got, {"text": "Avg 50.0 tok/s", "title": want_title})
                self.assertNotIn("Prefill avg", got["title"])

        # Non-finite prefill speed is also cleanly omitted while keeping decode avg
        inf_prefill = self.eval_avg(
            "{requests: 4, prompt_tokens: 1e308, reused: 0, output_tokens: 500, prompt_ms: 1e-10, decode_ms: 10000}"
        )
        self.assertEqual(inf_prefill, {"text": "Avg 50.0 tok/s", "title": want_title})

    def test_missing_dom_element_is_safe(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        block = req_avg_update_block(app)
        script = (
            STUBS
            + "const $ = () => null;\n"
            + function_source(app, "renderReqAvg")
            + f"function applyTotals(totals) {{\n{block}\n}}\n"
            + "applyTotals({requests: 1, output_tokens: 10, decode_ms: 500});\n"
            + "console.log(JSON.stringify({ok: true}));"
        )
        self.assertEqual(run_node(script), {"ok": True})


class ReqAvgStructureAndDisplayOnly(unittest.TestCase):
    def test_html_has_hidden_req_avg_badge_inside_req_head(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        card_start = html.index('<div class="st-card req-card">')
        card_end = html.index("</div>\n      </div>", card_start)
        card = html[card_start:card_end]
        head_match = re.search(r'<div class="req-head">(.*?)</div>\s*<div class="table-wrap"', card, re.S)
        self.assertIsNotNone(head_match, "Recent requests card must keep .req-head before .table-wrap")
        head = head_match.group(1)
        self.assertRegex(
            head,
            r'<div class="req-head-left">\s*<span class="card-title">Recent requests</span>\s*'
            r'<span class="st-badge req-avg" id="req-avg" hidden></span>\s*</div>',
        )
        self.assertIn('id="req-all"', head)
        self.assertIn('id="req-hit"', card)
        self.assertIn('<p class="muted req-totals" id="req-totals"></p>', card)

    def test_css_rules_present(self):
        css = (WEB / "app.css").read_text(encoding="utf-8")
        self.assertIn(".req-head-left {", css)
        self.assertIn(".req-avg {", css)
        self.assertIn(".req-avg[hidden] { display: none; }", css)

    def test_render_req_avg_and_monitor_update_are_display_only(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        fn = function_source(app, "renderReqAvg")
        upd = req_avg_update_block(app)
        forbidden = re.compile(
            r"\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|eval|Function|import|require|"
            r"innerHTML|insertAdjacentHTML|document\.write)\s*\(|https?://|\.src\s*=|new Image"
        )
        for piece in (fn, upd):
            match = forbidden.search(piece)
            self.assertIsNone(match, match and match.group(0))
        self.assertIn('const avgEl = $("req-avg");', upd)
        self.assertIn("avgEl.textContent", upd)
        self.assertIn("avgEl.title", upd)
        self.assertNotIn("innerHTML", fn)
        self.assertNotIn("innerHTML", upd)


if __name__ == "__main__":
    unittest.main()
