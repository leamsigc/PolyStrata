import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import logscope

HERE = Path(__file__).parent


def rec(ts="2026-01-01T00:00:00Z", service="api", level="INFO", duration_ms=10.0, **extra):
    obj = {"ts": ts, "service": service, "level": level, "duration_ms": duration_ms}
    obj.update(extra)
    return obj


def run_cli(args, stdin_text=None):
    proc = subprocess.run(
        [sys.executable, str(HERE / "logscope.py")] + args,
        input=stdin_text, capture_output=True, text=True,
    )
    return proc


def write_jsonl(records):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    for item in records:
        tmp.write(item if isinstance(item, str) else json.dumps(item))
        tmp.write("\n")
    tmp.close()
    return tmp.name


class CliTestBase(unittest.TestCase):
    def setUp(self):
        self.tmpfiles = []

    def tearDown(self):
        for path in self.tmpfiles:
            Path(path).unlink(missing_ok=True)

    def tmp(self, records):
        path = write_jsonl(records)
        self.tmpfiles.append(path)
        return path


class MalformedLinesTest(CliTestBase):
    def test_malformed_lines_are_counted_and_skipped(self):
        path = self.tmp([
            rec(),
            "not json",
            json.dumps({"ts": "2026-01-01T00:00:00Z", "service": "api"}),  # missing level/duration
            json.dumps({"ts": "2026-01-01T00:00:00Z", "service": "", "level": "INFO", "duration_ms": 1}),
            json.dumps({"ts": "2026-01-01T00:00:00Z", "service": "api", "level": "INFO", "duration_ms": True}),
            json.dumps({"ts": "2026-01-01T00:00:00Z", "service": "api", "level": "info", "duration_ms": 1}),
            json.dumps({"ts": "2026-13-99T00:00:00Z", "service": "api", "level": "INFO", "duration_ms": 1}),
            json.dumps({"ts": "2026-01-01T00:00:00", "service": "api", "level": "INFO", "duration_ms": 1}),  # no offset
            "",  # blank line ignored
            rec(service="db"),
        ])
        proc = run_cli([path])
        self.assertEqual(proc.returncode, 0)
        report = json.loads(proc.stdout)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(report["invalid"], 7)
        self.assertEqual(report["matched"], 2)
        self.assertEqual([s["service"] for s in report["services"]], ["api", "db"])

    def test_nan_and_infinity_durations_are_invalid(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            path = self.tmp(['{"ts": "2026-01-01T00:00:00Z", "service": "a", "level": "INFO", "duration_ms": %s}' % token])
            proc = run_cli([path])
            report = json.loads(proc.stdout)
            self.assertEqual(report["valid"], 0, token)
            self.assertEqual(report["invalid"], 1, token)

    def test_strict_exit_code(self):
        path = self.tmp([rec(), "bad"])
        proc = run_cli([path, "--strict"])
        self.assertEqual(proc.returncode, 2)
        report = json.loads(proc.stdout)
        self.assertEqual(report["valid"], 1)
        self.assertEqual(report["invalid"], 1)

    def test_strict_without_malformed_exits_zero(self):
        path = self.tmp([rec()])
        proc = run_cli([path, "--strict"])
        self.assertEqual(proc.returncode, 0)


class TimeFilterTest(CliTestBase):
    def test_offset_comparisons_use_instants(self):
        # 12:00+03:00 == 09:00Z, so this record is inside [09:00Z, 10:00Z)
        path = self.tmp([
            rec(ts="2026-01-01T12:00:00+03:00", service="api"),
            rec(ts="2026-01-01T08:00:00Z", service="api"),
            rec(ts="2026-01-01T10:00:00Z", service="api"),  # until is exclusive
        ])
        proc = run_cli([path, "--since", "2026-01-01T09:00:00Z", "--until", "2026-01-01T10:00:00Z"])
        report = json.loads(proc.stdout)
        self.assertEqual(report["valid"], 3)
        self.assertEqual(report["matched"], 1)

    def test_since_inclusive_until_exclusive(self):
        path = self.tmp([rec(ts="2026-01-01T00:00:00Z"), rec(ts="2026-01-01T01:00:00Z")])
        proc = run_cli([path, "--since", "2026-01-01T00:00:00Z", "--until", "2026-01-01T01:00:00Z"])
        self.assertEqual(json.loads(proc.stdout)["matched"], 1)

    def test_invalid_since_exits_nonzero(self):
        path = self.tmp([rec()])
        proc = run_cli([path, "--since", "yesterday"])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("since", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_reversed_range_exits_nonzero(self):
        path = self.tmp([rec()])
        proc = run_cli([path, "--since", "2026-01-02T00:00:00Z", "--until", "2026-01-01T00:00:00Z"])
        self.assertEqual(proc.returncode, 1)
        self.assertNotIn("Traceback", proc.stderr)


class MetricsTest(CliTestBase):
    def test_p95_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20 -> index ceil(19)-1 = 18 -> 19
        path = self.tmp([rec(duration_ms=d) for d in durations])
        report = json.loads(run_cli([path]).stdout)
        self.assertEqual(report["services"][0]["p95_ms"], 19.0)

    def test_p95_single_record(self):
        path = self.tmp([rec(duration_ms=5.0)])
        report = json.loads(run_cli([path]).stdout)
        self.assertEqual(report["services"][0]["p95_ms"], 5.0)

    def test_mean_and_errors(self):
        path = self.tmp([
            rec(service="api", level="INFO", duration_ms=10),
            rec(service="api", level="ERROR", duration_ms=20),
            rec(service="api", level="CRITICAL", duration_ms=30),
        ])
        svc = json.loads(run_cli([path]).stdout)["services"][0]
        self.assertEqual(svc["count"], 3)
        self.assertEqual(svc["errors"], 2)
        self.assertEqual(svc["mean_ms"], 20.0)

    def test_aggregates_rounded_to_3_decimals(self):
        path = self.tmp([rec(duration_ms=1), rec(duration_ms=2), rec(duration_ms=2.5)])
        svc = json.loads(run_cli([path]).stdout)["services"][0]
        self.assertEqual(svc["mean_ms"], 1.833)

    def test_service_filter(self):
        path = self.tmp([rec(service="api"), rec(service="db")])
        report = json.loads(run_cli([path, "--service", "db"]).stdout)
        self.assertEqual(report["valid"], 2)  # valid counted before filters
        self.assertEqual(report["matched"], 1)
        self.assertEqual([s["service"] for s in report["services"]], ["db"])


class OutputTest(CliTestBase):
    def test_empty_input_returns_empty_services(self):
        path = self.tmp([])
        report = json.loads(run_cli([path]).stdout)
        self.assertEqual(report, {"valid": 0, "invalid": 0, "matched": 0, "services": []})

    def test_empty_selection(self):
        path = self.tmp([rec()])
        report = json.loads(run_cli([path, "--service", "nope"]).stdout)
        self.assertEqual(report["services"], [])
        self.assertEqual(report["matched"], 0)

    def test_deterministic_service_ordering(self):
        services = ["zeta", "alpha", "mu", "Beta"]
        records = [rec(service=s) for s in services] * 3
        path = self.tmp(records)
        report = json.loads(run_cli([path]).stdout)
        names = [s["service"] for s in report["services"]]
        self.assertEqual(names, sorted(services))

    def test_text_format(self):
        path = self.tmp([rec(service="api", level="ERROR", duration_ms=7)])
        proc = run_cli([path, "--format", "text"])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("valid: 1", proc.stdout)
        self.assertIn("api", proc.stdout)
        self.assertIn("p95_ms=7.0", proc.stdout)

    def test_stdin(self):
        payload = "\n".join(json.dumps(r) for r in [rec(), rec(service="db")]) + "\n"
        proc = run_cli(["-", "--service", "db"], stdin_text=payload)
        self.assertEqual(proc.returncode, 0)
        report = json.loads(proc.stdout)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(report["matched"], 1)

    def test_missing_input_file(self):
        proc = run_cli(["/nonexistent/dir/file.jsonl"])
        self.assertEqual(proc.returncode, 1)
        self.assertNotIn("Traceback", proc.stderr)

    def test_json_schema_keys(self):
        path = self.tmp([rec()])
        report = json.loads(run_cli([path]).stdout)
        self.assertEqual(set(report), {"valid", "invalid", "matched", "services"})
        self.assertEqual(set(report["services"][0]), {"service", "count", "errors", "p95_ms", "mean_ms"})


if __name__ == "__main__":
    unittest.main()
