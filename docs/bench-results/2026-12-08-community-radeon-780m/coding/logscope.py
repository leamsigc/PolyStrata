#!/usr/bin/env python3
"""logscope - JSONL service log analyzer (stdlib only)."""

import argparse
import json
import math
import sys
from datetime import datetime, timezone

LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
ERROR_LEVELS = {"ERROR", "CRITICAL"}


def parse_timestamp(value):
    """Parse an ISO-8601 datetime string with explicit offset or Z.

    Returns an aware datetime, or None when invalid.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def parse_filter_time(value):
    """Parse --since/--until value; naive datetimes are treated as UTC."""
    if value is None:
        return None
    text = value.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def validate_record(obj):
    """Return (timestamp, service, level, duration_ms) or None if invalid."""
    if not isinstance(obj, dict):
        return None
    ts = parse_timestamp(obj.get("ts"))
    if ts is None:
        return None
    service = obj.get("service")
    if not isinstance(service, str) or not service:
        return None
    level = obj.get("level")
    if level not in LEVELS:
        return None
    duration = obj.get("duration_ms")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return None
    if not math.isfinite(duration) or duration < 0:
        return None
    return ts, service, level, duration


def round3(value):
    return round(value + 0.0, 3)


def p95_nearest_rank(durations):
    ordered = sorted(durations)
    n = len(ordered)
    index = math.ceil(0.95 * n) - 1
    return ordered[index]


def analyze(records, service=None, since=None, until=None):
    """Filter records and build the aggregated report dict."""
    matched = [
        rec for rec in records
        if (service is None or rec[1] == service)
        and (since is None or rec[0] >= since)
        and (until is None or rec[0] < until)
    ]
    by_service = {}
    for ts, service, level, duration in matched:
        agg = by_service.setdefault(service, {"count": 0, "errors": 0, "durations": []})
        agg["count"] += 1
        if level in ERROR_LEVELS:
            agg["errors"] += 1
        agg["durations"].append(duration)
    services = []
    for service in sorted(by_service):
        agg = by_service[service]
        durations = agg["durations"]
        mean = sum(durations) / len(durations)
        services.append({
            "service": service,
            "count": agg["count"],
            "errors": agg["errors"],
            "p95_ms": round3(p95_nearest_rank(durations)),
            "mean_ms": round3(mean),
        })
    return {
        "valid": len(records),
        "invalid": 0,
        "matched": len(matched),
        "services": services,
    }


def render_text(report):
    lines = [
        "valid: {}".format(report["valid"]),
        "invalid: {}".format(report["invalid"]),
        "matched: {}".format(report["matched"]),
    ]
    if not report["services"]:
        lines.append("services: (none)")
        return "\n".join(lines)
    lines.append("services:")
    for svc in report["services"]:
        lines.append(
            "  {service}: count={count} errors={errors} "
            "p95_ms={p95_ms} mean_ms={mean_ms}".format(**svc)
        )
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="logscope.py",
        description="Analyze a JSON Lines service log.",
    )
    parser.add_argument("input", help="path to JSONL file, or '-' for stdin")
    parser.add_argument("--service", metavar="NAME", help="filter by service name")
    parser.add_argument("--since", metavar="ISO", help="inclusive lower time bound")
    parser.add_argument("--until", metavar="ISO", help="exclusive upper time bound")
    parser.add_argument("--format", choices=("json", "text"), default="json",
                        help="output format (default: json)")
    parser.add_argument("--strict", action="store_true",
                        help="exit 2 when malformed records exist")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    since = parse_filter_time(args.since)
    if args.since is not None and since is None:
        sys.stderr.write("error: invalid --since value: {}\n".format(args.since))
        return 1
    until = parse_filter_time(args.until)
    if args.until is not None and until is None:
        sys.stderr.write("error: invalid --until value: {}\n".format(args.until))
        return 1
    if since is not None and until is not None and until <= since:
        sys.stderr.write("error: reversed time range: --until must be after --since\n")
        return 1

    if args.input == "-":
        stream = sys.stdin
    else:
        try:
            stream = open(args.input, "r", encoding="utf-8")
        except OSError as exc:
            sys.stderr.write("error: cannot open {}: {}\n".format(args.input, exc))
            return 1

    records = []
    invalid = 0
    try:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                invalid += 1
                continue
            record = validate_record(obj)
            if record is None:
                invalid += 1
                continue
            records.append(record)
    finally:
        if stream is not sys.stdin:
            stream.close()

    report = analyze(records, service=args.service, since=since, until=until)
    report["invalid"] = invalid

    if args.format == "json":
        sys.stdout.write(json.dumps(report, sort_keys=False) + "\n")
    else:
        sys.stdout.write(render_text(report) + "\n")

    if args.strict and invalid > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
