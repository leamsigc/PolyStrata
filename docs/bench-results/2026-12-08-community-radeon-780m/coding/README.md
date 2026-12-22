# logscope

A small stdlib-only CLI that analyzes JSON Lines service logs.

## Usage

```
python3 logscope.py INPUT [--service NAME] [--since ISO] [--until ISO] [--format json|text] [--strict]
```

- `INPUT` — path to a UTF-8 JSONL file, or `-` to read stdin.
- `--service NAME` — keep only records from that service.
- `--since ISO` — inclusive lower time bound (instant-based, offsets respected).
- `--until ISO` — exclusive upper time bound.
- `--format` — `json` (default) or `text`.
- `--strict` — still prints the report, but exits `2` if any malformed records were seen.

Each line must be a JSON object with `ts` (ISO-8601 with explicit UTC offset or `Z`),
`service` (nonempty string), `level` (`DEBUG|INFO|WARNING|ERROR|CRITICAL`), and
`duration_ms` (finite nonnegative number, not a boolean). Extra fields are allowed.
Malformed lines are counted and skipped; blank lines are ignored.

Exit codes: `0` success, `1` bad input/time range, `2` malformed records with `--strict`.

## Examples

```bash
# Full JSON report
python3 logscope.py app.jsonl

# Only the api service, since 2026-01-01, until end of 2026
python3 logscope.py app.jsonl --service api \
  --since 2026-01-01T00:00:00Z --until 2027-01-01T00:00:00Z

# Human-readable output
python3 logscope.py app.jsonl --format text

# Pipe from another command
cat app.jsonl | python3 logscope.py -

# Fail on malformed lines (CI-friendly)
python3 logscope.py app.jsonl --strict || echo "malformed records present"
```

Given a log with two `api` records (durations 10, 20 ms), the JSON report looks like:

```json
{"valid": 2, "invalid": 0, "matched": 2, "services": [{"service": "api", "count": 2, "errors": 0, "p95_ms": 20.0, "mean_ms": 15.0}]}
```

`p95_ms` uses the nearest-rank method (index `ceil(0.95 * n) - 1` on sorted durations);
numeric aggregates are rounded to 3 decimal places. Services are sorted lexicographically.

## Tests

```bash
python3 -m unittest -v
```
