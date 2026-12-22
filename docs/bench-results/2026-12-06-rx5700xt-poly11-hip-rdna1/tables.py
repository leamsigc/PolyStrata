#!/usr/bin/env python3
"""Rebuild tables.md from the frozen export. Uses only the standard library."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
EXPORT = ROOT / "export"
RUN = EXPORT / "P11-qwen4-ud-q4kxl"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: computed {actual!r}, expected {expected!r}")


def stats(values):
    values = [value for value in values if value is not None]
    return {
        "median": round(median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "n": len(values),
    }


def fmt(values, digits=1):
    return (
        f"{values['median']:.{digits}f} "
        f"({values['min']:.{digits}f}-{values['max']:.{digits}f})"
    )


def table(headers, rows):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(r) for r in rows)])


def percentile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return round(values[lower] + (values[upper] - values[lower]) * (index - lower), 3)


def quick_results(raw):
    chat = raw["chat"]
    prompts = raw["prompts"]
    agent = raw["agent"]
    clients = raw["clients"]
    check("quick-suite failures", raw["failures"], [])
    check("quick-suite skips", raw["skipped"], {"32K": "the context is 32768 tokens"})

    def aggregate(source, rows, fields):
        results = {}
        for field, key in fields.items():
            values = stats(row[key] for row in rows if row["ok"])
            check(field, values, source[field])
            results[field] = values
        return results

    chat_fields = {key: key for key in ("prompt_tokens", "generated_tokens", "decode_tps", "ttft_s")}
    short = aggregate(chat, chat["requests"], chat_fields)
    check("short prompt reuse", {r["reused_tokens"] for r in chat["requests"]}, {0})
    rows = [
        ["short chat", fmt(short["prompt_tokens"], 0), 0, fmt(short["generated_tokens"], 0),
         short["ttft_s"]["n"], "not measured", fmt(short["decode_tps"]), fmt(short["ttft_s"], 2)]
    ]
    headline = [["Short chat", f"{short['decode_tps']['median']:.1f} tok/s decode",
                 f"{short['ttft_s']['median']:.2f} s TTFT"]]
    summary = {
        "chat_decode_tok/s": round(short["decode_tps"]["median"], 1),
        "chat_first_token_(s)": round(short["ttft_s"]["median"], 2),
    }
    prompt_fields = {key: key for key in ("prompt_tokens", "reused_tokens", "prompt_tps", "ttft_s")}
    for length, prompt in prompts.items():
        values = aggregate(prompt, prompt["requests"], prompt_fields)
        cap = {r["generated_tokens"] for r in prompt["requests"]}
        check(f"{length} output cap reached", cap, {24})
        rows.append([f"{length} prompt, fresh", fmt(values["prompt_tokens"], 0),
                     fmt(values["reused_tokens"], 0), "24 cap", values["ttft_s"]["n"],
                     fmt(values["prompt_tps"]), "not measured", fmt(values["ttft_s"], 2)])
        prefill, ttft = values["prompt_tps"]["median"], values["ttft_s"]["median"]
        summary[f"{length}_prompt_tok/s"] = round(prefill, 1)
        summary[f"{length}_first_token_(s)"] = round(ttft, 2)
        headline.append([f"{length} fresh prompt", f"{prefill:.1f} tok/s prefill", f"{ttft:.2f} s TTFT"])

    sessions = [[turn for turn in session if turn["ok"]] for session in agent["sessions"]]
    follow = [session[1:] for session in sessions]
    turns = [turn for session in follow for turn in session]
    values = aggregate(agent, turns, {"turn_decode_tps": "decode_tps", "turn_ttft_s": "ttft_s"})
    hits, rereads, new_tokens = [], [], []
    for session in sessions:
        hits.append(100 * sum(t["reused_tokens"] for t in session[1:]) /
                    max(1, sum(t["prompt_tokens"] for t in session[1:])))
        reread = sum(max(0, prev["prompt_tokens"] + prev["generated_tokens"] - turn["reused_tokens"])
                     for prev, turn in zip(session, session[1:]))
        rereads.append(reread)
        new_tokens.append(sum(t["read_tokens"] for t in session[1:]) - reread)
    last = stats(session[-1]["prompt_tokens"] for session in follow)
    agent_metrics = {
        "last_turn_prompt_tokens": last,
        "hit_pct": stats(hits),
        "reread_tokens": stats(rereads),
        "new_tokens": stats(new_tokens),
        "first_turn_ttft_s": stats(session[0]["ttft_s"] for session in sessions),
    }
    for key, value in agent_metrics.items():
        check(key, value, agent[key])
    rows.append(["agent session, follow-up turns", f"{fmt(last, 0)} at the last turn", "see details",
                 "up to 64", len(sessions), "see details",
                 fmt(values["turn_decode_tps"]), fmt(values["turn_ttft_s"], 2)])
    primary = table(
        ["Configuration", "Actual prompt tokens", "Reused tokens", "Generated tokens", "Runs",
         "Prompt tok/s median and range", "Decode tok/s median and range", "TTFT seconds median and range"],
        rows,
    )
    summary.update({
        "agent_decode_tok/s": round(values["turn_decode_tps"]["median"], 1),
        "agent_turn_first_token_(s)": round(values["turn_ttft_s"]["median"], 2),
        "agent_cache_hit_%": round(agent_metrics["hit_pct"]["median"], 2),
    })
    agent_text = (
        f"Follow-up cache hit by session: {fmt(agent_metrics['hit_pct'], 2)}%. "
        f"Earlier tokens read again: {fmt(agent_metrics['reread_tokens'], 0)} per session. "
        f"New tokens read: {fmt(agent_metrics['new_tokens'], 0)} per session. "
        f"First-turn TTFT: {fmt(agent_metrics['first_turn_ttft_s'], 2)} s.\n\n"
        + table(["Turn (session 1)", "Prompt tokens", "Reused", "Read", "Prompt tok/s",
                 "TTFT (s)", "Decode tok/s"], [
                     [t[key] for key in ("turn", "prompt_tokens", "reused_tokens", "read_tokens",
                                         "prompt_tps", "ttft_s", "decode_tps")]
                     for t in sessions[0]
                 ])
    )
    rounds = clients["rounds"]
    for r in rounds:
        # The tool rounds wall seconds and throughput independently from the full-precision time.
        low = r["tokens"] / (r["wall_s"] + 0.005)
        high = r["tokens"] / (r["wall_s"] - 0.005)
        if not low - 0.005 <= r["total_tps"] <= high + 0.005:
            raise ValueError(f"round {r['round']}: token count, wall time and rate disagree")
    total = stats(r["total_tps"] for r in rounds)
    check("burst throughput", total, clients["total_tps"])
    cells = [clients["clients"], len(rounds), fmt(total, 2)]
    for field, source in (("ttft", "first_s"), ("latency", "latency_s")):
        observations = [value for r in rounds for value in r[source]]
        for p in (50, 95):
            value = percentile(observations, p / 100)
            check(f"{field} p{p}", value, clients[f"{field}_p{p}_s"])
            cells.append(f"{value:.3f}")
    errors = sum(r["error_count"] for r in rounds)
    check("burst errors", errors, clients["errors"])
    summary["2_clients_total_tok/s"] = total["median"]
    headline.append(["Two clients", f"{total['median']:.1f} tok/s combined", f"{cells[3]} s p50 TTFT"])
    return primary, agent_text, table(
        ["Clients", "Rounds", "Total tok/s median and range", "TTFT p50 (s)", "TTFT p95 (s)",
         "Latency p50 (s)", "Latency p95 (s)", "Errors"],
        [[*cells, errors]],
    ), summary, headline


def needle_results(filename, receipt):
    probes = load(RUN / "needle" / filename)
    expected = csv_rows(EXPORT / receipt)
    check(receipt + " row count", len(probes), len(expected))
    rows = []
    for probe, line in zip(probes, expected):
        found = probe["word"] in probe["answer"]
        check("needle match", found, probe["found"])
        exact = probe["word"] == probe["answer"]
        seen = [probe["length"], str(probe["depth"]), "FOUND" if found else "missed",
                str(probe["prompt_tokens"]), str(probe["seconds"])]
        check(receipt, seen, [line[key] for key in ("length", "depth_pct", "result", "prompt_tokens", "seconds")])
        rows.append([*seen, probe["word"], probe["answer"], "yes" if exact else "no"])
    return table(["Nominal length", "Depth (%)", "Tool result", "Actual prompt tokens", "Elapsed (s)",
                  "Expected", "Observed", "Exact"], rows), sum(p["found"] for p in probes), len(probes)


def engine_requests(engine):
    pattern = re.compile(
        r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in .*?, "
        r"(\d+) generated in .*?, drafts accepted (\d+) of (\d+)"
    )
    return [tuple(map(int, match.groups())) for match in pattern.finditer(engine)]


def cli_results(requests):
    runs = [load(RUN / "pbench" / f"benchmark-run{n}.json")["runs"] for n in (1, 2, 3)]
    rows = []
    for run, batch in enumerate(runs, 1):
        for result in batch:
            prompt = result["prompt_tokens"]
            output = result["output_tokens"]
            accepted, offered = result["mtp_accepted"], result["mtp_offered"]
            matches = [reused for total, reused, read, generated, a, o in requests
                       if (total, generated, a, o) == (prompt, output, accepted, offered) and
                       total == reused + read]
            check("CLI request match count", len(matches), 1)
            check("CLI MTP acceptance", round(accepted / offered, 3), result["mtp_acceptance"])
            rows.append([run, result["prompt"], prompt, matches[0], output,
                         f"{result['prefill_tok_s']:.1f}", f"{result['decode_tok_s']:.1f}",
                         f"{result['ttft_s']:.3f}", f"{accepted}/{offered}"])
    first = runs[0]
    return table(["Run", "Prompt label", "Actual prompt tokens", "Reused", "Generated",
                  "Prefill (tok/s)", "Decode (tok/s)", "TTFT (s)", "MTP accepted/offered"], rows), {
        "pbench_short_decode_cold": first[0]["decode_tok_s"],
        "pbench_short_decode_warm_runs2-3": median(run[0]["decode_tok_s"] for run in runs[1:]),
        "pbench_2000_prefill_tok_s_cold": first[1]["prefill_tok_s"],
        "pbench_8000_prefill_tok_s_cold": first[2]["prefill_tok_s"],
        "pbench_8000_ttft_s_cold": first[2]["ttft_s"],
        "pbench_8000_ttft_s_warm_runs2-3": round(median(run[2]["ttft_s"] for run in runs[1:]), 2),
        "pbench_mtp_acceptance_short_cold": first[0]["mtp_acceptance"],
    }


def report():
    quick = load(next((RUN / "A").glob("*/results.json")))
    primary, agent, clients, summary, headline = quick_results(quick["results"])
    engine = (RUN / "engine.log").read_text(encoding="utf-8")
    requests = engine_requests(engine)
    cli, cli_summary = cli_results(requests)
    summary.update(cli_summary)
    after = load(RUN / "metrics" / "after.json")
    totals = after["totals"]
    accepted, offered = (sum(r[index] for r in requests) for index in (4, 5))
    check("engine drafts accepted", accepted, totals["drafts_accepted"])
    check("engine drafts offered", offered, totals["drafts_offered"])

    needle, found, tested = needle_results("needle.json", "NEEDLE.csv")
    ladder, ladder_found, ladder_tested = needle_results("ladder.json", "NEEDLE-LADDER.csv")
    context = quick["machine"]["context"]
    skips = [length for length in (48, 60) if int(length * 1024 * 0.98) + 200 > context]
    check("ladder skipped lengths", skips, [48, 60])

    vram = (RUN / "vram.txt").read_text(encoding="utf-8")
    dedicated, shared = (max(map(int, re.findall(rf"{kind} (\d+) MiB", vram)))
                         for kind in ("dedicated", "shared"))
    free = min(int(line.split()[1]) for line in (RUN / "memavail.txt").read_text(encoding="utf-8").splitlines())
    ram = (after["hardware"]["ram_total"] - free * 2**20) / 2**30
    # SUMMARY uses decimal GB. Its value reproduces with the reported 255.6 GiB total.
    # The byte counter in metrics provides a more precise total for the report.
    ram_summary = (round(after["hardware"]["ram_total"] / 2**30, 1) * 2**30 - free * 2**20) / 10**9
    summary.update(needle_32k=f"{found}/{tested}",
                   **{"needle_ladder_8k-60k": f"{ladder_found}/{ladder_tested} (steps over the context skipped by the tool)"},
                   ram_peak_gb=round(ram_summary, 2), vram_peak_gib=round(dedicated / 1024, 2),
                   shared_gpu_mem_peak_gib=round(shared / 1024, 2))
    receipt, = csv_rows(EXPORT / "SUMMARY.csv")
    for key, value in summary.items():
        expected = float(receipt[key]) if isinstance(value, (int, float)) else receipt[key]
        check(f"SUMMARY.csv {key}", value, expected)
    for key in ("32K_prompt_tok/s", "32K_first_token_(s)"):
        check(f"SUMMARY.csv {key}", receipt[key], "")
    load_row, = csv_rows(RUN / "loads.csv")
    check("context", context, int(receipt["context"]))
    check("load context", context, int(load_row["max_context"]))
    check("engine requests", totals["requests"], int(load_row["requests_logged_by_engine"]))
    check("tool exits", {r["exit"] for r in csv_rows(RUN / "tools-index.csv")}, {"0"})
    slots = int(load_row["expert_slots_vram"])
    cache = int(load_row["expert_cache_mib"])
    resident, total_experts = map(int, re.search(r"(\d+) of (\d+) routed experts in VRAM", engine).groups())
    check("expert slots at load", slots, resident)
    check("SUMMARY expert placement", receipt["expert_placement"].startswith(
        f"{slots} of {total_experts} routed experts in VRAM at load ({cache} MiB cache)"), True)
    shrinks = [int(n) for n in re.findall(r"the expert cache \d+ -> (\d+) experts", engine)]
    check("SUMMARY drafting", receipt["drafting"].endswith(f"{accepted} of {offered} accepted over the run"), True)

    headline.append(["Needle recall", f"{found}/{tested} at nominal 32K. Ladder {ladder_found}/{ladder_tested}.",
                     "Largest actual input 28,045 tokens"])
    headline.append(["Peak dedicated VRAM", f"{dedicated / 1024:.2f} GiB", "Whole GPU"])
    memory = table(["Measurement", "Value"], [
        ["Routed experts in VRAM at load", f"{resident}/{total_experts} ({cache} MiB)"],
        ["Reported expert-cache shrink targets", ", ".join(map(str, shrinks))],
        ["Dedicated GPU peak", f"{dedicated} MiB ({dedicated / 1024:.2f} GiB)"],
        ["Shared GPU peak", f"{shared} MiB ({shared / 1024:.2f} GiB)"],
        ["Host RAM peak from free-memory samples", f"{ram:.2f} GiB"],
        ["Engine-wide embedded MTP acceptance", f"{accepted}/{offered} ({100 * accepted / offered:.1f}%)"],
    ])
    output = (
        f"# Recomputed benchmark tables\n\n"
        f"## Quick suite\n\n{primary}\n\n## Agent cache\n\n{agent}\n\n"
        f"## Concurrent clients\n\n{clients}\n\n"
        f"## CLI benchmark\n\n{cli}\n\n"
        "Prompt labels are estimates. Reuse comes from the matching engine request. "
        "The first long-8000 request reused a prefix.\n\n"
        f"## Dedicated 32K needle run\n\n{needle}\n\n"
        f"## Needle ladder\n\n{ladder}\n\n"
        "The tool skipped 48K and 60K before sending requests.\n\n"
        f"## Memory and drafting\n\n{memory}\n\n"
        "GPU peaks are sampled independently. For the RAM receipt, the rounded 255.6 GiB "
        "installed total reproduces SUMMARY.csv in decimal GB. The table uses the total in bytes "
        "from metrics and reports GiB.\n"
    )
    return output, primary, table(["Workload", "Result", "Timing or scope"], headline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify tables.md and the README results table")
    args = parser.parse_args()
    output, primary, _ = report()
    target = ROOT / "tables.md"
    if args.check:
        check("tables.md", target.read_bytes(), output.encode("utf-8"))
        check("README results table", primary in (ROOT / "README.md").read_text(encoding="utf-8"), True)
    else:
        target.write_bytes(output.encode("utf-8"))
    print("Raw tables agree with SUMMARY.csv, NEEDLE.csv and NEEDLE-LADDER.csv")


if __name__ == "__main__":
    main()
