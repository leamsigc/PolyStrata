#!/usr/bin/env python3
"""Recompute every table in tables.md from the raw files in this folder, and check them against SUMMARY.csv,
COMPARE-poly11-poly12.csv, COMPARE-qwen4-repeat-loads.csv and DEMO-DIFF.csv.

poly.12 and poly.11 numbers come from the raw results of each load: A/*/results.json (tools/strata_bench.py),
mirror/*.json, needle/*.json, demo/*.json, engine.log (MTP drafts), memavail.txt and vram.txt.  The #505 column (poly.11
on 2026-12-06, the same binary: the run-to-run drift reference) is read from the merged #505 folder next to this one,
../2026-12-06-rx6700xt-poly11-hip/ (its SUMMARY.csv, engine logs and demo replies).

It also writes the Results table of the report template in docs/COMMUNITY_BENCHMARKS.md from A/*/results.json, checks
every row against the table strata_bench.py wrote into A/*/README.md, and checks that README.md carries the poly.12 rows
unchanged.

Run: python tables.py            (writes tables.md next to this file and prints the check)
Exit 1 if a recomputed number does not match the export's CSVs or the tool's own tables, or if README.md does not carry
the template table.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Draft layout keeps the export in export/; the PR layout has the same files beside this script.
D = os.path.join(HERE, "export") if os.path.isdir(os.path.join(HERE, "export")) else HERE
PR505 = os.path.join(HERE, "..", "2026-12-06-rx6700xt-poly11-hip")
if not os.path.isdir(PR505):
    PR505 = os.path.join(HERE, "pr505-ref")          # draft layout: a copy of the files read from #505's folder

FULL = ["P12-qwen4-q4kxl", "P12-qwen36-q4km", "P11-qwen4-q4kxl", "P11-qwen36-q4km"]
REP = ["P11-qwen4-rep1", "P12-qwen4-rep1", "P11-qwen4-rep2", "P12-qwen4-rep2"]      # the order they ran in
ALL = FULL + REP
PAIR = {"qwen4": ("P12-qwen4-q4kxl", "P11-qwen4-q4kxl"), "qwen36": ("P12-qwen36-q4km", "P11-qwen36-q4km")}
Q4_LOADS = {"poly12": ["P12-qwen4-q4kxl", "P12-qwen4-rep1", "P12-qwen4-rep2"],
            "poly11": ["P11-qwen4-q4kxl", "P11-qwen4-rep1", "P11-qwen4-rep2"]}
LABEL = {"P12-qwen4-q4kxl": "Qwen4 UD-Q4_K_XL, poly.12, load 1",
         "P12-qwen4-rep1": "Qwen4 UD-Q4_K_XL, poly.12, repeat load 1",
         "P12-qwen4-rep2": "Qwen4 UD-Q4_K_XL, poly.12, repeat load 2",
         "P12-qwen36-q4km": "Qwen3.6 UD-Q4_K_M, poly.12",
         "P11-qwen4-q4kxl": "Qwen4 UD-Q4_K_XL, poly.11, load 1",
         "P11-qwen4-rep1": "Qwen4 UD-Q4_K_XL, poly.11, repeat load 1",
         "P11-qwen4-rep2": "Qwen4 UD-Q4_K_XL, poly.11, repeat load 2",
         "P11-qwen36-q4km": "Qwen3.6 UD-Q4_K_M, poly.11"}


def rnd(x, nd):
    # Python's own float formatting, as strata_bench.py and the export's CSVs print numbers
    return float(f"{x:.{nd}f}")


def med(xs):
    return statistics.median(xs)


def p(*parts):
    return os.path.join(D, *parts)


def results_json(cfg):
    f = glob.glob(p(cfg, "A", "*", "results.json"))
    assert len(f) == 1, (cfg, f)
    return f[0]


# ---- Report-template Results table (docs/COMMUNITY_BENCHMARKS.md), from strata_bench.py's results.json
# Every cell is recomputed from the individual requests in results.json, with the statistics strata_bench.py uses
# (median and range over the requests that returned a token, rounded to 3 places before printing).
# The agent row adds two cells the tool prints as "see below": the reused tokens at the last turn and the prompt
# speed over the follow-up turns. The 4K/16K/32K rows give the generated tokens as counted (the tool prints "24 cap").
# The other cells are checked against the Results table that strata_bench.py wrote into its own README.md.
TEMPLATE_HEAD = ["| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | "
                 "Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |",
                 "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]


def sb_stat(values):
    v = [x for x in values if isinstance(x, (int, float))]
    if not v:
        return None
    return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}


def sb_fmt(s, digits=1):
    if not s:
        return "not measured"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}-{s['max']:.{digits}f})"


def sb_template_rows(results_path, label):
    """[(row cells), ...] for one strata_bench.py results.json; cells as strings."""
    R = json.load(open(results_path, encoding="utf-8"))["results"]
    rows = []
    good = [q for q in R["chat"]["requests"] if q["ok"]]
    if good:
        rows.append([f"{label}, short chat", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0), "0",
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)), "not measured",
                     sb_fmt(sb_stat(q["decode_tps"] for q in good)), sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    for k, v in R["prompts"].items():
        good = [q for q in v["requests"] if q["ok"]]
        rows.append([f"{label}, {k} prompt, fresh", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0),
                     sb_fmt(sb_stat(q["reused_tokens"] or 0 for q in good), 0),
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)),
                     sb_fmt(sb_stat(q["prompt_tps"] for q in good)), "not measured",
                     sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    a = R.get("agent")
    if a:
        follow = [[d for d in s if d["ok"] and d["turn"] > 0] for s in a["sessions"]]
        follow = [s for s in follow if s]
        turns = [d for s in follow for d in s]
        rows.append([f"{label}, agent session, follow-up turns",
                     sb_fmt(sb_stat(s[-1]["prompt_tokens"] for s in follow), 0) + " at the last turn",
                     sb_fmt(sb_stat(s[-1]["reused_tokens"] for s in follow), 0) + " at the last turn",
                     "up to 64", str(len(follow)), sb_fmt(sb_stat(d["prompt_tps"] for d in turns)),
                     sb_fmt(sb_stat(d["decode_tps"] for d in turns)), sb_fmt(sb_stat(d["ttft_s"] for d in turns), 2)])
    return rows


def sb_tool_rows(readme_path):
    """The Results table rows that strata_bench.py wrote into its README.md, keyed by configuration."""
    out, on = {}, False
    for line in open(readme_path, encoding="utf-8"):
        if line.startswith("| Configuration |"):
            on = True
            continue
        if on and line.startswith("| ---"):
            continue
        if on and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[cells[0]] = cells
        elif on:
            break
    return out


def sb_check(rows, label, readme_path):
    """Differences between our rows and the tool's own table (the cells we fill differently are skipped)."""
    tool, bad = sb_tool_rows(readme_path), []
    for r in rows:
        key = r[0][len(label) + 2:]
        t = tool.get(key)
        if t is None:
            bad.append(f"{label} {key}: not in the tool's README")
            continue
        for i, (mine, theirs) in enumerate(zip(r, t)):
            if i == 0:
                continue
            if key.endswith("prompt, fresh") and i == 3:
                # the tool prints "24 cap"; we print the counted tokens, which must all be 24
                if theirs != "24 cap" or mine != "24 (24-24)":
                    bad.append(f"{label} {key} generated: {mine} vs {theirs}")
                continue
            if key.startswith("agent") and i in (2, 5):
                if theirs != "see below":
                    bad.append(f"{label} {key} col {i}: tool has {theirs}")
                continue
            if mine != theirs:
                bad.append(f"{label} {key} col {i}: {mine} vs {theirs}")
    return bad


def md_rows(rows):
    return ["| " + " | ".join(r) + " |" for r in rows]


def readme_has(readme_path, lines):
    """True when the README carries these table lines, in order, as one block."""
    if not os.path.isfile(readme_path):
        return False
    text = open(readme_path, encoding="utf-8").read()
    return "\n".join(lines) in text


# ---- per-load numbers, recomputed from the raw files
def bench(cfg):
    r = json.load(open(results_json(cfg), encoding="utf-8"))
    R = r["results"]
    # medians recomputed from the individual requests, not copied from the file's summary fields
    ok = lambda reqs: [q for q in reqs if q.get("ok")]
    chat = ok(R["chat"]["requests"])
    out = {
        "chat_decode_tok/s": rnd(med([q["decode_tps"] for q in chat]), 2),
        "chat_first_token_(s)": rnd(med([q["ttft_s"] for q in chat]), 2),
    }
    for k in ("4K", "16K", "32K"):
        qs = ok(R["prompts"][k]["requests"])
        out[f"{k}_prompt_tok/s"] = rnd(med([q["prompt_tps"] for q in qs]), 2)
        out[f"{k}_first_token_(s)"] = rnd(med([q["ttft_s"] for q in qs]), 2)
    turns = [t for s in R["agent"]["sessions"] for t in s if t.get("ok")]
    later = [t for t in turns if t["turn"] > 0]
    out["agent_decode_tok/s"] = rnd(med([t["decode_tps"] for t in later]), 2)  # turns 1-5, as strata_bench (n=15)
    out["agent_turn_first_token_(s)"] = rnd(med([t["ttft_s"] for t in later]), 2)
    hits = []
    for s in R["agent"]["sessions"]:
        prompt = sum(t["prompt_tokens"] for t in s if t["turn"] > 0)
        reused = sum(t["reused_tokens"] for t in s if t["turn"] > 0)
        hits.append(100.0 * reused / prompt)
    out["agent_cache_hit_%"] = rnd(med(hits), 2)
    out["2_clients_total_tok/s"] = rnd(med([x["total_tps"] for x in R["clients"]["rounds"]]), 2)
    out["_ram_gib"] = r["machine"]["ram_gib"]
    out["_chat"] = [q["decode_tps"] for q in chat]
    out["_chat_ttft"] = [q["ttft_s"] for q in chat]
    return out


def mirror(cfg):
    runs = {}
    for f in glob.glob(p(cfg, "mirror", "mirror-*-run*.json")):
        b = os.path.basename(f)[len("mirror-"):-len(".json")]
        s, n = b.rsplit("-run", 1)
        runs[(s, int(n))] = {x["prompt"]: x for x in json.load(open(f, encoding="utf-8"))["runs"]}
    cold_short = [runs[(s, 1)]["short"]["decode_tok_s"] for s in ("default", "24000")]
    warm_short = [runs[(s, n)]["short"]["decode_tok_s"] for s in ("default", "24000") for n in (2, 3)]
    c24 = runs[("24000", 1)]["long-24000"]
    w24 = [runs[("24000", n)]["long-24000"] for n in (2, 3)]
    return {
        "mirror_short_decode_cold": rnd(med(cold_short), 1),
        "mirror_short_decode_warm_runs2-3": rnd(med(warm_short), 1),
        "mirror_24000_prefill_tok_s_cold": rnd(c24["prefill_tok_s"], 1),
        "mirror_24000_ttft_s_cold": rnd(c24["ttft_s"], 1),
        "mirror_24000_ttft_s_warm_runs2-3": rnd(med([x["ttft_s"] for x in w24]), 1),
        "mirror_24000_cached_tokens_warm": rnd(med([x["cached_tokens"] for x in w24]), 1),
    }


def needle(cfg):
    n = json.load(open(p(cfg, "needle", "needle.json"), encoding="utf-8"))
    lad = json.load(open(p(cfg, "needle", "ladder.json"), encoding="utf-8"))
    return {"needle_32k": f"{sum(x['found'] for x in n)}/{len(n)}",
            "needle_ladder_8k-60k": f"{sum(x['found'] for x in lad)}/{len(lad)}", "_ladder": lad}


def memory(cfg, ram_gib):
    m = [int(l.split()[1]) for l in open(p(cfg, "memavail.txt"), encoding="utf-8") if l.strip()]
    v = [int(l.split()[1]) for l in open(p(cfg, "vram.txt"), encoding="utf-8") if l.strip()]
    # LABEL.txt: peak RAM = MemTotal - min MemAvailable (container), in GB; MemTotal = results.json machine.ram_gib
    return {"ram_peak_gb": rnd((ram_gib * 1024 - min(m)) * 2 ** 20 / 1e9, 2), "vram_peak_gib": rnd(max(v) / 2 ** 30, 2)}


DRAFT = re.compile(r"drafts accepted (\d+) of (\d+)")


def drafts(log_path):
    """MTP drafts accepted and offered, summed over every request line of one engine log."""
    acc = tot = 0
    for line in open(log_path, encoding="utf-8", errors="replace"):
        m = DRAFT.search(line)
        if m:
            acc, tot = acc + int(m.group(1)), tot + int(m.group(2))
    return acc, tot


def load_lines(log_path):
    """What the engine did with the expert cache right after loading: the resize line and the pressure-guard lines."""
    grow, guards = None, 0
    for line in open(log_path, encoding="utf-8", errors="replace"):
        m = re.search(r"the expert cache (\d+) -> (\d+) experts \(([\d.]+) GiB\) for the VRAM free now, (\d+) MiB left",
                      line)
        if m and grow is None:
            grow = (int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4)))
        if "VRAM pressure guard" in line:
            guards += 1
    return grow, guards


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return s


def pct(a, b):
    return f"{(a / b - 1) * 100:+.1f}%"


def fmt(x):
    if isinstance(x, float):
        return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"
    return str(x)


def same(v, s):
    """A recomputed value against a CSV cell (numbers within 1e-9, text as text)."""
    if isinstance(v, str) or not isinstance(num(s), float):
        return str(v) == str(s)
    return abs(v - float(s)) < 1e-9


def demo_parts(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "demo", "[1-5]-*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        out[d["id"]] = {"reasoning": d.get("reasoning") or "", "answer": d.get("answer") or "",
                        "tool_calls": json.dumps(d.get("tool_calls") or [], sort_keys=True)}
    return out


def main():
    got, extra = {}, {}
    for c in ALL:
        b = bench(c)
        row = {k: v for k, v in b.items() if not k.startswith("_")}
        if c in FULL:
            row.update(mirror(c))
            ne = needle(c)
            row.update({k: v for k, v in ne.items() if not k.startswith("_")})
            extra[c] = {"ladder": ne["_ladder"]}
        row.update(memory(c, b["_ram_gib"]))
        a, t = drafts(p(c, "engine.log"))
        row["mtp_drafts_accepted"], row["mtp_drafts_total"] = float(a), float(t)
        row["mtp_acceptance_pct"] = rnd(100.0 * a / t, 1)
        got[c] = row
        extra.setdefault(c, {}).update({"chat": b["_chat"], "chat_ttft": b["_chat_ttft"],
                                        "load": load_lines(p(c, "engine.log"))})

    bad, n_checked = [], 0

    # ---- SUMMARY.csv: every numeric and result column we recompute, all 8 loads
    summary = {r["config"]: r for r in read_csv(p("SUMMARY.csv"))}
    for c in ALL:
        for k, v in got[c].items():
            n_checked += 1
            if not same(v, summary[c].get(k)):
                bad.append(f"SUMMARY {c} {k}: recomputed {v} vs {summary[c].get(k)}")
    for c in REP:          # strata_bench only: no mirror, no needle
        n_checked += 1
        if summary[c]["needle_32k"] != "0/0" or summary[c]["mirror_short_decode_cold"] != "":
            bad.append(f"SUMMARY {c}: a repeat load has needle or mirror values")

    # ---- the #505 reference (poly.11, 2026-12-06): its SUMMARY.csv row, MTP from its engine log
    ref = {r["config"]: r for r in read_csv(os.path.join(PR505, "SUMMARY.csv"))}
    for c in ("P11-qwen4-q4kxl", "P11-qwen36-q4km"):
        a, t = drafts(os.path.join(PR505, c, "engine.log"))
        ref[c] = {**ref[c], "mtp_acceptance_pct": f"{100.0 * a / t:.1f}"}

    # ---- COMPARE-poly11-poly12.csv
    compare = read_csv(p("COMPARE-poly11-poly12.csv"))
    drift = "poly11_today_vs_pr505 (run-to-run drift reference)"
    for r in compare:
        c12, c11 = PAIR[r["family"]]
        k = r["metric"]
        v12, v11, v05 = got[c12][k], got[c11][k], num(ref[c11][k])
        for v, col in ((v12, "poly12_today"), (v11, "poly11_today"), (v05, "poly11_pr505_2026-12-06")):
            n_checked += 1
            if not same(v, r[col]):
                bad.append(f"COMPARE {r['family']} {k} {col}: recomputed {v} vs {r[col]}")
        if isinstance(v12, float):
            n_checked += 2
            if pct(v12, v11) != r["poly12_vs_poly11_today"]:
                bad.append(f"COMPARE {r['family']} {k} change: {pct(v12, v11)} vs {r['poly12_vs_poly11_today']}")
            if pct(v11, v05) != r[drift]:
                bad.append(f"COMPARE {r['family']} {k} drift: {pct(v11, v05)} vs {r[drift]}")

    # ---- COMPARE-qwen4-repeat-loads.csv (medians of the three loads per version, rounded to 1 place as the CSV
    # prints them; the change is taken between those rounded medians, as in the CSV)
    rep = read_csv(p("COMPARE-qwen4-repeat-loads.csv"))
    rep_rows = []
    for r in rep:
        k = r["metric"]
        vals = {v: [got[c][k] for c in Q4_LOADS[v]] for v in Q4_LOADS}
        m12, m11 = rnd(med(vals["poly12"]), 1), rnd(med(vals["poly11"]), 1)
        for v, cs in Q4_LOADS.items():
            for c, x in zip(cs, vals[v]):
                col = f"{v} {c}"
                n_checked += 1
                if not same(x, r[col]):
                    bad.append(f"REPEAT {k} {col}: recomputed {x} vs {r[col]}")
        n_checked += 3
        if not same(m12, r["poly12_median_of_loads"]) or not same(m11, r["poly11_median_of_loads"]):
            bad.append(f"REPEAT {k} medians: {m12} / {m11} vs {r['poly12_median_of_loads']} / {r['poly11_median_of_loads']}")
        if pct(m12, m11) != r["poly12_vs_poly11"]:
            bad.append(f"REPEAT {k} change: {pct(m12, m11)} vs {r['poly12_vs_poly11']}")
        rep_rows.append((k, vals, m12, m11, pct(m12, m11)))

    # ---- DEMO-DIFF.csv: identical or differs, recomputed from the reply files
    demo_sets = {"poly.12 vs poly.11 (same day)": lambda c: (p(c), p(PAIR_OF[c])),
                 "poly.12 vs poly.11 (#505)": lambda c: (p(c), os.path.join(PR505, PAIR_OF[c])),
                 "poly.11 vs poly.11 (run-to-run drift reference)": lambda c: (p(c), os.path.join(PR505, c))}
    PAIR_OF = {"P12-qwen4-q4kxl": "P11-qwen4-q4kxl", "P12-qwen36-q4km": "P11-qwen36-q4km"}
    demo_count = {}
    for r in read_csv(p("DEMO-DIFF.csv")):
        cfg = r["config"].split(" ")[0]
        a_dir, b_dir = demo_sets[r["comparison"]](cfg)
        a, b = demo_parts(a_dir)[r["prompt"]][r["part"]], demo_parts(b_dir)[r["prompt"]][r["part"]]
        mine = "identical" if a == b else "differs"
        n_checked += 1
        if mine != r["result"]:
            bad.append(f"DEMO-DIFF {r['comparison']} {cfg} {r['prompt']} {r['part']}: {mine} vs {r['result']}")
        key = (r["comparison"], r["part"])
        demo_count.setdefault(key, [0, 0, []])
        demo_count[key][0 if mine == "differs" else 1] += 1
        if mine == "identical":
            demo_count[key][2].append(f"{'Qwen4' if 'qwen4' in cfg else 'Qwen3.6'} {r['prompt']}")

    # ---- report-template Results table, every load, checked against the tool's own tables
    trows = {}
    for c in ALL:
        rj = results_json(c)
        rows = sb_template_rows(rj, LABEL[c])
        n_checked += 1
        bad += sb_check(rows, LABEL[c], os.path.join(os.path.dirname(rj), "README.md"))
        trows[c] = rows
    # README carries the poly.12 rows: load 1 of Qwen4 in full, the two repeat loads' short chat, Qwen3.6 in full
    readme_rows = (trows["P12-qwen4-q4kxl"] + trows["P12-qwen4-rep1"][:1] + trows["P12-qwen4-rep2"][:1]
                   + trows["P12-qwen36-q4km"])
    template = TEMPLATE_HEAD + md_rows(readme_rows)
    readme = os.path.join(HERE, "README.md")
    if not os.path.isfile(readme):
        readme = os.path.join(HERE, "README.draft.md")
    n_checked += 1
    if not readme_has(readme, template):
        bad.append(f"{os.path.basename(readme)} does not carry the template Results table as written here")

    # ---- tables.md
    L = ["# Tables (written by tables.py from the raw files; do not edit by hand)", "",
         "Numbers are recomputed from `A/*/results.json`, `mirror/*.json`, `needle/*.json`, `demo/*.json`, `engine.log`,",
         "`memavail.txt` and `vram.txt` of each load. The #505 column is poly.11 on 2026-12-06 (the same binary as poly.11",
         "here), read from `../2026-12-06-rx6700xt-poly11-hip/`. Medians over 3 runs (chat: 9 requests; agent: 15 turns).",
         "tok/s = tokens per second; s = seconds.", ""]

    L.append("## Report-template Results table (strata_bench.py, poly.12)")
    L.append("")
    L += template
    L.append("")
    L.append("Medians and ranges over the requests that returned a token. The agent rows cover turns 1-5 of 3 sessions.")
    L.append("The two repeat loads ran `strata_bench.py` only; their other rows are in the next table.")
    L.append("")

    L.append("## Report-template rows of the other loads")
    L.append("")
    L += TEMPLATE_HEAD
    L += md_rows(trows["P12-qwen4-rep1"][1:] + trows["P12-qwen4-rep2"][1:])
    for c in ("P11-qwen4-q4kxl", "P11-qwen4-rep1", "P11-qwen4-rep2", "P11-qwen36-q4km"):
        L += md_rows(trows[c])
    L.append("")

    M = [("chat_decode_tok/s", "Chat, writing (tok/s)"), ("chat_first_token_(s)", "Chat, first token (s)"),
         ("4K_prompt_tok/s", "4K prompt, reading (tok/s)"), ("4K_first_token_(s)", "4K prompt, first token (s)"),
         ("16K_prompt_tok/s", "16K prompt, reading (tok/s)"), ("16K_first_token_(s)", "16K prompt, first token (s)"),
         ("32K_prompt_tok/s", "32K prompt, reading (tok/s)"), ("32K_first_token_(s)", "32K prompt, first token (s)"),
         ("agent_decode_tok/s", "Agent session, writing (tok/s)"),
         ("agent_turn_first_token_(s)", "Agent turn, first token (s)"), ("agent_cache_hit_%", "Agent cache hit (%)"),
         ("2_clients_total_tok/s", "2 clients, total writing (tok/s)"),
         ("mirror_short_decode_cold", "mirror.py short, writing, cold (tok/s)"),
         ("mirror_short_decode_warm_runs2-3", "mirror.py short, writing, warm (tok/s)"),
         ("mirror_24000_prefill_tok_s_cold", "mirror.py 24K, reading, cold (tok/s)"),
         ("mirror_24000_ttft_s_cold", "mirror.py 24K, first token, cold (s)"),
         ("mirror_24000_ttft_s_warm_runs2-3", "mirror.py 24K, first token, warm (s)"),
         ("needle_32k", "Needle at 32k (found)"), ("needle_ladder_8k-60k", "Needle ladder 8k-60k (found)"),
         ("mtp_acceptance_pct", "MTP drafts accepted (%)"), ("vram_peak_gib", "Peak VRAM (GiB)"),
         ("ram_peak_gb", "Peak RAM in use (GB)")]
    TITLE = {"qwen4": "Qwen4-35B-A3B UD-Q4_K_XL, 64K: poly.12 against poly.11 (first load of each)",
             "qwen36": "Qwen3.6-35B-A3B UD-Q4_K_M, 64K, tail skip 6: poly.12 against poly.11"}
    for fam in ("qwen4", "qwen36"):
        c12, c11 = PAIR[fam]
        L.append(f"## {TITLE[fam]}")
        L.append("")
        L.append("| Metric | poly.12 | poly.11 | poly.11 in #505 | poly.12 vs poly.11 | poly.11 vs #505 (drift) |")
        L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for k, label in M:
            v12, v11, v05 = got[c12][k], got[c11][k], num(ref[c11][k])
            ch = "" if isinstance(v12, str) else pct(v12, v11)
            dr = "" if isinstance(v12, str) else pct(v11, v05)
            L.append(f"| {label} | {fmt(v12)} | {fmt(v11)} | {fmt(v05)} | {ch} | {dr} |")
        L.append("")

    L.append("## Qwen4: all three loads per version (strata_bench.py)")
    L.append("")
    L.append("Loads ran in this order: poly.12 Qwen4 load 1, poly.12 Qwen3.6, poly.11 Qwen4 load 1, poly.11 Qwen3.6, then")
    L.append("poly.11 repeat 1, poly.12 repeat 1, poly.11 repeat 2, poly.12 repeat 2. Medians of the three loads are rounded to")
    L.append("1 place and the change is taken between them, as in `COMPARE-qwen4-repeat-loads.csv`.")
    L.append("")
    L.append("| Metric | poly.12 load 1 | poly.12 repeat 1 | poly.12 repeat 2 | poly.11 load 1 | poly.11 repeat 1 | "
             "poly.11 repeat 2 | poly.12 median | poly.11 median | Change |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    names = dict(M)
    for k, vals, m12, m11, ch in rep_rows:
        L.append(f"| {names.get(k, k)} | " + " | ".join(fmt(x) for x in vals["poly12"] + vals["poly11"])
                 + f" | {fmt(m12)} | {fmt(m11)} | {ch} |")
    L.append("")

    L.append("## Qwen4 short chat, every request (strata_bench.py, 9 per load, in the order sent)")
    L.append("")
    L.append("| Load | Writing (tok/s) | First token (s) |")
    L.append("| --- | --- | --- |")
    for c in Q4_LOADS["poly12"] + Q4_LOADS["poly11"]:
        L.append(f"| {LABEL[c]} | " + ", ".join(f"{x:.1f}" for x in extra[c]["chat"]) + " | "
                 + ", ".join(f"{x:.2f}" for x in extra[c]["chat_ttft"]) + " |")
    L.append("")

    L.append("## Expert cache right after loading (engine.log)")
    L.append("")
    L.append("| Load | Experts at load | Experts after the first resize | GiB | VRAM left (MiB) | VRAM pressure guard lines |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for c in ALL:
        g, n = extra[c]["load"]
        L.append(f"| {LABEL[c]} | {g[0]:,} | {g[1]:,} | {g[2]} | {g[3]} | {n} |" if g else f"| {LABEL[c]} | | | | | {n} |")
    L.append("")

    L.append("## Demo replies (5 prompts x 2 families, temperature 0): parts that differ")
    L.append("")
    L.append("| Comparison | Part | Differ | Identical | Identical ones |")
    L.append("| --- | --- | ---: | ---: | --- |")
    for (comp, part), (d, i, which) in demo_count.items():
        L.append(f"| {comp} | {part} | {d} | {i} | {', '.join(which) if part != 'tool_calls' else 'all'} |")
    L.append("")

    L.append("## Needle ladder (needle_bench.py, thinking off; 3 depths per step: 10%, 50%, 90%)")
    L.append("")
    L.append("| Load | Step | Prompt tokens | Found |")
    L.append("| --- | --- | ---: | ---: |")
    for c in FULL:
        lad = extra[c]["ladder"]
        for step in dict.fromkeys(x["length"] for x in lad):
            xs = [x for x in lad if x["length"] == step]
            L.append(f"| {LABEL[c]} | {step} | {min(x['prompt_tokens'] for x in xs):,} to "
                     f"{max(x['prompt_tokens'] for x in xs):,} | {sum(x['found'] for x in xs)}/{len(xs)} |")
    L.append("")

    L.append("## Check")
    L.append("")
    status = "MATCH" if not bad else "MISMATCH"
    L.append(f"{status}: {n_checked} checks of recomputed values against SUMMARY.csv, COMPARE-poly11-poly12.csv, "
             f"COMPARE-qwen4-repeat-loads.csv, DEMO-DIFF.csv, the tool's own tables and README.md, {len(bad)} differ.")
    L += [f"- {b}" for b in bad]
    L.append("")
    with open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"{status}: {n_checked} values checked, {len(bad)} differ")
    for b in bad:
        print(" ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
