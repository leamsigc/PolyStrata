"""Recompute the tables in tables.md from the raw JSON in this folder and check them against SUMMARY.csv and
COMPARE-poly12-poly13.csv.

It also writes the Results table of the report template in docs/COMMUNITY_BENCHMARKS.md from each
<config>/B-strata_bench/B-official/<run>/results.json, checks it against the table strata_bench.py wrote into the
README.md beside it, and checks that this folder's README.md carries it unchanged.

Adapted from 2026-12-05-rx6700xt-poly10-official-baseline/tables.py. strata_bench.py's --out DIR writes its files into
a dated folder inside DIR, so results.json is found with a glob.

Run: python tables.py   (writes tables.md next to this file; the checks go to stderr; exit 1 on a mismatch)
"""
import json, glob, csv, statistics as st, re, sys, os
import statistics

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



E = os.path.dirname(os.path.abspath(__file__))


def bdir(run_dir):
    """The dated folder strata_bench.py wrote inside --out DIR (exactly one)."""
    f = glob.glob(os.path.join(run_dir, "*", "results.json"))
    if len(f) != 1:
        sys.exit(f"expected one results.json under {run_dir}, found {len(f)}")
    return os.path.dirname(f[0])


CFGS = [r["config"] for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))]
SUM = {r["config"]: r for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))}
def med(v): return st.median(v) if v else None
def rng(v, f="{:,.1f}"):
    v=[x for x in v if x is not None]
    return "—" if not v else f"{f.format(st.median(v))} ({f.format(min(v))}–{f.format(max(v))})"
out=[];p=out.append;mism=[]
def chk(cfg,col,mine,tol=0.051):
    s=SUM[cfg][col]
    if s=="" and mine is None: return
    if s=="" or mine is None or abs(float(s)-mine)>tol*max(1,abs(mine)): mism.append((cfg,col,s,mine))
A=[];B=[];X=[]
for c in CFGS:
    rows={}
    nfiles={}
    for kind in ["default","24000"]:
        fs=sorted(glob.glob(f"{E}/{c}/A-polystrata-benchmark/A-{kind}-run*.json")); nfiles[kind]=len(fs)
        for f in fs:
            for r in json.load(open(f))["runs"]:
                key=r["prompt"] if r["prompt"]!="long-24000" else "24000"
                rows.setdefault(key,[]).append(r)
    def g(k,fld): return [r[fld] for r in rows.get(k,[])]
    short,p3k,p10k="short","long-2000","long-8000"
    allr=[r for rs in rows.values() for r in rs]
    off=sum(r["mtp_offered"] for r in allr); mtp=sum(r["mtp_accepted"] for r in allr)/off if off else None
    accs=[r["mtp_acceptance"] for r in allr if r.get("mtp_acceptance") is not None]
    A.append((c,rows,short,p3k,p10k,mtp,nfiles))
    chk(c,"A_short_decode",med(g(short,"decode_tok_s")))
    chk(c,"A_3K_prefill",med(g(p3k,"prefill_tok_s")))
    chk(c,"A_10K_prefill",med(g(p10k,"prefill_tok_s")))
    chk(c,"A_31K_prefill",med(g("24000","prefill_tok_s")))
    chk(c,"A_31K_ttft_s",med(g("24000","ttft_s")))
    chk(c,"A_31K_decode",med(g("24000","decode_tok_s")))
    chk(c,"A_mtp_acceptance_median",med(accs),0.002)
    R=json.load(open(f"{bdir(f'{E}/{c}/B-strata_bench/B-official')}/results.json"))["results"]
    bfail=sum(1 for q in R["chat"]["requests"] if not q["ok"])+len(R["failures"])+R["clients"]["errors"]
    B.append((c,R,bfail))
    chk(c,"B_chat_decode",R["chat"]["decode_tps"]["median"]); chk(c,"B_4K_prompt",R["prompts"]["4K"]["prompt_tps"]["median"])
    chk(c,"B_16K_prompt",R["prompts"]["16K"]["prompt_tps"]["median"]); chk(c,"B_agent_decode",R["agent"]["turn_decode_tps"]["median"])
    chk(c,"B_agent_first_token_s",R["agent"]["turn_ttft_s"]["median"])
    chk(c,"B_2clients_total",R["clients"]["total_tps"]["median"])
    L=list(csv.DictReader(open(f"{E}/{c}/loads.csv")))
    er=list(csv.DictReader(open(f"{E}/{c}/engine-requests.csv")))
    chk(c,"loads",len(L),0); chk(c,"loads_healthy",sum(1 for l in L if l["health_loaded"]=="True"),0); chk(c,"engine_requests",len(er),0)
    X.append((c,L,len(er)))
names={"qwen36-ud-q4_k_m":"Qwen3.6-35B-A3B UD-Q4_K_M","groot-q4_k_m":"Groot 19B-A3B Q4_K_M","qwen4-ud-q4_k_xl":"Qwen4-35B-A3B UD-Q4_K_XL","inkling-ud-q4_k_xl":"Inkling 2 Mini UD-Q4_K_XL"}
trows, tbad = [], []
for c in CFGS:
    d = bdir(f"{E}/{c}/B-strata_bench/B-official")
    rows = sb_template_rows(f"{d}/results.json", names[c])
    tbad += sb_check(rows, names[c], f"{d}/README.md")
    trows += rows
template = TEMPLATE_HEAD + md_rows(trows)
if not readme_has(f"{E}/README.md", template):
    tbad.append("README.md does not carry the template Results table as written here")
p("#### Report-template Results table (B: strata_bench.py, results.json)\n")
out.extend(template)
p("")
p("#### Headline (medians; A = 3 fresh loads per prompt, B = strata_bench)\n")
p("| Model | Experts in VRAM (load 1) | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | B 2-client total | MTP kept (A) |")
p("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
TOT={"qwen36-ud-q4_k_m":10496,"groot-q4_k_m":5248,"qwen4-ud-q4_k_xl":10496,"inkling-ud-q4_k_xl":3072}
for (c,rows,short,p3k,p10k,mtp,_),(_,R,_),(_,L,_) in zip(A,B,X):
    m=lambda k,f: med([r[f] for r in rows[k]])
    p(f"| {names[c]} | {int(L[0]['expert_slots_vram']):,} of {TOT[c]:,} | {m(short,'decode_tok_s'):.1f} | {m('24000','prefill_tok_s'):,.0f} | {m('24000','decode_tok_s'):.1f} | {R['chat']['decode_tps']['median']:.1f} | {R['prompts']['4K']['prompt_tps']['median']:,.0f} | {R['prompts']['16K']['prompt_tps']['median']:,.0f} | {R['clients']['total_tps']['median']:.1f} | {f'{mtp*100:.0f}%' if mtp else 'drafting off'} |")
p("\n#### A detail: polystrata.py benchmark, median (min–max) of 3 fresh loads; the short prompt is pooled over all 6 loads\n")
p("| Model | Prompt, tokens | Prefill, tok/s | Decode, tok/s | TTFT, s | Peak card VRAM |")
p("| --- | ---: | ---: | ---: | ---: | ---: |")
for c,rows,*_ in A:
    for k,rs in rows.items():
        pts=sorted({r['prompt_tokens'] for r in rs})
        p(f"| {names[c]} | {'/'.join(f'{x:,}' for x in pts)} | {rng([r['prefill_tok_s'] for r in rs])} | {rng([r['decode_tok_s'] for r in rs])} | {rng([r['ttft_s'] for r in rs],'{:.2f}')} | {max(r['vram_peak_gib'] for r in rs):.2f} GiB |")

# ---- poly.12 against poly.13, same day, same expert-profile snapshot, strata_bench.py only
def brows(path):
    R_ = json.load(open(path))["results"]
    o = {"chat_decode": R_["chat"]["decode_tps"]["median"], "agent_decode": R_["agent"]["turn_decode_tps"]["median"],
         "clients_total": R_["clients"]["total_tps"]["median"]}
    for k, v in R_["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"] = v["prompt_tps"]["median"]
    return o
f1 = lambda x: "" if x is None else f"{x:.1f}"
CMP = list(csv.DictReader(open(f"{E}/COMPARE-poly12-poly13.csv")))
cbad = []; crows = []
LABEL = {"chat_decode": "chat decode", "agent_decode": "agent decode", "clients_total": "2-client total",
         "prompt_4K": "4K prefill", "prompt_16K": "16K prefill"}
for c in CFGS:
    cd = f"{E}/{c}-compare/B-strata_bench"
    if not os.path.isdir(cd): continue
    pairs = sorted({int(x) for x in re.findall(r"pair(\d+)", " ".join(os.listdir(cd)))})
    P12 = [brows(f"{bdir(f'{cd}/P12-pair{k}')}/results.json") for k in pairs]
    P13 = [brows(f"{bdir(f'{cd}/P13-pair{k}')}/results.json") for k in pairs]
    OLD = brows(f"{bdir(f'{cd}/P13-oldfile')}/results.json") if os.path.isdir(f"{cd}/P13-oldfile") else None
    for k in P13[0]:
        a = [r[k] for r in P12]; b = [r[k] for r in P13]; ma, mb = med(a), med(b)
        row = [c, k, str(len(pairs)), " / ".join(f1(x) for x in a), " / ".join(f1(x) for x in b), f1(ma), f1(mb),
               f"{100*(mb/ma-1):+.1f}%", f1(OLD[k]) if OLD else "", f"{100*(OLD[k]/mb-1):+.1f}%" if OLD else ""]
        crows.append(row)
        ref = next((r for r in CMP if r["config"] == c and r["strata_bench_metric"] == k), None)
        if ref is None or list(ref.values()) != row: cbad.append((c, k, row, ref and list(ref.values())))
if len(crows) != len(CMP): cbad.append(("row count", len(crows), len(CMP)))
p("\n#### poly.12 against poly.13 (strata_bench.py, one fresh load per version per pair, same expert-profile snapshot)\n")
p("Per-load medians as the tool reports them, in tok/s; the change is poly.13's median over poly.12's. The last column is")
p("the single UNOFFICIAL poly.13 load on the older Qwen4 shard 1 file, against poly.13 on the pinned file.\n")
p("| Model | Metric | Pairs | poly.12 per load | poly.13 per load | poly.12 median | poly.13 median | Change | poly.13, older Qwen4 file (unofficial) |")
p("| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |")
for r in crows:
    p(f"| {names[r[0]]} | {LABEL[r[1]]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {r[8] + ' (' + r[9] + ')' if r[8] else '—'} |")
p("\n#### Loads\n")
p("| Folder | Loads | Engine requests | Experts in VRAM per load | CPU threads | Conversation cache | Images |")
p("| --- | ---: | ---: | --- | --- | --- | --- |")
for fdir in sorted(glob.glob(f"{E}/*/loads.csv")):
    L = list(csv.DictReader(open(fdir))); er = list(csv.DictReader(open(os.path.dirname(fdir) + "/engine-requests.csv")))
    hl = {l["health_loaded"] for l in L}
    p(f"| {os.path.basename(os.path.dirname(fdir))} | {len(L)} ({'all healthy' if hl=={'True'} else hl}) | {len(er)} | "
      f"{', '.join(l['run'] + ' ' + l['expert_slots_vram'] for l in L)} | {'/'.join(sorted({l['cpu_threads'] for l in L}))} | "
      f"{'/'.join(sorted({l['conversation_cache_mib'] for l in L}))} MiB | {'off' if {l['images'] for l in L}=={'False'} else 'on'} |")
with open(f"{E}/tables.md", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print("\n<!-- checks -->",file=sys.stderr)
for c,_,_,_,_,_,nf in A:
    if nf!={"default":3,"24000":3}: print("FILECOUNT",c,nf,file=sys.stderr)
for c,_,bf in B:
    if bf: print("BFAIL",c,bf,file=sys.stderr)
print("SUMMARY mismatches:",mism,file=sys.stderr)
print("COMPARE mismatches:",cbad,file=sys.stderr)
print("template table mismatches:", tbad, file=sys.stderr)
sys.exit(1 if (mism or tbad or cbad) else 0)
