"""build-p13-export.py - export of the PolyStrata poly.13 official baseline on the RX 6700 XT (run with python3 -I on <container>).
Layout as #452 (per-model folders with setup/, A-polystrata-benchmark/, B-strata_bench/, metrics/, journal/, engine-requests.csv,
loads.csv, experts-at-load.txt, server-starts.txt), plus <model>-compare/ folders for the same-day poly.12 vs poly.13 strata_bench pairs.
Scrubbed (paths, host names, addresses, names, unit names), LF only, SHA256SUMS over every file."""
import os, re, sys, json, glob, csv, socket, hashlib, shutil, statistics, datetime, subprocess
N = "poly13-official-rx6700xt-20261212"
J = "<job-dir>"; R = J + "/results"; X = J + "/" + N
P13 = "<poly13-dir>"; P12 = "<poly12-dir>"; P11 = "<path>"
MODELS = ["qwen36-ud-q4_k_m", "groot-q4_k_m", "inkling-ud-q4_k_xl", "qwen4-ud-q4_k_xl"]
NAMES = {"qwen36-ud-q4_k_m": "Qwen3.6-35B-A3B UD-Q4_K_M", "groot-q4_k_m": "Groot 19B-A3B Q4_K_M",
         "inkling-ud-q4_k_xl": "Inkling 2 Mini UD-Q4_K_XL", "qwen4-ud-q4_k_xl": "Qwen4-35B-A3B UD-Q4_K_XL"}
FAM = {"qwen36-ud-q4_k_m": ("qwen36", "UD-Q4_K_M"), "groot-q4_k_m": ("groot", "Q4_K_M"), "inkling-ud-q4_k_xl": ("inkling", "UD-Q4_K_XL"), "qwen4-ud-q4_k_xl": ("qwen4", "UD-Q4_K_XL")}
HOST = socket.gethostname(); USER = "f" + "iret"
OTHER_DIRS = sorted({m for m in re.findall(r"/opt/[A-Za-z0-9._-]+", open(J + "/setup-all.sh").read())})
SUBS = [(re.compile(r"192\.168\.\d+\.\d+"), "<lan-ip>"), (re.compile(r"\b10\.\d+\.\d+\.\d+\b"), "<ip>"), (re.compile(re.escape(HOST)), "<host>"),
        (re.compile(re.escape(P13) + r"/upstream"), "<poly13-checkout>"), (re.compile(re.escape(P13) + r"/data"), "<poly13-data>"), (re.compile(re.escape(P13)), "<poly13-dir>"),
        (re.compile(re.escape(P12) + r"/upstream"), "<poly12-checkout>"), (re.compile(re.escape(P12) + r"/data"), "<poly12-data>"), (re.compile(re.escape(P12)), "<poly12-dir>"),
        (re.compile(re.escape(P11) + r"/data/models/qwen4-UD-Q4_K_XL"), "<older-qwen4-files>"),
        (re.compile(re.escape(J)), "<job-dir>"),
        (re.compile(r"/opt/[A-Za-z0-9._/-]+"), "<path>"), (re.compile(r"<path>[A-Za-z0-9._/-]*"), "<path>"), (re.compile(r"<path>[A-Za-z0-9._/-]*"), "<path>"),
        (re.compile(r"polystrata-qwen(4|36)(\.service)?"), "<production-service>"),
        (re.compile(r"\b(<bench-unit>|<bench-unit>|<bench-unit>)(\.service)?"), "<bench-unit>"),
        (re.compile(r"\b[Cc][Tt] ?1[0-4][0-9]\b"), "<container>"), (re.compile(r"(?i)host[ -]?(six|[0-9])\b"), "<host>"), (re.compile(r"\b" + USER + r"\b"), "<user>"),
        (re.compile(r"\b(S" + "onny|F" + "oreman)\b"), "<role>")]
def clean(s):
    for r, t in SUBS: s = r.sub(t, s)
    return s.replace("\r\n", "\n").replace("\r", "\n")
def rd(p):
    try: return open(p, errors="replace").read()
    except OSError: return ""
def jl(p):
    try: return json.load(open(p))
    except Exception: return {}
def put(src, dst, text=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if text is None:
        b = open(src, "rb").read()
        if b"\0" in b[:4096]: return
        text = b.decode("utf-8", "replace")
    open(dst, "w", encoding="utf-8", newline="\n").write(clean(text))
def writecsv(h, rows, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(h); w.writerows([[clean(str(x)) for x in r] for r in rows])
def med(v):
    v = [x for x in v if x is not None]; return statistics.median(v) if v else None
def f1(v, d=1): return "" if v is None else f"{v:.{d}f}"

START = re.compile(r"^\[strata\] (\S+ \S+) engine started: (.*)$")
REQ = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
def segments(log):
    """engine log -> list of (start datetime, launch line, [lines])"""
    segs = []
    for l in log.splitlines():
        m = START.match(l)
        if m: segs.append([datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2), []])
        elif segs: segs[-1][2].append(l)
    return segs
def loads_of(d):
    o = []
    for l in rd(d + "/loads-start.csv").split():
        n, lab, t = l.split(","); o.append((int(n), lab, datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ")))
    return o
def seg_for(segs, t0, t1):
    c = [s for s in segs if t0 - datetime.timedelta(seconds=2) <= s[0] and (t1 is None or s[0] < t1)]
    return c[0] if c else None

shutil.rmtree(X, ignore_errors=True); os.makedirs(X)
FAIL = rd(R + "/FAILURES-raw.txt").strip()
SUMH = ["config", "model_name", "backend", "experts_in_vram_load1", "A_short_decode", "A_3K_prefill", "A_10K_prefill", "A_31K_prompt_tokens", "A_31K_prefill",
        "A_31K_ttft_s", "A_31K_decode", "A_mtp_acceptance_median", "B_chat_decode", "B_4K_prompt", "B_16K_prompt", "B_agent_first_token_s", "B_agent_decode",
        "B_2clients_total", "B_failed_requests", "loads", "loads_healthy", "engine_requests"]
summ, cmp_rows, loadlines = [], [], ["Engine load lines per load (expert placement, threads, caches), poly.13 official loads and the comparison loads.", ""]

def export_dir(c, d, dst, engine_logs):
    """copy one results dir (official or compare) with #452's layout; engine_logs: {label-prefix -> log text}"""
    ld = loads_of(d); lrows, rrows, expl, starts = [], [], [], []
    for i, (n, lab, t0) in enumerate(ld):
        t1 = ld[i + 1][2] if i + 1 < len(ld) else None
        log = engine_logs["P12"] if lab.startswith("P12") else engine_logs["P13old"] if lab == "P13-oldfile" else engine_logs["P13"]
        s = seg_for(segments(log), t0, t1)
        lines = s[2] if s else []
        ex = next((re.search(r"loaded in ([\d.]+) s; (\d+) of (\d+) routed experts in VRAM \(([\d.]+) GiB\), (\d+) CPU threads", l) for l in lines if "routed experts in VRAM" in l), None)
        cc = next((re.search(r"(\d+) MiB for up to (\d+) parked", l) for l in lines if "conversation cache sized" in l), None)
        h = jl(f"{d}/metrics/load{n}-health.json"); reqs = [REQ.search(l) for l in lines if REQ.search(l)]
        drafting = h.get("drafting") if isinstance(h.get("drafting"), str) else json.dumps(h.get("drafting")) if h.get("drafting") is not None else ""
        lrows.append([n, lab, s[0].strftime("%Y-%m-%d %H:%M:%SZ") if s else "", len(reqs), h.get("loaded", ""), h.get("max_context", ""), h.get("images", ""),
                      ex.group(2) if ex else "", round(float(ex.group(4)) * 1024) if ex else "", ex.group(5) if ex else "", ex.group(1) if ex else "",
                      cc.group(1) if cc else "", cc.group(2) if cc else "", drafting])
        for m in reqs: rrows.append([n, lab, *m.groups()])
        expl.append(f"load {n} ({lab}), engine started {s[0].strftime('%Y-%m-%d %H:%M:%SZ') if s else '?'}:")
        expl += ["  " + l for l in lines if re.search(r"loaded in|routed experts|conversation cache sized|tail skip|drafting|drafter|VRAM pressure|expert cache \d+ ->", l)][:8]
        starts.append(f"--- load {n} ({lab})"); starts += rd(f"{d}/journal/load{n}.txt").splitlines()[:6]
        loadlines.append(f"== {c} load {n} {lab}: " + (s[1] if s else "no engine start found"))
        loadlines.extend(["   " + l for l in lines if re.search(r"loaded in|routed experts", l)][:2])
    writecsv(["load", "run", "engine_started_utc", "requests_logged_by_engine", "health_loaded", "max_context", "images", "expert_slots_vram", "expert_cache_mib",
              "cpu_threads", "load_seconds", "conversation_cache_mib", "conversation_cache_slots", "drafting_at_idle"], lrows, dst + "/loads.csv")
    writecsv(["load", "run", "prompt_tokens", "reused", "read", "prefill_ms", "prefill_tok_s", "generated", "decode_ms", "decode_tok_s", "drafts_accepted", "drafts_offered"],
             rrows, dst + "/engine-requests.csv")
    put(None, dst + "/experts-at-load.txt", "\n".join(expl) + "\n"); put(None, dst + "/server-starts.txt", "\n".join(starts) + "\n")
    for sub, to in (("A", "A-polystrata-benchmark"), ("B", "B-strata_bench"), ("metrics", "metrics"), ("journal", "journal"), ("setup", "setup")):
        for root, _, fs in os.walk(d + "/" + sub):
            for f in fs: put(os.path.join(root, f), dst + "/" + to + "/" + os.path.relpath(os.path.join(root, f), d + "/" + sub))
    for f in ("tools-index.csv", "loads-start.csv", "watch.txt", "vram.txt", "profile-snapshot.sha256") + tuple(os.path.basename(x) for x in glob.glob(d + "/diff-pair*.txt")) + tuple(os.path.basename(x) for x in glob.glob(d + "/error-scan*.txt")):
        if os.path.exists(d + "/" + f): put(d + "/" + f, dst + "/" + f)
    return lrows, rrows

def bres(d):
    """strata_bench --out DIR writes DIR/<date>-community-.../results.json"""
    f = sorted(glob.glob(d + "/*/results.json")) or sorted(glob.glob(d + "/results.json")); return f[0] if f else ""
def brows(p):
    R_ = jl(p).get("results") or {}
    if not R_: return {}
    o = {"chat_decode": R_["chat"]["decode_tps"]["median"], "agent_decode": R_["agent"]["turn_decode_tps"]["median"], "clients_total": R_["clients"]["total_tps"]["median"]}
    for k, v in R_["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"] = v["prompt_tps"]["median"]
    return o

for c in MODELS:
    d = R + "/" + c
    if not os.path.isdir(d): continue
    T13 = P13 + "/upstream/terminal"; T12 = P12 + "/upstream/terminal"
    logs = {"P13": rd(d + "/engine.log"), "P12": "", "P13old": ""}
    dst = X + "/" + c
    sl = f"{J}/setup/p13-{FAM[c][0]}-{FAM[c][1]}.log"; put(sl, dst + "/setup/setup-console.txt")
    lrows, rrows = export_dir(c, d, dst, logs)
    if os.path.exists(d + "/error-scan.txt"): put(d + "/error-scan.txt", dst + "/error-scan.txt")
    # SUMMARY row (#452 columns)
    rows = {}
    nfiles = {}
    for kind in ("default", "24000"):
        fs = sorted(glob.glob(f"{d}/A/A-{kind}-run*.json")); nfiles[kind] = len(fs)
        for f in fs:
            for r in jl(f).get("runs", []): rows.setdefault("24000" if r["prompt"] == "long-24000" else r["prompt"], []).append(r)
    g = lambda k, fld: med([r.get(fld) for r in rows.get(k, [])])
    allr = [r for rs in rows.values() for r in rs]; accs = [r.get("mtp_acceptance") for r in allr if r.get("mtp_acceptance") is not None]
    B = jl(bres(f"{d}/B/B-official")).get("results") or {}
    def bm(*path):
        try:
            v = B
            for p in path: v = v[p]
            return v
        except (KeyError, TypeError): return None
    bfail = (sum(1 for q in (bm("chat", "requests") or []) if not q.get("ok")) + len(bm("failures") or []) + (bm("clients", "errors") or 0)) if B else ""
    s24 = sorted({r.get("prompt_tokens") for r in rows.get("24000", [])})
    summ.append([c, jl(d + "/setup/strata-" + c + ".json").get("model_name", ""), "hip", lrows[0][7] if lrows else "",
                 f1(g("short", "decode_tok_s")), f1(g("long-2000", "prefill_tok_s")), f1(g("long-8000", "prefill_tok_s")), "/".join(str(x) for x in s24),
                 f1(g("24000", "prefill_tok_s")), f1(g("24000", "ttft_s")), f1(g("24000", "decode_tok_s")), f1(med(accs), 3),
                 f1(bm("chat", "decode_tps", "median"), 2), f1(bm("prompts", "4K", "prompt_tps", "median"), 2), f1(bm("prompts", "16K", "prompt_tps", "median"), 2),
                 f1(bm("agent", "turn_ttft_s", "median"), 2), f1(bm("agent", "turn_decode_tps", "median"), 2), f1(bm("clients", "total_tps", "median"), 2), bfail,
                 len(lrows), sum(1 for l in lrows if str(l[4]) == "True"), len(rrows)])
    # comparison
    cd = R + "/" + c + "-compare"
    if os.path.isdir(cd):
        logs = {"P13": rd(cd + "/engine-p13.log"), "P12": rd(cd + "/engine-p12.log"), "P13old": rd(cd + "/engine-oldfile.log")}
        export_dir(c + "-compare", cd, X + "/" + c + "-compare", logs)
        put(f"{J}/setup/p12-{FAM[c][0]}-{FAM[c][1]}.log", X + "/" + c + "-compare/setup/setup-console-poly12.txt")
        for f in ("profile-snapshot.txt",):
            if os.path.exists(cd + "/" + f): put(cd + "/" + f, X + "/" + c + "-compare/" + f)
        pairs = sorted({int(m) for m in re.findall(r"pair(\d+)", " ".join(os.listdir(cd + "/B")))})
        P12r = [brows(bres(f"{cd}/B/P12-pair{k}")) for k in pairs]; P13r = [brows(bres(f"{cd}/B/P13-pair{k}")) for k in pairs]
        OLD = brows(bres(f"{cd}/B/P13-oldfile"))
        for k in (P13r[0] if P13r else {}):
            a = [r.get(k) for r in P12r]; b = [r.get(k) for r in P13r]; ma, mb = med(a), med(b)
            cmp_rows.append([c, k, len(pairs), " / ".join(f1(x) for x in a), " / ".join(f1(x) for x in b), f1(ma), f1(mb),
                             f"{100*(mb/ma-1):+.1f}%" if ma and mb else "", f1(OLD.get(k)) if OLD else "",
                             f"{100*(OLD[k]/mb-1):+.1f}%" if OLD and OLD.get(k) and mb else ""])

writecsv(SUMH, summ, X + "/SUMMARY.csv")
writecsv(["config", "strata_bench_metric", "pairs", "poly12_per_load", "poly13_per_load", "poly12_median", "poly13_median", "poly13_vs_poly12",
          "poly13_older_qwen4_file", "older_file_vs_poly13_pinned_file"], cmp_rows, X + "/COMPARE-poly12-poly13.csv")
put(None, X + "/LOADLINES.txt", "\n".join(loadlines) + "\n")
put(None, X + "/FAILURES.txt", ("failures: " + str(len([l for l in FAIL.splitlines() if l.strip()])) + "\n" + FAIL + "\n") if FAIL else "failures: 0\nNo load failed, no stop rule fired, every tool exited 0. Nothing was rerun.\n")
# package + run files
for f in ("asset-sha256.txt", "source.txt", "pip-freeze-vs-p12.diff"):
    if os.path.exists(P13 + "/verify/" + f): put(P13 + "/verify/" + f, X + "/PACKAGE/" + f)
for f in ("engine-vs-asset.diff", "asset-files.sha256"):
    if os.path.exists(J + "/verify/" + f): put(J + "/verify/" + f, X + "/PACKAGE/" + f)
put(None, X + "/PACKAGE/BUILD.json", rd(P13 + "/upstream/terminal/engine-poly/BUILD.json"))
E = P13 + "/upstream/terminal/engine-poly"
hx = subprocess.run(["bash", "-c", f"timeout 30 env LD_LIBRARY_PATH={E}/rocm/lib {E}/strata-poly --help >/dev/null 2>&1; echo $?"], capture_output=True, text=True).stdout.strip()
ldd = subprocess.run(["bash", "-c", f"LD_LIBRARY_PATH={E}/rocm/lib ldd {E}/strata-poly | grep -c 'not found'"], capture_output=True, text=True).stdout.strip()
put(None, X + "/PACKAGE/package-check.txt", f"installed engine-poly/ vs the verified release tarball: {'IDENTICAL' if os.path.getsize(J + '/verify/engine-vs-asset.diff') == 0 else 'DIFFERENT'} "
    f"({sum(1 for _ in open(J + '/verify/asset-files.sha256'))} files)\nstrata-poly --help exit: {hx} (0 or 2 accepted)\nldd missing libraries: {ldd}\n"
    f"strata-poly sha256: {hashlib.sha256(open(E + '/strata-poly', 'rb').read()).hexdigest()}\n")
for f in ("install-p13.sh", "setup-all.sh", "run-p13.sh", "rep-p13.sh", "build-p13-export.py", "run-p13.log", "rep-p13.log", "install.log"):
    if os.path.exists(J + "/" + f): put(J + "/" + f, X + "/run/" + f)
for f in sorted(glob.glob(J + "/setup/*.txt")): put(f, X + "/run/setup/" + os.path.basename(f))
for f in sorted(glob.glob(J + "/setup/p1[23]-*.log")): put(f, X + "/run/setup/" + os.path.basename(f))
if os.path.exists(J + "/ENV.txt"): put(J + "/ENV.txt", X + "/ENV.txt")
# SHA256SUMS
lines = []
for root, _, fs in os.walk(X):
    for f in sorted(fs):
        p = os.path.join(root, f); rel = os.path.relpath(p, X)
        if rel == "SHA256SUMS": continue
        lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
open(X + "/SHA256SUMS", "w", newline="\n").write("\n".join(sorted(lines, key=lambda l: l[66:])) + "\n")
print(f"export {N}: {len(lines)} files")
