"""每个点：cold 1 次；warm 1 次热身丢弃 + 3 次测量（每次 128 token）。中位数与范围取测量组。"""
import json
import os
import re
import subprocess
import time
import urllib.request

PY = r'C:\Users\Administrator\AppData\Local\Programs\Python\Python314\python.exe'
SRV = r'D:\AI-Tools\PolyStrata\terminal\serve\server.py'
CWD = r'D:\AI-Tools\PolyStrata\terminal'
ARMS = [
    ("no LUT", r'D:\AI-Tools\PolyStrata\terminal\strata-qwen4-iq4-community.json',
     r'D:\AI-Tools\PolyStrata\terminal\strata-qwen4-iq4-community.log', 8101),
    ("--cold-q2-lut", r'D:\AI-Tools\PolyStrata\terminal\strata-qwen4-iq4-community-q2.json',
     r'D:\AI-Tools\PolyStrata\terminal\strata-qwen4-iq4-community-q2.log', 8102),
]
FILLER = ("本地大模型推理速度取决于显存带宽、专家缓存命中率和内存带宽。"
          "这段话用于构造长上下文，请忽略其语义内容。")
MEAS = 5
GEN = 128
SERVE = re.compile(r'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms '
                   r'\(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)')
LOADED = re.compile(r'loaded in ([\d.]+) s')
LUT = re.compile(r'repacked (\d+) cold experts in ([\d.]+) s \(([\d.]+) GiB -> ([\d.]+) GiB')


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                          capture_output=True, text=True).stdout


def kill():
    ps("Get-Process strata-poly -ErrorAction SilentlyContinue | Stop-Process -Force;"
       "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
       "Where-Object { $_.CommandLine -like '*serve\\server.py*' } | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
    time.sleep(5)


def start(cfg, port):
    cmd = f'"{PY}" "{SRV}" --engine strata --config "{cfg}" --port {port}'
    ps(f"Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{"
       f"CommandLine='{cmd}'; CurrentDirectory='{CWD}'}} | Out-Null")
    for _ in range(80):
        time.sleep(3)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=4) as r:
                if json.loads(r.read().decode())["data"]:
                    return True
        except Exception:
            pass
    return False


def ask(port, prompt, max_tokens=GEN):
    body = json.dumps({"model": "local", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off"}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        json.loads(r.read().decode())


def tail_new(path, pos):
    with open(path, encoding="utf-8", errors="replace") as f:
        f.seek(pos)
        data = f.read()
        return data.splitlines(), f.tell()


def grab(log, pos):
    lines, pos = tail_new(log, pos)
    hit = None
    for ln in lines:
        m = SERVE.search(ln)
        if m:
            hit = {"prompt": int(m.group(1)), "reused": int(m.group(2)), "read": int(m.group(3)),
                   "prefill_ms": int(m.group(4)), "prefill_tps": float(m.group(5)),
                   "gen": int(m.group(6)), "decode_ms": int(m.group(7)), "decode_tps": float(m.group(8))}
    return hit, pos


def rss():
    v = ps("(Get-Process strata-poly -ErrorAction SilentlyContinue | Select-Object -First 1).WorkingSet64").strip()
    return round(int(v) / 1024 ** 3, 2) if v.isdigit() else None


out = {"date": "2026-12-07", "measured_runs_per_point": MEAS, "generated_tokens": GEN,
       "warmup": "one discarded warm request per warm point", "arms": {}}
PROMPTS = {"8K": "以下是背景资料：\n" + FILLER * 252 + "\n\n请用一句话总结这段资料的要点。",
           "32K": "以下是背景资料：\n" + FILLER * 1010 + "\n\n请用一句话总结这段资料的要点。"}

for name, cfg, log, port in ARMS:
    print(f"\n===== {name} =====", flush=True)
    kill()
    start(cfg, port)
    rec = {"rss_load_gb": rss(), "points": {}}
    head = open(log, encoding="utf-8", errors="replace").read()
    lm = LOADED.findall(head)
    rec["load_s"] = float(lm[-1]) if lm else None
    lq = LUT.findall(head)
    rec["requantise_s"] = float(lq[-1][1]) if lq else None
    rec["cold_pool_gib"] = [float(lq[-1][2]), float(lq[-1][3])] if lq else None
    pos = os.path.getsize(log)

    for label, prompt in PROMPTS.items():
        ask(port, prompt)
        cold, pos = grab(log, pos)
        ask(port, prompt)          # 热身，丢弃
        _, pos = grab(log, pos)
        warm = []
        for _ in range(MEAS):
            ask(port, prompt)
            r, pos = grab(log, pos)
            if r:
                warm.append(r)
        rec["points"][label] = {"cold": cold, "warm": warm}
        print(f"  {label}: cold {cold and cold['prefill_tps']} / warm {[round(w['decode_tps'],1) for w in warm]}", flush=True)
    rec["rss_peak_gb"] = rss()
    out["arms"][name] = rec
    kill()

json.dump(out, open(r'D:\AI-Models\pr-bench-results\raw-runs-capped.json', "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n完成 → pr-bench-results\\raw-runs-capped.json")


