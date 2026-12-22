"""Long-answer chat decode test for the MTP-graft rerun (2026-12-08): 12 open-ended prompts, one at a time, streamed,
temperature 0, thinking off, max_tokens 512 (the server has no ignore_eos, so the prompts ask for far more than 512 tokens
and finish=length is expected). Records time to first token, the engine's own decode tok/s and draft counters per request.
usage: python -I chatlong.py URL OUT.json TAG   (stdlib only)"""
import json, statistics, sys, time, urllib.request

MAX_TOKENS = 512
PROMPTS = [
    "Write a detailed 1500-word essay on the history of the printing press and its effects on European society.",
    "Explain, step by step and in great depth, how a modern CPU executes an instruction, from fetch to retire. Aim for at least 1200 words.",
    "Write a long short story (at least 1500 words) about a lighthouse keeper who finds a message in a bottle.",
    "Write a complete, well-commented Python module implementing a small in-memory key-value store with TTL expiry, a CLI and unit tests.",
    "Give a thorough beginner's guide to growing tomatoes at home: soil, seeds, watering, pests, harvesting. At least 1200 words.",
    "Explain the causes, main events and consequences of the French Revolution in a long, structured answer with headings.",
    "Write a detailed technical design document for a URL-shortening web service: requirements, API, data model, scaling, failure modes.",
    "Describe in depth how vaccines train the immune system, covering innate and adaptive immunity, with examples. At least 1200 words.",
    "Write a long tutorial on SQL joins with example tables, queries and their outputs for inner, left, right, full and cross joins.",
    "Compare and contrast five major programming paradigms in a long essay with code examples for each.",
    "Write a detailed travel guide for a week in Japan: day-by-day itinerary, food, transport, etiquette and budget.",
    "Explain the theory of plate tectonics thoroughly: evidence, mechanisms, boundary types, and famous examples. At least 1200 words.",
]


def ask(url, text):
    body = json.dumps({"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": MAX_TOKENS, "stream": True,
                       "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = timings = finish = None; pieces = 0; text_out = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            x = json.loads(data)
            usage = x.get("usage") or usage
            timings = x.get("timings") or timings
            for ch in x.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    if first is None:
                        first = time.time() - t0
                    pieces += 1; text_out.append(c)
                finish = ch.get("finish_reason") or finish
    total = time.time() - t0
    gen = (usage or {}).get("completion_tokens") or pieces
    tm = timings or {}
    dec = tm.get("predicted_per_second")
    if dec is None and first is not None and gen > 1 and total > first:
        dec = (gen - 1) / (total - first)
    return {"prompt": text, "finish": finish, "completion_tokens": gen, "ttft_s": round(first, 3) if first is not None else None,
            "wall_s": round(total, 3), "decode_tps": dec, "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
            "usage": usage, "timings": timings, "text": "".join(text_out)}


def main():
    url, out, tag = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    ask(url, "Say hello in one short sentence.")  # warm-up, discarded
    res = []
    for i, p in enumerate(PROMPTS):
        r = ask(url, f"[{tag}-{i}] {p}")
        res.append(r)
        print(f"{i+1:2d} finish={r['finish']} tokens={r['completion_tokens']} ttft={r['ttft_s']} decode={r['decode_tps']} "
              f"draft={r['draft_n_accepted']}/{r['draft_n']} wall={r['wall_s']}", flush=True)
    good = [r["decode_tps"] for r in res if r["decode_tps"] and r["completion_tokens"] >= 256]
    summ = {"max_tokens": MAX_TOKENS, "requests": len(res), "counted": len(good),
            "decode_median": statistics.median(good) if good else None, "decode_min": min(good) if good else None,
            "decode_max": max(good) if good else None,
            "ttft_median": statistics.median([r["ttft_s"] for r in res if r["ttft_s"] is not None] or [0]),
            "tokens_total": sum(r["completion_tokens"] for r in res)}
    print("SUMMARY " + json.dumps(summ), flush=True)
    json.dump({"summary": summ, "requests": res}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
