"""Temperature-0 output capture for the A/B MTP-graft compare: fixed prompts, thinking off, greedy, max_tokens 256.
usage: python -I outcmp.py URL OUT.json   (stdlib only; one request at a time)
Drafting is meant to be lossless, so arms A and B should give the same text for each prompt; the pairing is done offline."""
import json, sys, time, urllib.request

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "List the first ten prime numbers, separated by commas.",
    "Translate into French: 'The library opens at nine and closes at five on weekdays.'",
    "A train leaves at 14:35 and arrives at 17:10. How long is the trip? Show the steps.",
    "Write a haiku about a quiet server room at night.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Give a JSON object with keys name, age and city for a fictional person.",
    "What is 17 * 23? Answer with the number and one line of working.",
    "Write a short SQL query that counts orders per customer from a table orders(customer_id, id).",
    "Describe the difference between a process and a thread in plain English.",
    "Continue the sequence and explain the rule: 2, 6, 12, 20, 30, ...",
]


def ask(url, text):
    body = json.dumps({"messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1, "max_tokens": 256,
                       "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    c = d["choices"][0]
    return {"prompt": text, "content": c["message"].get("content"), "finish": c.get("finish_reason"),
            "usage": d.get("usage"), "timings": d.get("timings"), "wall_s": round(time.time() - t, 3)}


def main():
    url, out = sys.argv[1].rstrip("/"), sys.argv[2]
    res = []
    for p in PROMPTS:
        r = ask(url, p)
        res.append(r)
        tm = r.get("timings") or {}
        print(f"{len(res):2d} finish={r['finish']} tokens={(r.get('usage') or {}).get('completion_tokens')} "
              f"decode={tm.get('predicted_per_second')} draft={tm.get('draft_n_accepted')}/{tm.get('draft_n')} wall={r['wall_s']}", flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
