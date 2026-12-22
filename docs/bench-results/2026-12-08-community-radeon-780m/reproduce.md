# Reproduction notes

The published data were measured before this archive was prepared. The helper is an adapted command generator, not the original benchmark script.

1. Obtain the exact release and model/draft files identified in the README, and the matching tokenizer. Verify SHA-256.
2. Set up the HIP runtime library search path as in the portable distribution. On the original Linux system, LD_LIBRARY_PATH began with the runtime's rocm/lib and runtime directories. Set the STRATA environment variables from configuration.json. Do not copy the kernel settings blindly.
3. For CLI tests, use reproduce_cli.py --help. Use the same 262144 configured context for all input lengths. The helper creates fresh copies of the profile and exact token IDs for each actual run. Repeat the 32K off arm three times, on arm twice, and other lengths once. Never run two engines at the same time. The recorded test guard required at least 16 GiB MemAvailable before loading. Monitor RAM and swap; abort safely if the machine becomes unresponsive.
4. For API tests, use a local server with the engine arguments and env/sampling from configuration.json, replace the path placeholders, supply the matching tokenizer and lib_dirs, backend hip, arch qwen4exp, parallel 1, strict_model true. Bind only to loopback. Use a fresh expert profile copy. The original alias was qwen4-uncensored-am02. CLI capacity and API retrieval are separate runs.

## Retrieval request

Uncompress prompts/retrieval-input.json.gz (contains exact user message). For example:

```python
import gzip, json, urllib.request
with gzip.open("prompts/retrieval-input.json.gz", "rt", encoding="utf-8") as f:
    content = json.load(f)["content"]
payload = {
    "model": "qwen4-uncensored-am02",
    "messages": [{"role": "user", "content": content}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    "http://127.0.0.1:8095/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5400) as response:
    print(response.read().decode())
```

Use the actual local alias and port. Expected object and recorded response timing values are in results.json. Record usage, finish reason, exact match, elapsed time, MemAvailable and SwapFree. Overall acceptance also required no observed kernel faults and at least 2 GiB available RAM.

## Coding request

Create an otherwise empty workspace containing only coding/TASK.md. Configure Codex CLI 0.160.1 with the local Responses endpoint, alias above, 262144 context, 228000 compaction threshold. Run with an isolated Codex home, no cloud credentials or network access, workspace-write sandbox, approval never, and the exact instruction below. The model was asked to implement the solution, not given the archived answer. Keep the independent grader outside the workspace until grading.

> Read TASK.md completely and implement the requested utility autonomously. Follow the specification, run your tests and fix any failures. Work only in this project. Finish with a concise report.

After the run, execute python3 -m unittest -v in the workspace, then python3 /path/to/grade.py /path/to/workspace. The included generated solution can be independently inspected or graded. Original logs and task were archived; private session logs and credentials are excluded.
