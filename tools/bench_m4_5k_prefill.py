#!/usr/bin/env python3
"""M4 16 GB 5K-Token Prefill Benchmark Harness (baseline vs candidate).

Drives `strata-poly --serve --trace-events` with an optional steady-state warmup request
followed by a deterministic 5,000-token prompt across the baseline and candidate cases.
Uses synthetic IDs by default, a technical document with --tokenizer-dir, or IDs from
--tokens-file. Captures exact
prefill throughput, prefill seconds, decode throughput, pure-prefill staging wait time
and HtoD transfer volume, peak RSS, optional Metal profile breakdown, and token-by-token
OutputMatch against `p0_base`.

Pure Python 3.9+ standard library only (no external pip dependencies).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "m4-5k-prefill-bench.v2"
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CANDIDATE_EXE = REPO_ROOT / "engine" / "build-metal" / "strata-poly"
DEFAULT_DRAFT_VOCAB = REPO_ROOT / "terminal" / "data" / "draft_vocab.bin"
DEFAULT_PROMPT_TOKENS = 5000
DEFAULT_WARMUP_TOKENS = 32
DEFAULT_WARMUP_MAX_NEW = 4
DEFAULT_MAX_NEW = 64
DEFAULT_MAX_CONTEXT = 16384
DEFAULT_TIMEOUT_S = 1800
DEFAULT_SEED = 20261211

BASE_ENV: Dict[str, str] = {
    "STRATA_METAL_IQ3S_K1": "1",
    "STRATA_NEON_DOT_ROWS": "1",
    "STRATA_METAL_GR_FUSED": "1",
}


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    binary: str  # "baseline" or "candidate"
    prompt_batch: int
    stage_mib: Optional[int]
    stage_fit: bool
    bias_max: int
    env_delta: Dict[str, str]
    description: str
    lossy_ref: bool = False
    moe_agg: bool = False

    def stage_label(self) -> str:
        if self.stage_fit:
            return "fit"
        if self.stage_mib is not None:
            return f"{self.stage_mib}MiB"
        return "default"


_P0_STAGE_ENV: Dict[str, str] = {
    "STRATA_METAL_STAGE_SORT": "1",
    "STRATA_METAL_STAGERS": "8",
    "STRATA_METAL_MUL_AT": "1",
}
_P0_B512_ENV: Dict[str, str] = {
    **_P0_STAGE_ENV,
    "STRATA_POLY_STAGED_TILES": "8,16,32",
}
_P1_SFIT_BASE_ENV: Dict[str, str] = {
    **_P0_STAGE_ENV,
    "STRATA_METAL_ZERO_COPY_RES": "1",
}
_P1_SFIT_B512_ENV: Dict[str, str] = {
    **_P1_SFIT_BASE_ENV,
    "STRATA_POLY_STAGED_TILES": "8,16,32",
}
_P1_SFIT_IDX_ENV: Dict[str, str] = {
    **_P1_SFIT_B512_ENV,
    "STRATA_METAL_MM_INDEXED": "1",
}

CASES: Tuple[BenchCase, ...] = (
    BenchCase(
        case_id="p0_base",
        binary="baseline",
        prompt_batch=256,
        stage_mib=None,
        stage_fit=False,
        bias_max=2048,
        env_delta={},
        description="Baseline binary, b=256, default stage, base env only",
    ),
    BenchCase(
        case_id="p0_b512",
        binary="baseline",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=False,
        bias_max=2048,
        env_delta={},
        description="Baseline binary, isolated --prompt-batch 512 (default stage, base env only)",
    ),
    BenchCase(
        case_id="p0_stage256",
        binary="baseline",
        prompt_batch=256,
        stage_mib=256,
        stage_fit=False,
        bias_max=2048,
        env_delta=dict(_P0_STAGE_ENV),
        description="Baseline binary, b=256, --stage-mib 256 + STAGE_SORT + STAGERS=8 + MUL_AT",
    ),
    BenchCase(
        case_id="p0_b512_s256",
        binary="baseline",
        prompt_batch=512,
        stage_mib=256,
        stage_fit=False,
        bias_max=2048,
        env_delta=dict(_P0_B512_ENV),
        description="Baseline binary, b=512, --stage-mib 256 + STAGE_SORT/STAGERS/MUL_AT + STAGED_TILES=8,16,32",
    ),
    BenchCase(
        case_id="p0_b512_s256_sme",
        binary="baseline",
        prompt_batch=512,
        stage_mib=256,
        stage_fit=False,
        bias_max=2048,
        env_delta={**_P0_B512_ENV, "STRATA_METAL_SME_LONG": "1"},
        description="Baseline binary, p0_b512_s256 + STRATA_METAL_SME_LONG=1",
    ),
    BenchCase(
        case_id="p0_bias8k",
        binary="baseline",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=False,
        bias_max=8192,
        env_delta=dict(_P0_STAGE_ENV),
        description="Baseline binary, b=512, --prefill-cache-bias-max 8192 + STAGE_SORT/STAGERS/MUL_AT (lossy reference)",
        lossy_ref=True,
    ),
    BenchCase(
        case_id="p1_base",
        binary="candidate",
        prompt_batch=256,
        stage_mib=None,
        stage_fit=False,
        bias_max=2048,
        env_delta={},
        description="Candidate binary, exact p0_base flags/env (default-path zero-regression check)",
    ),
    BenchCase(
        case_id="p1_sfit_b256",
        binary="candidate",
        prompt_batch=256,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_BASE_ENV),
        description="Candidate binary, b=256, --stage-fit + ZERO_COPY_RES + STAGE_SORT/STAGERS/MUL_AT",
    ),
    BenchCase(
        case_id="p1_sfit_b512",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_B512_ENV),
        description="Candidate binary, b=512, --stage-fit + ZERO_COPY_RES + STAGED_TILES=8,16,32",
    ),
    BenchCase(
        case_id="p1_sfit_b512_idx",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_IDX_ENV),
        description="Candidate binary, p1_sfit_b512 + STRATA_METAL_MM_INDEXED=1 (TM=16 indexed prefill)",
    ),
    BenchCase(
        case_id="p1_sfit_b1024_idx",
        binary="candidate",
        prompt_batch=1024,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_IDX_ENV),
        description="Candidate binary, b=1024, --stage-fit + ZERO_COPY_RES + STAGED_TILES + MM_INDEXED=1",
    ),
    BenchCase(
        case_id="p1_sfit_b512_bias8k",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=8192,
        env_delta=dict(_P1_SFIT_IDX_ENV),
        description="Candidate binary, b=512, --stage-fit + ZERO_COPY_RES + MM_INDEXED + bias-max 8192 (lossy reference)",
        lossy_ref=True,
    ),
    BenchCase(
        case_id="p2_agg_b512",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_BASE_ENV),
        description="Candidate binary, b=512, --stage-fit --moe-agg + ZERO_COPY_RES + STAGE_SORT/STAGERS/MUL_AT",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p2_agg_b256",
        binary="candidate",
        prompt_batch=256,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta=dict(_P1_SFIT_BASE_ENV),
        description="Candidate binary, b=256, --stage-fit --moe-agg + ZERO_COPY_RES + STAGE_SORT/STAGERS/MUL_AT (low-RAM 256-pack + 5K-agg MoE)",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p2_agg_b512_bias8k",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=8192,
        env_delta=dict(_P1_SFIT_BASE_ENV),
        description="Candidate binary, b=512, --stage-fit --moe-agg + ZERO_COPY_RES + bias-max 8192 (lossy reference)",
        lossy_ref=True,
        moe_agg=True,
    ),
    BenchCase(
        case_id="p2_agg_b512_sme",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={**_P1_SFIT_BASE_ENV, "STRATA_METAL_SME_LONG": "1"},
        description="Candidate binary, b=512, --stage-fit --moe-agg + ZERO_COPY_RES + STRATA_METAL_SME_LONG=1 (30% CPU SME2)",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p2_agg_b512_sme35",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={**_P1_SFIT_BASE_ENV, "STRATA_METAL_SME_LONG": "1", "STRATA_POLY_SME_SHARE": "0.35"},
        description="Candidate binary, b=512, --stage-fit --moe-agg + ZERO_COPY_RES + STRATA_METAL_SME_LONG=1 (35% CPU SME2)",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p2_agg_b1024_sme",
        binary="candidate",
        prompt_batch=1024,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={**_P1_SFIT_BASE_ENV, "STRATA_METAL_SME_LONG": "1"},
        description="Candidate binary, b=1024, --stage-fit --moe-agg + ZERO_COPY_RES + STRATA_METAL_SME_LONG=1 (30% CPU SME2)",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p3_gpu_b512",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={
            **_P1_SFIT_BASE_ENV,
            "STRATA_METAL_DQ_CACHE": "1",
        },
        description="Candidate binary, b=512, --stage-fit --moe-agg + STRATA_METAL_DQ_CACHE=1",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p3_gpu_b1024",
        binary="candidate",
        prompt_batch=1024,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={
            **_P1_SFIT_BASE_ENV,
            "STRATA_METAL_DQ_CACHE": "1",
        },
        description="Candidate binary, b=1024, --stage-fit --moe-agg + STRATA_METAL_DQ_CACHE=1",
        moe_agg=True,
    ),
    BenchCase(
        case_id="p3_gpu_b512_moedq",
        binary="candidate",
        prompt_batch=512,
        stage_mib=None,
        stage_fit=True,
        bias_max=2048,
        env_delta={
            **_P1_SFIT_BASE_ENV,
            "STRATA_METAL_DQ_CACHE": "1",
            "STRATA_METAL_MOE_DQ_MIN_ROWS": "128",
        },
        description="Candidate binary, b=512, p3_gpu_b512 + STRATA_METAL_MOE_DQ_MIN_ROWS=128 (ablation)",
        moe_agg=True,
    ),
)

CASE_MAP: Dict[str, BenchCase] = {c.case_id: c for c in CASES}


# ---------------------------------------------------------------------------
# Deterministic realistic prompt generation
# ---------------------------------------------------------------------------

_TOPIC_SECTIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Unified Memory MoE Prefill Scheduling",
        """When executing a 35B mixture-of-experts transformer on a 16 GB Apple Silicon workstation,
routed expert weights exceed the resident GPU working set and must be streamed from memory-mapped
storage through a staging ring buffer. During long-context prompt ingestion (4,096 to 8,192 tokens),
the prefill loop processes token packs of size B (typically 256, 512, or 1,024 rows) across each
layer. If the staging buffer cannot hold every cold expert touched by a layer, the scheduler splits
cold experts into multiple staging rounds and re-reads uncached matrices on every pack, multiplying
HtoD copy traffic and GPU command-buffer stalls. Sizing the staging buffer to fit a whole layer's
cold set allows multi-pack reuse within one layer sweep while keeping peak physical footprint within
the unified-memory ceiling.

Key design invariants for staging auto-fit:
1. Explicit --stage-mib N always takes strict precedence over --stage-fit and environment toggles.
2. Zero-copy unified-memory residual buffers eliminate redundant H2D and D2H pack copies across
   multi-pack reads while restoring the base residual pointer before speculative draft_rows().
3. Indexed matmul kernels (TM=16) read source activation rows directly via routing index tables,
   avoiding extra gather/scatter passes on sparsely populated cold experts.""",
    ),
    (
        "Metal Compute Kernel Implementation",
        """```metal
// Indexed quantized matmul tile for routed MoE prefill packs
template <typename QBlock, int TM, int TN, int TK>
kernel void poly_mm_idx_tile(
    device const uchar* weight_base   [[buffer(0)]],
    device const uchar* q8_acts       [[buffer(1)]],
    device const int*   expert_bounds [[buffer(2)]],
    device const int*   dst_row_ids   [[buffer(3)]],
    device const int*   src_row_ids   [[buffer(4)]],
    device float*       out_buf       [[buffer(5)]],
    constant MMParams&  params        [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const int expert_idx = int(tgid.z);
    const int row_begin = expert_bounds[expert_idx];
    const int row_end   = expert_bounds[expert_idx + 1];
    const int tile_m0   = row_begin + int(tgid.y) * TM;
    if (tile_m0 >= row_end) return;

    const int active_m = min(TM, row_end - tile_m0);
    const int col_n0   = int(tgid.x) * TN;
    threadgroup float scratch_acc[TM * TN];
    for (int i = int(tid); i < active_m * TN; i += 128) {
        scratch_acc[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Accumulate K-dimension super-blocks and write directly to dst_row_ids[tile_m0 + m].
}
```
Profiling confirms that keeping `TM=16` instead of `TM=32` improves occupancy when average routed
tokens per cold expert falls between 4 and 18 tokens, reducing wasted lanes and barrier latency.""",
    ),
    (
        "Distributed Storage & WAL Recovery",
        """A replicated write-ahead log (WAL) separates durability from page materialization by appending
checksummed logical redo records before modifying in-memory B-tree pages. On restart, recovery runs
three deterministic passes:
- Analysis scans from the last fuzzy checkpoint LSN to reconstruct the dirty page table (DPT) and
  active transaction table (ATT), recording each page's recLSN and each transaction's lastLSN.
- Redo replays history starting from min(recLSN) across the DPT, skipping records whose pageLSN is
  already greater than or equal to the log record LSN so idempotency holds across repeated crashes.
- Undo walks backward along prevLSN chains for loser transactions, writing compensation log records
  (CLRs) with undoNextLSN pointers so a crash mid-rollback never repeats already-undone mutations.

In practice, group commit amortizes fsync latency across concurrent writers: once a batch reaches
either 64 KiB or 400 microseconds, a single F_FULLFSYNC flushes the segment and notifies waiting
coroutines via an atomic epoch counter.""",
    ),
    (
        "Python Telemetry & Query Planner Snippet",
        """```python
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

@dataclass
class PlanNode:
    op: str
    est_rows: float
    est_cost: float
    children: Tuple["PlanNode", ...] = ()

def choose_join_order(
    tables: Dict[str, float],
    selectivity: Dict[Tuple[str, str], float],
) -> List[str]:
    remaining = set(tables.keys())
    ordered: List[str] = []
    current_rows = 1.0
    while remaining:
        best_tbl = None
        best_score = float("inf")
        for cand in sorted(remaining):
            sel = 1.0
            for prev in ordered:
                key = (min(prev, cand), max(prev, cand))
                sel *= selectivity.get(key, 1.0)
            projected = current_rows * tables[cand] * sel
            if projected < best_score:
                best_score = projected
                best_tbl = cand
        assert best_tbl is not None
        ordered.append(best_tbl)
        remaining.remove(best_tbl)
        current_rows = max(1.0, best_score)
    return ordered
```
Notice how deterministic tie-breaking via `sorted(remaining)` keeps query plans stable across runs
and avoids flaky regression diffs when cardinalities are within 0.5% of each other.""",
    ),
    (
        "Hybrid Gated DeltaNet & Attention KV Cache Layout",
        """Modern hybrid architectures interleave linear recurrent layers (Gated DeltaNet / GDN) with
grouped-query softmax attention layers at a 3:1 ratio. Only the full-attention layers allocate
sequence-length KV cache slabs, while GDN layers maintain fixed-size recurrent state tensors
independent of sequence length. Quantizing K and V tensors to Q8_0 cuts KV bandwidth roughly in
half relative to FP16 with negligible perplexity shift on 16K to 32K coding conversations.

When conversation snapshots are persisted in FP16 (`--snap-dtype fp16`), both the recurrent states
and sliding-window metadata shrink by 50%, freeing extra headroom for the routed expert cache on
16 GB and 24 GB unified-memory systems. Under sparse offloading (BasinKV + QSA), hot tokens stay
in the resident Q8_0 slab while older cold pages use Walsh-Hadamard 4-bit compression with sphere
index retrieval.""",
    ),
    (
        "Compiler SSA & Register Allocation Notes",
        """During instruction selection and linear-scan register allocation, spilling a loop-invariant
pointer inside an inner quantized dot-product loop immediately degrades throughput by 18% to 30%.
Modeling live intervals with hole-aware splitting allows cold error-handling paths to spill outside
the hot loop header while keeping accumulator tiles resident in vector registers.

| Stage | Metric | Baseline | Optimized | Delta |
|---|---|---|---|---|
| Front-end | Parse + IR build | 14.2 ms | 11.8 ms | -16.9% |
| Mid-end | LICM + GVN | 29.4 ms | 24.1 ms | -18.0% |
| Back-end | RegAlloc + Sched | 41.7 ms | 33.5 ms | -19.7% |
| Link | ThinLTO merge | 88.0 ms | 72.6 ms | -17.5% |

Because vector pressure spikes right before epilogue reduction, hoisting scale dequantization into
a two-stage software pipeline hides load-to-use latency without doubling live accumulator count.""",
    ),
    (
        "HTTP/2 Flow Control & Observability Trace",
        """```json
{
  "service": "polystrata-edge-gateway",
  "protocol": "h2",
  "window_update_bytes": 65536,
  "max_concurrent_streams": 128,
  "slo_targets": {
    "ttft_p50_ms": 1850,
    "ttft_p95_ms": 4200,
    "decode_tps_min": 22.0,
    "error_rate_max": 0.001
  },
  "trace_fields": [
    "prompt_tokens",
    "prompt_read",
    "prompt_ms",
    "decode_ms",
    "stage_wait_ms",
    "htod_bytes",
    "batch_cached",
    "batch_staged"
  ]
}
```
Structured trace events emitted once per prefill chunk (~500 ms) and once per finished request add
negligible serialization overhead (<0.1 ms per 5,000-token prompt) while exposing exact staging
stall and host-to-device transfer counters for regression triage.""",
    ),
    (
        "Numerical Stability & Parity Verification",
        """Cross-kernel parity checks verify that alternative tile schedules and indexed memory layouts
agree with scalar FP64/FP32 references within quantization rounding tolerance. For block-quantized
formats such as Q4_K, Q8_0, IQ2_XS, and IQ3_XXS, dequantized weights cast to FP16 multiply against
quantized Q8_1 activation blocks with per-block scales and sums. Reordering reduction lanes along K
can shift floating-point rounding by 1 to 2 ULPs, so greedy top-1 token identity across a 5,000-token
prompt is a sensitive end-to-end invariant: any bug in stride calculation, residual pointer handoff,
or routing indirection surfaces immediately as divergent logits on the first generated token.""",
    ),
)


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_technical_document(target_chars: int, seed: int) -> str:
    rng = random.Random(seed)
    chunks: List[str] = [
        "# PolyStrata Technical Architecture & Systems Engineering Dossier\n\n"
        "You are reviewing a multi-module systems engineering brief covering GPU kernel scheduling, "
        "storage engines, compilers, networking telemetry, and numerical verification. Read every "
        "section carefully before answering the synthesis question at the end.\n\n"
    ]
    total_chars = len(chunks[0])
    section_idx = 0
    order = list(range(len(_TOPIC_SECTIONS)))
    while total_chars < target_chars:
        if section_idx % len(order) == 0:
            rng.shuffle(order)
        topic_i = order[section_idx % len(order)]
        title, body = _TOPIC_SECTIONS[topic_i]
        rev = section_idx // len(order) + 1
        case_tag = f"EXP-{seed % 10000:04d}-S{section_idx + 1:03d}"
        latency_ms = round(rng.uniform(12.5, 480.0), 1)
        bw_gbps = round(rng.uniform(42.0, 118.0), 2)
        hit_pct = round(rng.uniform(54.0, 91.5), 1)
        block = (
            f"## Section {section_idx + 1}: {title} (Revision {rev}, Ref {case_tag})\n\n"
            f"Measured snapshot for run {case_tag}: stage_latency={latency_ms} ms, "
            f"effective_bandwidth={bw_gbps} GB/s, vram_cache_hit={hit_pct}%.\n\n"
            f"{body}\n\n"
        )
        chunks.append(block)
        total_chars += len(block)
        section_idx += 1

    chunks.append(
        "\n## Final Request\n\n"
        "Summarize the three most critical invariants connecting staging buffer sizing, zero-copy "
        "residual handoff, and indexed matmul dispatch in concise bullet points:\n"
    )
    return "".join(chunks)


def _greedy_encode_vocab(text: str, vocab: Dict[str, int], max_tokens: int) -> List[int]:
    byte_map = _gpt2_bytes_to_unicode()
    encoded = "".join(byte_map[b] for b in text.encode("utf-8"))
    # Exclude special tokens (<|...|>) so synthetic prompts never inject accidental EOS/im_end.
    clean_vocab: Dict[str, int] = {
        k: v
        for k, v in vocab.items()
        if isinstance(v, int) and v >= 0 and not (k.startswith("<|") and k.endswith("|>"))
    }
    max_len = min(32, max((len(k) for k in clean_vocab), default=1))
    fallback_id = clean_vocab.get(byte_map[ord(" ")], clean_vocab.get(".", 13))

    ids: List[int] = []
    pos = 0
    n = len(encoded)
    while pos < n and len(ids) < max_tokens:
        upper = min(max_len, n - pos)
        matched_id: Optional[int] = None
        matched_len = 0
        for length in range(upper, 0, -1):
            tid = clean_vocab.get(encoded[pos : pos + length])
            if tid is not None:
                matched_id = tid
                matched_len = length
                break
        if matched_id is not None:
            ids.append(matched_id)
            pos += matched_len
        else:
            ids.append(fallback_id)
            pos += 1
    return ids


def _fallback_zipf_tokens(count: int, seed: int) -> List[int]:
    """Fallback deterministic Zipfian + paragraph-local token generator in [100, 30000)."""
    rng = random.Random(seed)
    common_vocab = [rng.randint(100, 2000) for _ in range(96)]
    topic_vocabs = [[rng.randint(2000, 18000) for _ in range(180)] for _ in range(12)]
    tail_vocab = [rng.randint(18000, 29999) for _ in range(600)]

    out: List[int] = []
    para_len = 0
    topic = rng.randrange(len(topic_vocabs))
    while len(out) < count:
        if para_len <= 0:
            topic = (topic + rng.randint(1, 5)) % len(topic_vocabs)
            para_len = rng.randint(80, 180)
        u = rng.random()
        if u < 0.45:
            idx = int((rng.random() ** 2.2) * len(common_vocab))
            out.append(common_vocab[min(idx, len(common_vocab) - 1)])
        elif u < 0.88:
            tv = topic_vocabs[topic]
            idx = int((rng.random() ** 1.6) * len(tv))
            out.append(tv[min(idx, len(tv) - 1)])
        else:
            out.append(rng.choice(tail_vocab))
        para_len -= 1
    return out


def parse_tokens_file(path: Path) -> List[int]:
    raw = path.read_text(encoding="utf-8")
    parts = [p for p in re.split(r"[\s,]+", raw.strip()) if p]
    if not parts:
        raise ValueError(f"--tokens-file {path} contains no token IDs")
    ids: List[int] = []
    for p in parts:
        val = int(p)
        if val < 0 or val > 0x7FFFFFFF:
            raise ValueError(f"invalid int32 token ID {val} in {path}")
        ids.append(val)
    return ids


def build_prompt_tokens(
    prompt_tokens: int,
    tokens_file: Optional[Path],
    tokenizer_dir: Optional[Path],
    seed: int = DEFAULT_SEED,
) -> Tuple[List[int], Dict[str, Any]]:
    if tokens_file is not None:
        ids = parse_tokens_file(tokens_file)
        source = f"tokens-file:{tokens_file}"
    else:
        vocab_path = tokenizer_dir / "vocab.json" if tokenizer_dir is not None else None
        if vocab_path is not None and vocab_path.is_file():
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
            doc = _build_technical_document(target_chars=max(4096, int(prompt_tokens * 6.0)), seed=seed)
            ids = _greedy_encode_vocab(doc, vocab, max_tokens=prompt_tokens)
            while len(ids) < prompt_tokens:
                extra = _build_technical_document(
                    target_chars=max(2048, (prompt_tokens - len(ids)) * 7),
                    seed=seed + len(ids),
                )
                more = _greedy_encode_vocab(extra, vocab, max_tokens=prompt_tokens - len(ids))
                if not more:
                    break
                ids.extend(more)
            ids = ids[:prompt_tokens]
            source = f"vocab-greedy:{vocab_path}"
        else:
            ids = _fallback_zipf_tokens(prompt_tokens, seed=seed)
            source = f"zipf-fallback:seed={seed}"

    counts: Dict[int, int] = {}
    for t in ids:
        counts[t] = counts.get(t, 0) + 1
    top10_sum = sum(sorted(counts.values(), reverse=True)[:10])
    digest = hashlib.sha256(",".join(str(x) for x in ids).encode("ascii")).hexdigest()[:16]
    meta = {
        "source": source,
        "count": len(ids),
        "unique": len(counts),
        "top10_share_pct": round(100.0 * top10_sum / max(1, len(ids)), 2),
        "min_id": min(ids) if ids else None,
        "max_id": max(ids) if ids else None,
        "sha256_16": digest,
        "seed": seed,
    }
    return ids, meta


def build_warmup_tokens(prompt_ids: Sequence[int], warmup_tokens: int) -> List[int]:
    """Build deterministic warmup token IDs inside prompt_ids's vocab with warmup[0] != prompt[0]."""
    if warmup_tokens <= 0:
        return []
    first = prompt_ids[0]
    pool = [t for t in reversed(prompt_ids) if t != first]
    if not pool:
        alt = 1 if first != 1 else 2
        return [alt] * warmup_tokens
    # Deduplicate while preserving deterministic reversed order so warmup tokens stay diverse.
    distinct: List[int] = []
    seen = set()
    for t in pool:
        if t not in seen:
            distinct.append(t)
            seen.add(t)
        if len(distinct) >= max(warmup_tokens, 64):
            break
    out = [distinct[i % len(distinct)] for i in range(warmup_tokens)]
    assert out[0] != first
    return out


# ---------------------------------------------------------------------------
# Process guard, host telemetry, and command building
# ---------------------------------------------------------------------------

_SWAP_RE = re.compile(r"used\s*=\s*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>[KMGTP])", re.IGNORECASE)


def read_macos_swap_mib() -> Optional[float]:
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    m = _SWAP_RE.search(proc.stdout or "")
    if not m:
        return None
    val = float(m.group("val"))
    scale = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0**2, "P": 1024.0**3}[m.group("unit").upper()]
    return round(val * scale, 2)


def find_busy_strata_poly() -> List[str]:
    """Return active `strata-poly` process descriptions, excluding our own process tree."""
    try:
        proc = subprocess.run(["pgrep", "-af", "strata-poly"], capture_output=True, text=True, check=False)
    except OSError:
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    own_pids = {os.getpid(), os.getppid()}
    busy: List[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in own_pids:
            continue
        cmdline = parts[1] if len(parts) > 1 else ""
        if "bench_m4_5k_prefill.py" in cmdline or "pgrep " in cmdline:
            continue
        argv0 = cmdline.split(None, 1)[0] if cmdline else ""
        if os.path.basename(argv0) == "strata-poly":
            busy.append(f"pid={pid} {cmdline[:140]}")
    return busy


def resolve_optional_file(raw: str) -> Optional[Path]:
    if not raw or not raw.strip():
        return None
    p = Path(raw).expanduser()
    return p if p.is_file() else None


def build_case_command(
    case: BenchCase,
    exe: Path,
    model: Path,
    max_context: int,
    expert_profile: Optional[Path],
    draft_vocab: Optional[Path],
    dense_requant: str = "q4_k",
    cache_bias_from_rank: int = 2,
    lossless: bool = False,
) -> List[str]:
    cmd: List[str] = [
        str(exe),
        "--model",
        str(model),
        "--serve",
        "--trace-events",
        "--metal-optimize",
        "--metal-memory",
        "balanced",
        "--ple-direct",
        "--defer-rank",
        "0",
        "--window",
        "2",
        "--max-context",
        str(max_context),
        "--kv",
        "q8_0",
    ]
    if not lossless:
        if dense_requant and dense_requant.lower() not in ("off", "none"):
            cmd += ["--dense-requant", dense_requant]
        cmd += [
            "--skip-weight",
            "0.06",
            "--tail-renorm",
            "--cache-bias",
            "1.0",
            "--cache-bias-from-rank",
            str(cache_bias_from_rank),
            "--prefill-cache-bias",
            "1.0",
            "--prefill-cache-bias-max",
            str(case.bias_max),
            "--prefill-skip-weight",
            "0.04",
        ]
    cmd += [
        "--prefill-prefetch",
        "--snap-dtype",
        "fp16",
        "--prompt-batch",
        str(case.prompt_batch),
    ]
    if case.stage_mib is not None:
        cmd += ["--stage-mib", str(case.stage_mib)]
    elif case.stage_fit:
        cmd += ["--stage-fit"]
    if case.moe_agg:
        cmd += ["--moe-agg"]
    if expert_profile is not None:
        cmd += ["--expert-profile", str(expert_profile)]
    if draft_vocab is not None:
        cmd += ["--draft-vocab-file", str(draft_vocab)]
    return cmd


def build_case_env(
    case: BenchCase,
    profile: bool,
    freeze_experts: bool = False,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (full_subprocess_env, explicit_env_overrides), scrubbing all inherited STRATA_* vars."""
    overrides: Dict[str, str] = dict(BASE_ENV)
    overrides.update(case.env_delta)
    if freeze_experts:
        overrides["STRATA_FREEZE_EXPERTS"] = "1"
    if profile:
        overrides["STRATA_METAL_PROFILE"] = "1"
        overrides["STRATA_METAL_PROF"] = "1"

    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(overrides)
    return env, overrides


# ---------------------------------------------------------------------------
# Subprocess runner with clean teardown, per-child peak RSS, and protocol parser
# ---------------------------------------------------------------------------

def _wait4_rusage(proc: subprocess.Popen[str]) -> Tuple[int, Optional[int]]:
    """Wait for child using os.wait4 to get per-child ru_maxrss (bytes)."""
    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        maxrss = int(ru.ru_maxrss)
        rss_bytes = maxrss if sys.platform == "darwin" else maxrss * 1024
        return rc, rss_bytes
    rc = proc.wait()
    return rc, None


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except (subprocess.TimeoutExpired, OSError):
            pass


def _extract_profile_lines(stderr_lines: Sequence[str]) -> List[str]:
    out: List[str] = []
    in_metal_prof = False
    prof_rows_captured = 0
    for line in stderr_lines:
        stripped = line.rstrip()
        if "[STRATA_METAL_PROF]" in stripped:
            in_metal_prof = True
            prof_rows_captured = 0
            out.append(stripped)
            continue
        if in_metal_prof:
            if stripped.startswith("  ") and stripped.strip():
                if prof_rows_captured < 14:
                    out.append(stripped)
                    prof_rows_captured += 1
                continue
            in_metal_prof = False
        if any(
            k in stripped
            for k in (
                "--stage-fit:",
                "strata-poly: loaded in",
                "the expert cache",
                "strata serve:",
                "stage_wait",
                "htod",
                "METAL_PROFILE",
                "prof:",
            )
        ):
            out.append(stripped)
    return out


def _empty_req_bucket() -> Dict[str, Any]:
    return {
        "tokens": [],
        "pp_events": [],
        "ttrace_chunks": [],
        "ttrace_done": None,
        "done_fields": None,
    }


def _extract_req_fields(bucket: Dict[str, Any]) -> Dict[str, Any]:
    tokens: List[int] = bucket["tokens"]
    done_fields: Optional[List[str]] = bucket["done_fields"]
    ttrace_done: Optional[Dict[str, Any]] = bucket["ttrace_done"]
    ttrace_chunks: List[Dict[str, Any]] = bucket["ttrace_chunks"]

    prompt_tokens = 0
    prompt_read = 0
    reused = 0
    prompt_ms = 0.0
    decode_ms = 0.0
    generated = len(tokens)
    finish = ""
    drafts_accepted = 0
    drafts_offered = 0

    if done_fields and len(done_fields) >= 15:
        try:
            generated = int(done_fields[1])
            prompt_tokens = int(done_fields[2])
            prompt_ms = float(done_fields[3])
            decode_ms = float(done_fields[4])
            finish = done_fields[5]
            drafts_accepted = int(done_fields[6])
            drafts_offered = int(done_fields[7])
            reused = int(done_fields[8])
            prompt_read = int(done_fields[14])
        except ValueError:
            pass

    if ttrace_done is not None:
        prompt_tokens = int(ttrace_done.get("prompt_tokens", prompt_tokens))
        prompt_read = int(ttrace_done.get("prompt_read", prompt_read))
        reused = int(ttrace_done.get("reused", reused))
        prompt_ms = float(ttrace_done.get("prompt_ms", prompt_ms))
        decode_ms = float(ttrace_done.get("decode_ms", decode_ms))
        generated = int(ttrace_done.get("generated", generated))
        finish = str(ttrace_done.get("finish", finish))

    prefill_tok_s = (1000.0 * prompt_read / prompt_ms) if prompt_ms > 0.0 and prompt_read > 0 else 0.0
    decode_tok_s = (1000.0 * generated / decode_ms) if decode_ms > 0.0 and generated > 0 else 0.0

    stage_wait_ms_total: Optional[float] = None
    htod_bytes_total: Optional[int] = None
    htod_count_total: Optional[int] = None
    cpu_ms_total: Optional[float] = None
    route_wait_ms_total: Optional[float] = None
    batch_cached: Optional[int] = None
    batch_staged: Optional[int] = None
    gpu_experts: Optional[int] = None
    cpu_experts: Optional[int] = None

    if ttrace_done is not None:
        stage_wait_ms_total = float(ttrace_done.get("stage_wait_ms", 0.0))
        htod_bytes_total = int(ttrace_done.get("htod_bytes", 0))
        htod_count_total = int(ttrace_done.get("htod_count", 0))
        cpu_ms_total = float(ttrace_done.get("cpu_ms", 0.0))
        route_wait_ms_total = float(ttrace_done.get("route_wait_ms", 0.0))
        batch_cached = int(ttrace_done.get("batch_cached", 0))
        batch_staged = int(ttrace_done.get("batch_staged", 0))
        gpu_experts = int(ttrace_done.get("gpu_experts", 0))
        cpu_experts = int(ttrace_done.get("cpu_experts", 0))

    prefill_stage_wait_ms: Optional[float] = (
        round(sum(float(c.get("stage_wait_ms", 0.0)) for c in ttrace_chunks), 2) if ttrace_chunks else None
    )
    prefill_htod_bytes: Optional[int] = (
        sum(int(c.get("htod_bytes", 0)) for c in ttrace_chunks) if ttrace_chunks else None
    )
    prefill_htod_mib: Optional[float] = (
        round(prefill_htod_bytes / (1024.0 * 1024.0), 1) if prefill_htod_bytes is not None else None
    )

    return {
        "prompt_tokens": prompt_tokens,
        "prompt_read": prompt_read,
        "reused": reused,
        "prompt_ms": round(prompt_ms, 2),
        "prefill_s": round(prompt_ms / 1000.0, 3),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "generated": generated,
        "decode_ms": round(decode_ms, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "finish": finish,
        "drafts_accepted": drafts_accepted,
        "drafts_offered": drafts_offered,
        "stage_wait_ms": round(stage_wait_ms_total, 2) if stage_wait_ms_total is not None else None,
        "prefill_stage_wait_ms": prefill_stage_wait_ms,
        "htod_bytes": htod_bytes_total,
        "htod_mib": round(htod_bytes_total / (1024.0 * 1024.0), 1) if htod_bytes_total is not None else None,
        "prefill_htod_bytes": prefill_htod_bytes,
        "prefill_htod_mib": prefill_htod_mib,
        "htod_count": htod_count_total,
        "cpu_ms": round(cpu_ms_total, 2) if cpu_ms_total is not None else None,
        "route_wait_ms": round(route_wait_ms_total, 2) if route_wait_ms_total is not None else None,
        "batch_cached": batch_cached,
        "batch_staged": batch_staged,
        "gpu_experts": gpu_experts,
        "cpu_experts": cpu_experts,
        "tokens": tokens,
        "pp_chunks": len(bucket["pp_events"]),
    }


def parse_serve_output(
    stdout_text: str,
    stderr_text: str,
    expect_warmup: bool = False,
) -> Dict[str, Any]:
    info_line = ""
    completed: List[Dict[str, Any]] = []
    cur = _empty_req_bucket()
    errors: List[str] = []

    for raw in stdout_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("INFO "):
            info_line = line
        elif line.startswith("T "):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    cur["tokens"].append(int(parts[1]))
                except ValueError:
                    pass
        elif line.startswith("PP "):
            parts = line.split()
            if len(parts) >= 5:
                try:
                    cur["pp_events"].append(
                        {
                            "at": int(parts[1]),
                            "total": int(parts[2]),
                            "ms": float(parts[3]),
                            "tok_s": float(parts[4]),
                        }
                    )
                except ValueError:
                    pass
        elif line.startswith("TTRACE "):
            payload = line[7:].strip()
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            kind = obj.get("kind")
            if kind == "prefill_chunk":
                cur["ttrace_chunks"].append(obj)
            elif kind == "request_done":
                cur["ttrace_done"] = obj
        elif line.startswith("DONE "):
            cur["done_fields"] = line.split()
            completed.append(cur)
            cur = _empty_req_bucket()
        elif line.startswith("ERR "):
            errors.append(line[4:].strip())

    warmup_prompt_ms: Optional[float] = None
    if expect_warmup:
        if len(completed) >= 2:
            warmup_fields = _extract_req_fields(completed[0])
            warmup_prompt_ms = warmup_fields["prompt_ms"]
            measured_bucket = completed[-1]
        else:
            errors.append(f"expected warmup + measured request (2 DONE lines), saw {len(completed)}")
            measured_bucket = completed[-1] if completed else cur
    else:
        measured_bucket = completed[-1] if completed else cur

    measured = _extract_req_fields(measured_bucket)

    stderr_lines = stderr_text.splitlines()
    stage_fit_log = ""
    load_log = ""
    cache_trim_logs: List[str] = []
    for line in stderr_lines:
        stripped = line.strip()
        if "--stage-fit: Metal stage buffer" in stripped:
            stage_fit_log = stripped
        elif "strata-poly: loaded in " in stripped:
            load_log = stripped
        elif "the expert cache" in stripped:
            cache_trim_logs.append(stripped)

    measured.update(
        {
            "info_line": info_line,
            "load_log": load_log,
            "stage_fit_log": stage_fit_log,
            "cache_trim_logs": cache_trim_logs,
            "warmup_prompt_ms": warmup_prompt_ms,
            "completed_requests": len(completed),
            "errors": errors,
            "profile_lines": _extract_profile_lines(stderr_lines),
        }
    )
    return measured


def run_case(
    case: BenchCase,
    exe: Path,
    model: Path,
    max_context: int,
    max_new: int,
    prompt_ids: Sequence[int],
    warmup_ids: Sequence[int],
    expert_profile: Optional[Path],
    draft_vocab: Optional[Path],
    profile: bool,
    timeout_s: int,
    dense_requant: str = "q4_k",
    cache_bias_from_rank: int = 2,
    lossless: bool = False,
    freeze_experts: bool = False,
) -> Dict[str, Any]:
    t_wall0 = time.monotonic()
    swap_before = read_macos_swap_mib()
    expect_warmup = len(warmup_ids) > 0

    with tempfile.TemporaryDirectory(prefix=f"strata_5k_{case.case_id}_") as tmp_dir:
        # Copy expert-profile.txt into a per-case temp file because Engine::save_profile()
        # overwrites --expert-profile on exit; copying keeps every case isolated and read-only.
        profile_copy: Optional[Path] = None
        if expert_profile is not None:
            profile_copy = Path(tmp_dir) / "expert-profile.txt"
            shutil.copy2(expert_profile, profile_copy)

        cmd = build_case_command(
            case=case,
            exe=exe,
            model=model,
            max_context=max_context,
            expert_profile=profile_copy,
            draft_vocab=draft_vocab,
            dense_requant=dense_requant,
            cache_bias_from_rank=cache_bias_from_rank,
            lossless=lossless,
        )
        env, env_overrides = build_case_env(
            case=case,
            profile=profile,
            freeze_experts=freeze_experts,
        )
        stdin_lines: List[str] = []
        if expect_warmup:
            stdin_lines.append(f"GEN {DEFAULT_WARMUP_MAX_NEW} " + ",".join(str(x) for x in warmup_ids))
        stdin_lines.append(f"GEN {max_new} " + ",".join(str(x) for x in prompt_ids))
        stdin_lines.append("QUIT")
        stdin_payload = "\n".join(stdin_lines) + "\n"

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        stdout_chunks: List[str] = []
        stderr_chunks: List[str] = []

        def _feed_stdin() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(stdin_payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        def _drain(pipe: Any, sink: List[str]) -> None:
            try:
                for chunk in iter(lambda: pipe.read(65536), ""):
                    sink.append(chunk)
            finally:
                try:
                    pipe.close()
                except OSError:
                    pass

        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
        t_in.start()
        t_out.start()
        t_err.start()

        timed_out = False
        timer: Optional[threading.Timer] = None
        if timeout_s > 0:
            def _kill_on_timeout() -> None:
                nonlocal timed_out
                timed_out = True
                try:
                    proc.kill()
                except OSError:
                    pass

            timer = threading.Timer(timeout_s, _kill_on_timeout)
            timer.daemon = True
            timer.start()

        try:
            rc, rss_bytes = _wait4_rusage(proc)
        except BaseException:
            if timer is not None:
                timer.cancel()
            _terminate_process(proc)
            t_in.join(timeout=2.0)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            raise
        finally:
            if timer is not None:
                timer.cancel()
            t_in.join(timeout=5.0)
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)

    wall_s = round(time.monotonic() - t_wall0, 2)
    swap_after = read_macos_swap_mib()
    stdout_text = "".join(stdout_chunks)
    stderr_text = "".join(stderr_chunks)
    parsed = parse_serve_output(stdout_text, stderr_text, expect_warmup=expect_warmup)

    if timed_out:
        parsed["errors"].append(f"timeout after {timeout_s}s")
    elif rc != 0:
        tail = " | ".join(l.strip() for l in stderr_text.splitlines()[-5:] if l.strip())
        parsed["errors"].append(f"exit code {rc}: {tail[:240]}")
    else:
        if parsed["reused"] != 0:
            parsed["errors"].append(f"unexpected KV prefix reuse on measured request: reused={parsed['reused']}")
        if parsed["prompt_read"] != len(prompt_ids):
            parsed["errors"].append(
                f"measured prompt_read mismatch: got {parsed['prompt_read']}, expected {len(prompt_ids)}"
            )

    ok = (not timed_out) and rc == 0 and not parsed["errors"] and parsed["prompt_read"] == len(prompt_ids)

    return {
        "case_id": case.case_id,
        "binary": case.binary,
        "exe": str(exe),
        "prompt_batch": case.prompt_batch,
        "stage": case.stage_label(),
        "moe_agg": case.moe_agg,
        "bias_max": None if lossless else case.bias_max,
        "lossy_ref": False if lossless else case.lossy_ref,
        "lossless": lossless,
        "freeze_experts": freeze_experts,
        "env_overrides": env_overrides,
        "cmd": build_case_command(
            case=case,
            exe=exe,
            model=model,
            max_context=max_context,
            expert_profile=expert_profile,
            draft_vocab=draft_vocab,
            dense_requant=dense_requant,
            cache_bias_from_rank=cache_bias_from_rank,
            lossless=lossless,
        ),
        "ok": ok,
        "returncode": rc,
        "wall_s": wall_s,
        "peak_rss_bytes": rss_bytes,
        "peak_rss_gib": round(rss_bytes / (1024.0**3), 2) if rss_bytes is not None else None,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "metrics": parsed,
    }


def compare_tokens(base_tokens: Sequence[int], cand_tokens: Sequence[int]) -> Dict[str, Any]:
    n = min(len(base_tokens), len(cand_tokens))
    prefix_match = 0
    while prefix_match < n and base_tokens[prefix_match] == cand_tokens[prefix_match]:
        prefix_match += 1
    elem_match = sum(1 for i in range(n) if base_tokens[i] == cand_tokens[i])
    exact = (len(base_tokens) == len(cand_tokens)) and (prefix_match == len(base_tokens)) and (len(base_tokens) > 0)
    if exact:
        label = f"EXACT ({len(base_tokens)}/{len(base_tokens)})"
    elif not base_tokens or not cand_tokens:
        label = f"empty ({len(cand_tokens)} vs {len(base_tokens)})"
    else:
        label = f"diff@{prefix_match} ({prefix_match}/{len(base_tokens)} pfx, {elem_match}/{len(base_tokens)} eq)"
    return {
        "exact": exact,
        "prefix_match": prefix_match,
        "elem_match": elem_match,
        "base_len": len(base_tokens),
        "cand_len": len(cand_tokens),
        "label": label,
    }


# ---------------------------------------------------------------------------
# CLI formatting & entry point
# ---------------------------------------------------------------------------

def resolve_cases(raw_cases: str) -> List[BenchCase]:
    raw = (raw_cases or "all").strip()
    if raw.lower() == "all":
        return list(CASES)
    selected: List[BenchCase] = []
    seen = set()
    for part in raw.split(","):
        cid = part.strip()
        if not cid:
            continue
        if cid not in CASE_MAP:
            valid = ", ".join(c.case_id for c in CASES)
            raise ValueError(f"unknown case '{cid}' (valid: all, {valid})")
        if cid not in seen:
            selected.append(CASE_MAP[cid])
            seen.add(cid)
    if not selected:
        raise ValueError("--cases selected no benchmark cases")
    return selected


def format_env_delta(overrides: Dict[str, str]) -> str:
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in overrides.items())


def print_cases_list() -> None:
    print("Available benchmark cases:")
    for c in CASES:
        env_extra = " ".join(f"{k}={v}" for k, v in c.env_delta.items()) or "(base env only)"
        tag = " [lossy-ref]" if c.lossy_ref else ""
        agg_tag = " moe_agg=1" if c.moe_agg else ""
        print(
            f"  {c.case_id:<20} bin={c.binary:<9} b={c.prompt_batch:<4} "
            f"stage={c.stage_label():<7} bias_max={c.bias_max:<4}{agg_tag}{tag}"
        )
        print(f"    env+: {env_extra}")
        print(f"    desc: {c.description}")


def render_markdown_table(
    results: Sequence[Dict[str, Any]],
    lossless: bool = False,
    freeze_experts: bool = False,
) -> str:
    base_res = next((r for r in results if r["case_id"] == "p0_base" and r["ok"]), None)
    base_tokens: Optional[List[int]] = base_res["metrics"]["tokens"] if base_res else None

    headers = [
        "Case",
        "Binary",
        "PromptBatch",
        "Stage",
        "BiasMax",
        "Prefill tok/s",
        "Prefill s",
        "Decode tok/s",
        "StageWait ms",
        "HtoD MiB",
        "OutputMatch vs p0_base",
        "Peak RSS GiB",
    ]
    rows: List[List[str]] = []
    for r in results:
        m = r["metrics"]
        bias_str = "off" if r["bias_max"] is None else str(r["bias_max"])
        if not r["ok"]:
            err = (m["errors"][0] if m["errors"] else "failed")[:40]
            rows.append(
                [
                    r["case_id"],
                    r["binary"],
                    str(r["prompt_batch"]),
                    r["stage"],
                    bias_str,
                    "ERR",
                    "-",
                    "-",
                    "-",
                    "-",
                    err,
                    f"{r['peak_rss_gib']:.2f}" if r["peak_rss_gib"] is not None else "-",
                ]
            )
            continue

        if base_tokens is None:
            match_str = "n/a (no p0_base)"
        elif r["case_id"] == "p0_base":
            match_str = f"base ({len(m['tokens'])} tok)"
        else:
            cmp_res = compare_tokens(base_tokens, m["tokens"])
            r["output_match_vs_p0_base"] = cmp_res
            match_str = cmp_res["label"]

        sw = m["prefill_stage_wait_ms"] if m["prefill_stage_wait_ms"] is not None else m["stage_wait_ms"]
        htod = m["prefill_htod_mib"] if m["prefill_htod_mib"] is not None else m["htod_mib"]
        sw_str = f"{sw:.1f}" if sw is not None else "-"
        htod_str = f"{htod:.1f}" if htod is not None else "-"
        rss_str = f"{r['peak_rss_gib']:.2f}" if r["peak_rss_gib"] is not None else "-"

        rows.append(
            [
                r["case_id"],
                r["binary"],
                str(r["prompt_batch"]),
                r["stage"],
                bias_str,
                f"{m['prefill_tok_s']:.1f}",
                f"{m['prefill_s']:.2f}",
                f"{m['decode_tok_s']:.2f}",
                sw_str,
                htod_str,
                match_str,
                rss_str,
            ]
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append(
        "> Note: `StageWait ms` and `HtoD MiB` both report pure-prefill chunk totals "
        "(falling back to full-request totals only when no `prefill_chunk` trace was emitted)."
    )
    if not (lossless and freeze_experts):
        lines.append(
            "> Note: Under partial-cache lossy options (`--skip-weight`/`--cache-bias`) without "
            "`--freeze-experts`, differing stage reservations can shift cached expert placement (`L.slot`), "
            "so `OutputMatch vs p0_base` is informational; pass `--lossless --freeze-experts` for strict bit-exactness."
        )
    return "\n".join(lines)


def _env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M4 16 GB 5K-token prefill benchmark harness (baseline vs candidate).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--baseline-exe",
        type=Path,
        default=_env_path("POLYSTRATA_BENCH_BASELINE_EXE"),
        help="Path to baseline strata-poly binary (required when baseline cases are selected; env: POLYSTRATA_BENCH_BASELINE_EXE)",
    )
    ap.add_argument(
        "--candidate-exe",
        type=Path,
        default=DEFAULT_CANDIDATE_EXE,
        help="Path to candidate strata-poly binary",
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=_env_path("POLYSTRATA_BENCH_MODEL"),
        help="Path to GGUF model file (required unless --list-cases; env: POLYSTRATA_BENCH_MODEL)",
    )
    ap.add_argument(
        "--expert-profile",
        type=str,
        default="",
        help="Optional path to expert-profile.txt (omitted if empty or missing; copied to temp dir per case so source stays untouched)",
    )
    ap.add_argument(
        "--draft-vocab",
        type=str,
        default=str(DEFAULT_DRAFT_VOCAB),
        help="Optional path to draft_vocab.bin (omitted if empty or missing)",
    )
    ap.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional directory containing vocab.json for realistic deterministic prompt tokenization (falls back to Zipfian generator if omitted)",
    )
    ap.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help="Optional file with comma/whitespace-separated int32 token IDs (overrides synthetic document)",
    )
    ap.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS, help="Target prompt length in tokens")
    ap.add_argument(
        "--warmup-tokens",
        type=int,
        default=DEFAULT_WARMUP_TOKENS,
        help="Warmup request length sent before the measured prompt to warm Metal PSOs & steady-state cache (0 disables)",
    )
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="Tokens to generate on the measured request")
    ap.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT, help="--max-context passed to strata-poly")
    ap.add_argument(
        "--dense-requant",
        type=str,
        default="q4_k",
        help="--dense-requant spec passed to strata-poly (ignored with --lossless; use 'off' for non-qwen4exp synthetic fixtures)",
    )
    ap.add_argument(
        "--cache-bias-from-rank",
        type=int,
        default=2,
        help="--cache-bias-from-rank passed to strata-poly (ignored with --lossless; default 2 for Qwen4)",
    )
    ap.add_argument(
        "--lossless",
        action="store_true",
        help="Omit all partial-cache approximation flags (dense-requant, skip-weight, tail-renorm, cache-bias, prefill-cache-bias, prefill-skip-weight)",
    )
    ap.add_argument(
        "--freeze-experts",
        action="store_true",
        help="Set STRATA_FREEZE_EXPERTS=1 for strict deterministic expert placement parity benchmarking",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for synthetic prompt generation")
    ap.add_argument("--cases", type=str, default="all", help="Comma-separated case IDs or 'all'")
    ap.add_argument("--list-cases", action="store_true", help="Print available cases and exit 0")
    ap.add_argument(
        "--profile",
        action="store_true",
        help="Set STRATA_METAL_PROFILE=1 and STRATA_METAL_PROF=1 and capture profile summary lines",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write structured JSON report")
    ap.add_argument(
        "--allow-busy",
        action="store_true",
        help="Allow running even if another strata-poly process is currently active",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact command lines and env deltas for selected cases without executing strata-poly",
    )
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="Per-case wall-clock timeout in seconds")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.list_cases:
        print_cases_list()
        return 0

    try:
        selected = resolve_cases(args.cases)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.model is None:
        print("error: --model (or POLYSTRATA_BENCH_MODEL) is required", file=sys.stderr)
        return 2

    need_bins = {c.binary for c in selected}
    if "baseline" in need_bins and args.baseline_exe is None:
        print(
            "error: --baseline-exe (or POLYSTRATA_BENCH_BASELINE_EXE) is required when baseline cases are selected",
            file=sys.stderr,
        )
        return 2

    if args.prompt_tokens < 1 or args.max_new < 1 or args.warmup_tokens < 0:
        print("error: --prompt-tokens and --max-new must be >= 1, and --warmup-tokens must be >= 0", file=sys.stderr)
        return 2

    expert_profile = resolve_optional_file(args.expert_profile)
    draft_vocab = resolve_optional_file(args.draft_vocab)

    try:
        prompt_ids, prompt_meta = build_prompt_tokens(
            prompt_tokens=args.prompt_tokens,
            tokens_file=args.tokens_file,
            tokenizer_dir=args.tokenizer_dir,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"error: failed to construct prompt tokens: {exc}", file=sys.stderr)
        return 2

    if len(prompt_ids) + args.max_new > args.max_context:
        print(
            f"error: prompt ({len(prompt_ids)}) + max_new ({args.max_new}) exceeds --max-context ({args.max_context})",
            file=sys.stderr,
        )
        return 2
    if args.warmup_tokens > 0 and args.warmup_tokens + DEFAULT_WARMUP_MAX_NEW > args.max_context:
        print(
            f"error: warmup ({args.warmup_tokens}) + {DEFAULT_WARMUP_MAX_NEW} exceeds --max-context ({args.max_context})",
            file=sys.stderr,
        )
        return 2

    warmup_ids = build_warmup_tokens(prompt_ids, args.warmup_tokens)

    if args.dry_run:
        print("=== DRY RUN: M4 5K Prefill Benchmark ===")
        print(
            f"Prompt: {prompt_meta['count']} tokens (unique={prompt_meta['unique']}, "
            f"top10_share={prompt_meta['top10_share_pct']}%, sha256={prompt_meta['sha256_16']}, "
            f"source={prompt_meta['source']})"
        )
        print(
            f"Warmup: {len(warmup_ids)} tokens (gen={DEFAULT_WARMUP_MAX_NEW}) | "
            f"Max new: {args.max_new} | Max context: {args.max_context} | "
            f"Lossless: {args.lossless} | Freeze experts: {args.freeze_experts} | Profile: {args.profile}"
        )
        print(
            f"Expert profile: {expert_profile if expert_profile else '(omitted - missing or empty)'} "
            "(per-case temp copy used during real execution)"
        )
        print(f"Draft vocab: {draft_vocab if draft_vocab else '(omitted - missing or empty)'}")
        print(f"Selected cases ({len(selected)}): {', '.join(c.case_id for c in selected)}\n")
        for c in selected:
            exe = args.baseline_exe if c.binary == "baseline" else args.candidate_exe
            assert exe is not None
            cmd = build_case_command(
                case=c,
                exe=exe,
                model=args.model,
                max_context=args.max_context,
                expert_profile=expert_profile,
                draft_vocab=draft_vocab,
                dense_requant=args.dense_requant,
                cache_bias_from_rank=args.cache_bias_from_rank,
                lossless=args.lossless,
            )
            _, env_overrides = build_case_env(
                case=c,
                profile=args.profile,
                freeze_experts=args.freeze_experts,
            )
            print(f"[{c.case_id}] ({c.binary}) {c.description}")
            print(f"  env  : {format_env_delta(env_overrides)} (all inherited STRATA_* scrubbed)")
            print(f"  cmd  : {shlex.join(cmd)}")
            if warmup_ids:
                print(
                    f"  stdin: GEN {DEFAULT_WARMUP_MAX_NEW} <{len(warmup_ids)} warmup ids, first={warmup_ids[0]}> ; "
                    f"GEN {args.max_new} <{len(prompt_ids)} prompt ids, first={prompt_ids[0]}> ; QUIT"
                )
            else:
                print(f"  stdin: GEN {args.max_new} <{len(prompt_ids)} prompt ids> ; QUIT")
        return 0

    if not args.allow_busy:
        busy = find_busy_strata_poly()
        if busy:
            print(
                "error: refusing to benchmark while another strata-poly instance is active "
                "(pass --allow-busy to override):",
                file=sys.stderr,
            )
            for item in busy:
                print(f"  {item}", file=sys.stderr)
            return 1

    if "baseline" in need_bins and (args.baseline_exe is None or not args.baseline_exe.is_file()):
        print(f"error: baseline binary not found: {args.baseline_exe}", file=sys.stderr)
        return 2
    if "candidate" in need_bins and not args.candidate_exe.is_file():
        print(f"error: candidate binary not found: {args.candidate_exe}", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"error: model GGUF not found: {args.model}", file=sys.stderr)
        return 2

    print(
        f"Running {len(selected)} case(s) | prompt={prompt_meta['count']} tok "
        f"(unique={prompt_meta['unique']}, sha256={prompt_meta['sha256_16']}) | "
        f"warmup={len(warmup_ids)} tok | max_new={args.max_new} | max_context={args.max_context}"
    )

    results: List[Dict[str, Any]] = []
    for idx, c in enumerate(selected, start=1):
        exe = args.baseline_exe if c.binary == "baseline" else args.candidate_exe
        assert exe is not None
        bias_disp = "off" if args.lossless else str(c.bias_max)
        print(
            f"\n[{idx}/{len(selected)}] {c.case_id} ({c.binary}, b={c.prompt_batch}, "
            f"stage={c.stage_label()}, bias_max={bias_disp}) ...",
            flush=True,
        )
        res = run_case(
            case=c,
            exe=exe,
            model=args.model,
            max_context=args.max_context,
            max_new=args.max_new,
            prompt_ids=prompt_ids,
            warmup_ids=warmup_ids,
            expert_profile=expert_profile,
            draft_vocab=draft_vocab,
            profile=args.profile,
            timeout_s=args.timeout,
            dense_requant=args.dense_requant,
            cache_bias_from_rank=args.cache_bias_from_rank,
            lossless=args.lossless,
            freeze_experts=args.freeze_experts,
        )
        results.append(res)
        m = res["metrics"]
        if res["ok"]:
            sw = m["prefill_stage_wait_ms"] if m["prefill_stage_wait_ms"] is not None else m["stage_wait_ms"]
            htod = m["prefill_htod_mib"] if m["prefill_htod_mib"] is not None else m["htod_mib"]
            warmup_str = f" | warmup={m['warmup_prompt_ms']:.1f}ms" if m["warmup_prompt_ms"] is not None else ""
            print(
                f"  OK in {res['wall_s']:.1f}s | prefill={m['prefill_tok_s']:.1f} tok/s ({m['prefill_s']:.2f}s) | "
                f"decode={m['decode_tok_s']:.2f} tok/s ({m['generated']} tok) | "
                f"stage_wait={sw if sw is not None else '-'} ms | htod={htod if htod is not None else '-'} MiB | "
                f"rss={res['peak_rss_gib'] if res['peak_rss_gib'] is not None else '-'} GiB{warmup_str}",
                flush=True,
            )
            if m["stage_fit_log"]:
                print(f"  {m['stage_fit_log']}", flush=True)
            for trim_line in m["cache_trim_logs"]:
                print(f"  {trim_line}", flush=True)
        else:
            print(f"  FAIL (rc={res['returncode']}): {'; '.join(m['errors'])}", file=sys.stderr, flush=True)

    table = render_markdown_table(results, lossless=args.lossless, freeze_experts=args.freeze_experts)
    print("\n### M4 5K Prefill Benchmark Summary\n")
    print(table)

    if args.profile:
        print("\n### Profile & Staging Summary\n")
        for r in results:
            m = r["metrics"]
            print(f"#### {r['case_id']} ({r['binary']})")
            print(
                f"- warmup_prompt_ms={m['warmup_prompt_ms']} | "
                f"stage_wait_ms={m['stage_wait_ms']} (prefill_chunks={m['prefill_stage_wait_ms']}) | "
                f"prefill_htod_mib={m['prefill_htod_mib']} total_htod_mib={m['htod_mib']} (count={m['htod_count']}) | "
                f"batch_cached={m['batch_cached']} batch_staged={m['batch_staged']} | "
                f"cpu_ms={m['cpu_ms']} route_wait_ms={m['route_wait_ms']}"
            )
            for pl in m["profile_lines"][:40]:
                print(f"  {pl}")

    if args.json_out is not None:
        report = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": sys.version.split()[0],
            },
            "config": {
                "baseline_exe": str(args.baseline_exe) if args.baseline_exe else None,
                "candidate_exe": str(args.candidate_exe),
                "model": str(args.model),
                "expert_profile": str(expert_profile) if expert_profile else None,
                "draft_vocab": str(draft_vocab) if draft_vocab else None,
                "tokenizer_dir": str(args.tokenizer_dir) if args.tokenizer_dir else None,
                "warmup_tokens": len(warmup_ids),
                "max_new": args.max_new,
                "max_context": args.max_context,
                "lossless": args.lossless,
                "freeze_experts": args.freeze_experts,
                "profile": args.profile,
            },
            "prompt": prompt_meta,
            "results": results,
            "markdown_table": table,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = args.json_out.with_suffix(args.json_out.suffix + ".tmp")
        tmp_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_json.replace(args.json_out)
        print(f"\nWrote JSON report: {args.json_out}")

    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
