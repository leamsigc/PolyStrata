"""Metal poly defaults, setup flags and header-only memory estimates (no model payload reads)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from strata_control import user_args
from strata_control.mac_fit import parse_apple_chip
from tools.gguf_reader import GGUFFile

Q8_FAMILIES = frozenset({"qwen36", "ornith", "tiel", "minicpmv", "qwen4", "inkling"})
Q4_FAMILIES = frozenset({"inkling"})
NVFP4_FAMILIES = frozenset({"qwen4", "qwen4-gsq", "qwen4-gsq-swift"})
BASINKV_FAMILIES = frozenset({"qwen4", "qwen36", "ornith", "ornith122", "tiel", "clover"})
GDN_FAMILIES = frozenset({"qwen4", "qwen36", "ornith", "ornith122", "tiel"})
POLY_PROFILES = ("lossless", "fast", "off")
_BOOL_FLAGS = frozenset({
    "--ple-direct", "--ple-mmap", "--basinkv", "--kv-sparse", "--kv-whole",
    "--tail-renorm", "--no-tail-renorm", "--basinkv-paged", "--prefill-prefetch",
})
_SETUP_CHOICE_FLAGS = frozenset({
    "--max-context", "--kv", "--vision", "--mtp", "--spec-min-p",
    "--batch-mtp", "--layer-split", "--draft-model", "--no-draft",
})
SMALL_MAC_INKLING_MAX_GB = 20.0


def is_small_mac_inkling(family, ram_gb) -> bool:
    return family == "inkling" and ram_gb is not None and 0 < ram_gb <= SMALL_MAC_INKLING_MAX_GB


def normalize_poly_kv(kv):
    return "nvfp4" if kv == "fp4" else kv


def add_arguments(parser):
    parser.add_argument("--metal-optimize", action="store_true", default=None,
                        help="enable optimized strata-poly Metal kernels (default)")
    parser.add_argument("--no-metal-optimize", dest="metal_optimize", action="store_false", default=None,
                        help="disable optimized strata-poly Metal kernels")
    parser.add_argument("--metal-memory", choices=("legacy", "balanced"), default=None,
                        help="strata-poly memory policy (default balanced); omitted keeps a saved setting")
    parser.add_argument("--poly-kv", choices=("fp16", "q8_0", "q4_0", "nvfp4", "fp4"), default=None,
                        help="strata-poly KV override; default Q8 for compatible Qwen35MoE/Qwen4 models and <=20 GB Inkling Macs, otherwise FP16 (q4_0 for Inkling 2; nvfp4/fp4 for Qwen4)")
    parser.add_argument("--attn-requant", choices=("off", "q5_k", "q6_k", "q5_0", "q4_0", "iq4_nl"), default=None,
                        help="Inkling 2: requantize attention matrices at load (off disables)")
    parser.add_argument("--prompt-cache", type=int, default=None,
                        help="conversation checkpoints kept in RAM (0 disables)")
    parser.add_argument("--prompt-batch", type=int, default=None,
                        help="prompt tokens read per batch")
    parser.add_argument("--poly-profile", choices=POLY_PROFILES, default=None,
                        help="hardware-aware strata-poly auto-config profile on Apple Silicon: lossless (default), "
                             "fast (opt-in cache-bias / requant on partial-cache), or off")
    parser.add_argument("--no-draft", action="store_true", default=False,
                        help="disable the draft model or draft block (saved as \"mtp\": false until --mtp on)")


def requested(a):
    return any(
        getattr(a, key, None) is not None
        for key in ("metal_optimize", "metal_memory", "poly_kv", "attn_requant", "prompt_cache", "prompt_batch", "poly_profile")
    ) or bool(getattr(a, "no_draft", False))


def validate(a, poly_families):
    if requested(a) and a.family not in poly_families:
        raise ValueError(
            "--metal-optimize, --no-metal-optimize, --metal-memory, --poly-kv, --attn-requant, "
            "--prompt-cache, --prompt-batch, --poly-profile and --no-draft require a strata-poly --family"
        )
    kv = normalize_poly_kv(getattr(a, "poly_kv", None))
    if kv == "q8_0" and a.family not in Q8_FAMILIES:
        raise ValueError("--poly-kv q8_0 requires qwen36, ornith, tiel, minicpmv (Qwen35MoE), qwen4 (Qwen4) or inkling")
    if kv == "q4_0" and a.family not in Q4_FAMILIES:
        raise ValueError("--poly-kv q4_0 requires inkling")
    if kv == "nvfp4" and a.family not in NVFP4_FAMILIES:
        raise ValueError("--poly-kv nvfp4 requires qwen4 (qwen4, qwen4-gsq or qwen4-gsq-swift)")
    if getattr(a, "attn_requant", None) is not None and a.family != "inkling":
        raise ValueError("--attn-requant requires inkling")
    prompt_cache = getattr(a, "prompt_cache", None)
    if prompt_cache is not None and prompt_cache < 0:
        raise ValueError("--prompt-cache cannot be negative")
    prompt_batch = getattr(a, "prompt_batch", None)
    if prompt_batch is not None and (prompt_batch <= 0 or prompt_batch > 4096):
        raise ValueError("--prompt-batch must be between 1 and 4096")


def read_config(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def flag_value(args, flag, default=None):
    for i, value in enumerate(args):
        if value == flag and i + 1 < len(args):
            return args[i + 1]
        if value.startswith(flag + "="):
            return value[len(flag) + 1:]
    return default


def strip_flag(args, flag, *, takes_value=True):
    out = []
    i = 0
    while i < len(args):
        value = args[i]
        if value == flag:
            i += 2 if takes_value else 1
            continue
        if takes_value and value.startswith(flag + "="):
            i += 1
            continue
        out.append(value)
        i += 1
    args[:] = out


def explicit_args(a) -> list[str]:
    """Metal poly CLI flags explicitly given on this run so they beat carried user_args."""
    out = []
    optimize = getattr(a, "metal_optimize", None)
    if optimize is not None:
        out.append("--metal-optimize" if optimize else "--no-metal-optimize")
    for attr, flag in (
        ("metal_memory", "--metal-memory"),
        ("poly_kv", "--kv"),
        ("attn_requant", "--attn-requant"),
        ("prompt_cache", "--prompt-cache"),
        ("prompt_batch", "--prompt-batch"),
    ):
        value = getattr(a, attr, None)
        if attr == "poly_kv":
            value = normalize_poly_kv(value)
        if value is not None:
            out.extend((flag, str(value)))
    return out


def kv_header_error(headers, kv) -> str | None:
    """Return an error reason when GGUF headers cannot support --kv q8_0/q4_0/nvfp4, else None."""
    kv = normalize_poly_kv(kv)
    if kv not in ("q8_0", "q4_0", "nvfp4"):
        return None
    if not headers:
        if kv == "q4_0":
            return "--kv q4_0 requires a verified Inkling 2 GGUF header (key_length=128, value_length=128, relative_length=16)"
        if kv == "nvfp4":
            return "--kv nvfp4 requires a verified Qwen4 (qwen4exp) GGUF header (head_dim multiple of 16 up to 256, GQA group size in [1, 16])"
        return "--kv q8_0 requires a verified Qwen35MoE, Qwen4 or Inkling 2 GGUF header"
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    def pos_int(key):
        v = meta.get(f"{arch}.{key}") if isinstance(arch, str) else None
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None
    key_len = pos_int("attention.key_length")
    val_len = pos_int("attention.value_length")
    if kv == "q8_0":
        if arch in ("qwen35moe", "qwen4exp"):
            return None
        if arch in ("inkling2_loop", "inkling2") and key_len is not None and key_len % 32 == 0 and val_len == key_len:
            return None
        return "--kv q8_0 requires a verified Qwen35MoE, Qwen4 or Inkling 2 GGUF header (key_length == value_length, multiple of 32)"
    if kv == "nvfp4":
        n_kv = pos_int("attention.head_count_kv")
        n_head = pos_int("attention.head_count")
        if (arch == "qwen4exp" and key_len is not None and key_len <= 256 and key_len % 16 == 0 and
                val_len == key_len and n_kv is not None and n_head is not None and
                n_head % n_kv == 0 and 1 <= (n_head // n_kv) <= 16):
            return None
        return "--kv nvfp4 requires a verified Qwen4 (qwen4exp) GGUF header (key_length == value_length, multiple of 16 up to 256, GQA group size in [1, 16])"
    rel_len = pos_int("attention.relative_length")
    if arch in ("inkling2_loop", "inkling2") and key_len == 128 and val_len == 128 and rel_len == 16:
        return None
    return "--kv q4_0 requires a verified Inkling 2 GGUF header (key_length=128, value_length=128, relative_length=16)"


def apply_options(args, a, old, *, family=None, ram_gb=None, parallel=1):
    """Only these new controls survive a setup rerun; other setup rules stay unchanged."""
    previous = old.get("args", [])
    if not isinstance(previous, list) or not all(isinstance(x, str) for x in previous):
        previous = []
    optimize = getattr(a, "metal_optimize", None)
    if optimize is None:
        optimize = True
        for flag in previous:
            if flag in ("--metal-optimize", "--no-metal-optimize"):
                optimize = flag == "--metal-optimize"
    strip_flag(args, "--metal-optimize", takes_value=False)
    strip_flag(args, "--no-metal-optimize", takes_value=False)
    args.append("--metal-optimize" if optimize else "--no-metal-optimize")
    written = old.get("args_written", [])
    if not isinstance(written, list) or not all(isinstance(x, str) for x in written):
        written = []
    small_inkling = is_small_mac_inkling(family, ram_gb)
    for attr, flag, default in (
        ("metal_memory", "--metal-memory", "balanced"),
        ("poly_kv", "--kv", "q8_0" if (small_inkling and parallel < 2) else None),
        ("attn_requant", "--attn-requant", "q5_k" if small_inkling else None),
        ("prompt_cache", "--prompt-cache", 1 if small_inkling else None),
        ("prompt_batch", "--prompt-batch", 512 if small_inkling else None),
    ):
        value = getattr(a, attr, None)
        if value is None:
            if attr == "poly_kv" and old.get("poly_auto_kv") is True:
                prev_kv = flag_value(previous, flag, None)
                written_kv = flag_value(written, flag, None) if written else prev_kv
                # Unmodified auto-generated --kv is ephemeral so reruns can upgrade to BasinKV or --poly-profile off.
                value = default if prev_kv == written_kv else prev_kv
            else:
                value = flag_value(previous, flag, default)
        if attr == "poly_kv":
            value = normalize_poly_kv(value)
        if value is not None:
            strip_flag(args, flag, takes_value=True)
            args.extend((flag, str(value)))


def read_headers(paths):
    """Unknown geometry is reported, never replaced by a catalog-size guess."""
    try:
        return [GGUFFile(Path(path)) for path in paths], None
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as e:
        return [], f"GGUF header unavailable ({type(e).__name__})"


def estimate(headers, context, *, kv="fp16", memory="legacy", parallel=1, batch=None, draft=True, prompt_batch=1024):
    result = {"kv_initial_bytes": None, "kv_max_bytes": None, "recurrent_bytes": None,
              "working_bytes": None, "reason": "architecture geometry not estimated"}
    if not headers:
        result["reason"] = "GGUF geometry unavailable"
        return result
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    result["architecture"] = arch
    if arch not in ("qwen35moe", "qwen4exp", "inkling2_loop", "inkling2"):
        return result
    if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1 or (
            batch is not None and (not isinstance(batch, int) or isinstance(batch, bool) or batch < 0)):
        result["reason"] = "parallel slot count is not a valid integer"
        return result
    # The engine has one base sequence plus N batch slots when parallel > 1.
    slots = 1 + (batch if batch is not None else parallel if parallel > 1 else 0)
    if arch in ("inkling2_loop", "inkling2"):
        if not isinstance(prompt_batch, int) or isinstance(prompt_batch, bool) or prompt_batch <= 0:
            result["reason"] = "prompt batch size is not a valid positive integer"
            return result
        def num(*keys):
            for key in keys:
                full = arch + "." + key
                if full in meta:
                    n = meta[full]
                    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
            return None
        block_count = num("block_count")
        dim = num("attention.key_length")
        vdim = num("attention.value_length")
        window = num("attention.sliding_window")
        loop_start = num("loop.start", "loop.core_start")
        loop_end = num("loop.end", "loop.core_end")
        loop_count = num("loop.count", "num_loops")
        pattern = meta.get(arch + ".attention.sliding_window_pattern")
        heads_raw = meta.get(arch + ".attention.head_count_kv")
        if (not block_count or not dim or vdim != dim or not window or
                loop_start is None or loop_end is None or loop_count is None or
                loop_count < 1 or loop_start > loop_end or
                not isinstance(pattern, list) or not pattern or
                not all(isinstance(x, (bool, int)) for x in pattern)):
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        core = loop_end - loop_start
        if arch == "inkling2_loop":
            n_layer = block_count
            total_visits = n_layer + (loop_count - 1) * core
            if loop_end > n_layer or len(pattern) != n_layer:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
        else:
            # Unsloth inkling2 files store total visits in block_count; also accept unique-layer block_count
            # when pattern matches the expanded visit count.
            if len(pattern) == block_count:
                n_layer = block_count - (loop_count - 1) * core
                total_visits = block_count
            elif len(pattern) == block_count + (loop_count - 1) * core:
                n_layer = block_count
                total_visits = len(pattern)
            else:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
            if n_layer <= 0 or loop_end > n_layer:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
        if isinstance(heads_raw, int) and not isinstance(heads_raw, bool) and heads_raw > 0:
            heads_per_layer = [heads_raw] * n_layer
        elif (isinstance(heads_raw, list) and len(heads_raw) in (n_layer, total_visits) and
              all(isinstance(h, int) and not isinstance(h, bool) and h > 0 for h in heads_raw)):
            heads_per_layer = heads_raw
        else:
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        kv_fmt = "fp16" if kv == "auto" else kv
        if kv_fmt not in ("fp16", "q8_0", "q4_0") or (kv_fmt == "q8_0" and dim % 32 != 0) or (
                kv_fmt == "q4_0" and (dim != 128 or num("attention.relative_length") != 16)):
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        def row_bytes(h):
            if kv_fmt == "fp16":
                return 2 * h * dim * 2
            if kv_fmt == "q8_0":
                return 2 * h * (dim + (dim // 32) * 2)
            return 2 * h * (dim // 2 + (dim // 32) * 2)
        swa_rows = min(context, window + prompt_batch)
        full_initial = min(context, 4096) if memory == "balanced" else context
        full_max = context
        init_bytes = 0
        max_bytes = 0
        visits = 0
        for il in range(n_layer):
            passes = loop_count if loop_start <= il < loop_end else 1
            for p in range(passes):
                if il < loop_start:
                    visit_idx = il
                elif il < loop_end:
                    visit_idx = loop_start + p * core + (il - loop_start)
                else:
                    visit_idx = il + (loop_count - 1) * core
                is_swa = bool(pattern[il]) if arch == "inkling2_loop" else bool(pattern[visit_idx])
                h = heads_per_layer[il] if len(heads_per_layer) == n_layer else heads_per_layer[visit_idx]
                row = row_bytes(h)
                if is_swa:
                    init_bytes += row * swa_rows
                    max_bytes += row * swa_rows
                else:
                    init_bytes += row * full_initial
                    max_bytes += row * full_max
                visits += 1
        # Inkling2 enforces one_sequence with --kv q8_0/q4_0 (inkling2.cpp:149), and its DFlash2 drafter
        # lives in a separate SafeTensors file whose caches are not included in this GGUF KV total.
        ink_slots = 1 if kv_fmt in ("q8_0", "q4_0") else slots
        result.update(kv_initial_bytes=init_bytes * ink_slots,
                      kv_max_bytes=max_bytes * ink_slots,
                      kv_format=kv_fmt,
                      attention_layers=visits,
                      sequence_count=ink_slots,
                      draft_enabled=False,
                      reason=None)
        return result
    names = {t.name for header in headers for t in header.tensors}
    def number(key, default=None):
        n = meta.get(arch + "." + key, default)
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
    count, nextn = number("block_count"), number("nextn_predict_layers", 0)
    heads, dim = number("attention.head_count_kv"), number("attention.key_length")
    label = "Qwen35MoE" if arch == "qwen35moe" else "Qwen4"
    if not count or nextn is None or nextn >= count or not heads or not dim or number("attention.value_length") != dim:
        result["reason"] = f"{label} KV geometry incomplete"
        return result
    kv = normalize_poly_kv(kv)
    if kv == "auto":
        kv = "q8_0" if (arch == "qwen35moe" and dim % 32 == 0) else "fp16"
    result["kv_format"] = kv
    base = count - nextn
    draft_name = f"blk.{base}.nextn.eh_proj.weight"
    enabled = draft and draft_name in names and not any(
        f"blk.{base}.{key}" in names for key in ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight"))
    layers = range(base + int(enabled))
    attn = [i for i in layers if f"blk.{i}.attn_k.weight" in names]
    gdn = [i for i in layers if f"blk.{i}.attn_qkv.weight" in names or f"blk.{i}.attn_qkv_gate.weight" in names]
    n_head = number("attention.head_count")
    nvfp4_ok = (arch == "qwen4exp" and dim <= 256 and dim % 16 == 0 and
                n_head is not None and n_head > 0 and n_head % heads == 0 and 1 <= (n_head // heads) <= 16)
    if (len(attn) + len(gdn) != len(layers) or kv not in ("fp16", "q8_0", "nvfp4")
            or (kv == "q8_0" and dim % 32) or (kv == "nvfp4" and not nvfp4_ok)):
        result["reason"] = f"{label} layer or KV geometry incomplete"
        return result
    has_ple = "per_layer_token_embd.weight" in names
    if kv == "fp16":
        row = 2 * heads * (dim * 2)
    elif kv == "q8_0":
        row = 2 * heads * (dim + (dim // 32) * 2)
    else:
        row = 2 * heads * (dim // 2 + dim // 16)
    initial = min(context, 4096) if memory == "balanced" else context
    result.update(kv_initial_bytes=len(attn) * row * initial * slots,
                  kv_max_bytes=len(attn) * row * context * slots,
                  attention_layers=len(attn), sequence_count=slots, draft_enabled=enabled,
                  has_ple=has_ple, reason=None)
    state, groups, rank, inner = (number(k) for k in ("ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size"))
    if not gdn:
        result["recurrent_bytes"] = 0
    elif all(v is not None and v > 0 for v in (state, groups, rank, inner)):
        result["recurrent_bytes"] = len(gdn) * (3 * (2 * groups * state + inner) + rank * state * state) * 4 * slots
    return result


def report(result, say):
    def size(value):
        return "unknown" if value is None else f"{value / (1 << 30):.3f} GiB"
    say(f"  KV allocation estimate: initially {size(result['kv_initial_bytes'])}; "
        f"at maximum context {size(result['kv_max_bytes'])}")
    if result.get("kv_format"):
        say(f"  effective KV format: {result['kv_format']}")
    if result.get("sequence_count"):
        say(f"  includes {result['sequence_count']} sequence buffer(s) and "
            f"{'an enabled' if result['draft_enabled'] else 'no'} draft block")
    say(f"  recurrent sequence state: {size(result['recurrent_bytes'])}; "
        "additional working memory (scratch, speculative snapshots, caches): unknown")
    if result.get("reason"):
        say("  " + result["reason"])
    say("  These components are not a total memory requirement; weights, expert copies, "
        "the server and macOS also need memory.")


def default_min_free_mib(ram_gb: float) -> int | None:
    """Proportional unified-memory --conversation-cache-min-free-mib matching Layer 1 engine scaling."""
    if ram_gb <= 0.0 or ram_gb >= 32.0:
        return None
    total_mib = int(round(ram_gb * 1024.0))
    return max(512, min(2560, total_mib // 16))


def recommend_linger_tier(ram_gb: float) -> dict:
    """Auto-tiered Qwen4 Linger preset by Apple Silicon unified memory (mirrors terminal/tools/run-qwen4.sh).

    All tiers default to multi-slot concurrency so foreground chat never blocks behind background model_invoke:
    - <= 18 GiB (16 / 18 GB Macs): 24K compact 2-slot native NVFP4 KV (--kv nvfp4, conv cache 512 MiB, fp16 snapshots)
    - 19..47 GiB (24 / 32 / 36 GB Macs): 32K 2-slot native NVFP4 KV (--kv nvfp4, conv cache 1024 MiB, fp16 snapshots)
    - 48..95 GiB (48 / 64 GB Macs): 64K 4-slot 100% lossless Q8_0 KV (--kv-whole) + 2048 MiB conv/shared-prefix caches
    - >= 96 GiB (96 / 128 / 256 GB Macs): 128K 8-slot flagship lossless Q8_0 KV (--kv-whole) + 8192 MiB caches + unlimited thinking
    """
    ram = float(ram_gb or 0.0)
    if ram >= 96.0:
        return {
            "tier": ">=96GB",
            "mode": "linger-flagship-batch8",
            "context": 131072,
            "parallel": 8,
            "max_active_decode": 8,
            "decode_quantum": 16,
            "kv": "q8_0",
            "kv_whole": True,
            "basinkv_pool_mib": None,
            "lossless": True,
            "snap_dtype": None,
            "shared_prefix_mib": 8192,
            "conversation_cache_mib": 8192,
            "min_free_mib": 2560,
            "swap_adaptive": False,
            "effort_position": "start",
            "reasoning_budget_tokens": 0,
        }
    if ram >= 48.0:
        return {
            "tier": "48-95GB",
            "mode": "linger-lossless-batch4",
            "context": 65536,
            "parallel": 4,
            "max_active_decode": 4,
            "decode_quantum": 8,
            "kv": "q8_0",
            "kv_whole": True,
            "basinkv_pool_mib": None,
            "lossless": True,
            "snap_dtype": None,
            "shared_prefix_mib": 2048,
            "conversation_cache_mib": 2048,
            "min_free_mib": 2560,
            "swap_adaptive": False,
            "effort_position": "start",
            "reasoning_budget_tokens": 0,
        }
    if ram > 18.0:
        return {
            "tier": "24-36GB",
            "mode": "linger-batch2",
            "context": 32768,
            "parallel": 2,
            "max_active_decode": 2,
            "decode_quantum": 8,
            "kv": "nvfp4",
            "kv_whole": False,
            "basinkv_pool_mib": None,
            "lossless": False,
            "snap_dtype": "fp16",
            "shared_prefix_mib": 512,
            "conversation_cache_mib": 1024,
            "min_free_mib": default_min_free_mib(ram) or 2560,
            "swap_adaptive": ram <= 24.0,
            "effort_position": "start",
            "reasoning_budget_tokens": 0,
        }
    return {
        "tier": "<=18GB",
        "mode": "linger-compact-batch2",
        "context": 24576,
        "parallel": 2,
        "max_active_decode": 2,
        "decode_quantum": 8,
        "kv": "nvfp4",
        "kv_whole": False,
        "basinkv_pool_mib": None,
        "lossless": False,
        "snap_dtype": "fp16",
        "shared_prefix_mib": 512,
        "conversation_cache_mib": 512,
        "min_free_mib": default_min_free_mib(ram) or 2560,
        "swap_adaptive": True,
        "effort_position": "start",
        "reasoning_budget_tokens": 0,
    }


def recommend_poly_args(info, *, family, model="", model_spec=None, context=8192, parallel=1,
                        draft=True, profile="lossless", headers=(), estimate=None,
                        metal_memory="balanced") -> dict:
    """Derive Apple Silicon hardware-aware strata-poly flags from RAM, chip class, model size and workload."""
    if profile not in POLY_PROFILES:
        raise ValueError(f"unknown poly profile {profile!r} (expected one of {', '.join(POLY_PROFILES)})")
    info = info or {}
    ram_gb = float(info.get("ram_gb") or 0.0)
    hw = parse_apple_chip(info.get("chip", ""), ram_gb=ram_gb,
                          perf_cores=info.get("perf_cores", 0),
                          gpu_cores=info.get("gpu_cores", 0))
    if ram_gb <= 0.0:
        gpu_budget_gb = 0.0
    elif ram_gb <= 24.0 and metal_memory == "balanced":
        gpu_budget_gb = ram_gb * 0.48
    elif ram_gb < 64.0:
        gpu_budget_gb = min(ram_gb * 0.75, ram_gb - max(6.0, ram_gb * 0.20))
    else:
        gpu_budget_gb = ram_gb * 0.75

    spec = model_spec or {}
    est = estimate or {}
    header_has_ple = any(t.name == "per_layer_token_embd.weight" for h in (headers or ()) for t in getattr(h, "tensors", ()))
    has_ple = bool(est.get("has_ple")) or header_has_ple or float(spec.get("ple_gb") or 0.0) > 0.0 or family == "qwen4"
    ple_gb = float(spec.get("ple_gb") or 0.0)
    if ple_gb <= 0.0 and (est.get("has_ple") or header_has_ple) and family == "qwen4":
        ple_gb = 11.52
    if "arena_gb" in spec and "dense_gb" in spec:
        active_weights_gb = float(spec["arena_gb"]) + float(spec["dense_gb"])
    elif "download_gb" in spec:
        active_weights_gb = max(0.0, float(spec["download_gb"]) - ple_gb)
    else:
        active_weights_gb = 0.0

    parallel = max(1, int(parallel or 1))
    context = max(1, int(context or 8192))
    slots = 1 + (parallel if parallel > 1 else 0)
    kv_max_bytes = est.get("kv_max_bytes")
    if isinstance(kv_max_bytes, (int, float)) and kv_max_bytes > 0:
        scale = (544.0 / 1024.0) if est.get("kv_format") == "fp16" else 1.0
        kv_q8_max_gb = (float(kv_max_bytes) * scale) / (1 << 30)
    elif family in Q8_FAMILIES or family in BASINKV_FAMILIES or family in NVFP4_FAMILIES:
        kv_q8_max_gb = (11.0 * 544.0 * context * slots) / 1e9
    else:
        kv_q8_max_gb = 0.0

    runtime_overhead_gb = 1.5 if ram_gb <= 24.0 else 2.5
    resident_need_gb = active_weights_gb + kv_q8_max_gb + runtime_overhead_gb
    if ram_gb <= 0.0 or active_weights_gb <= 0.0:
        regime = "unknown"
    elif resident_need_gb <= gpu_budget_gb * 0.92:
        regime = "all_cached"
    elif resident_need_gb <= gpu_budget_gb * 1.15:
        regime = "tight_fit"
    else:
        regime = "partial_cache"

    base_plan = {
        "profile": profile,
        "hw": hw,
        "family": family,
        "model": model,
        "regime": regime,
        "gpu_budget_gb": round(gpu_budget_gb, 2),
        "active_weights_gb": round(active_weights_gb, 2),
        "ple_gb": round(ple_gb, 2),
        "kv_q8_max_gb": round(kv_q8_max_gb, 3),
        "resident_need_gb": round(resident_need_gb, 2),
    }
    if profile == "off":
        return {**base_plan, "args": [], "cfg_updates": {"poly_profile": "off"},
                "reasons": ["auto-config disabled (--poly-profile off)"]}

    args = []
    cfg_updates = {"poly_profile": profile}
    reasons = []

    min_free = default_min_free_mib(ram_gb)
    if min_free is not None:
        args += ["--conversation-cache-min-free-mib", str(min_free)]
        reasons.append(f"{ram_gb:g} GB unified memory: proportional host RAM floor {min_free} MiB")

    if family == "qwen4" and 0.0 < ram_gb <= 24.0:
        args += ["--conversation-cache-mib", "1024"]
        reasons.append("conversation KV cache (1024 MiB, bounded by host RAM floor) survives interleaved requests")
    elif regime == "all_cached" and ram_gb >= 48.0:
        conv_mib = 8192 if ram_gb >= 96.0 else 2048
        args += ["--conversation-cache-mib", str(conv_mib)]
        reasons.append(f"all_cached >=48 GB: conversation KV cache ({conv_mib} MiB) keeps multi-turn sessions hot")

    if has_ple and ((0.0 < ram_gb <= 32.0) or (ram_gb > 0.0 and active_weights_gb + ple_gb + 6.0 > ram_gb)):
        args.append("--ple-direct")
        reasons.append("direct PLE reader avoids page-cache pressure on unified memory")

    kv_tight = (gpu_budget_gb > 0.0 and active_weights_gb > 0.0
                and kv_q8_max_gb > max(0.5, gpu_budget_gb - active_weights_gb - 1.5))
    want_sparse_kv = (
        (regime == "partial_cache" and (context >= 32768 or parallel >= 2))
        or (regime == "tight_fit" and parallel >= 2 and context >= 32768)
        or (regime == "all_cached" and kv_tight and context >= 65536)
    )
    nvfp4_ok = (family in NVFP4_FAMILIES) and (not headers or kv_header_error(headers, "nvfp4") is None)
    use_nvfp4 = nvfp4_ok and want_sparse_kv and ram_gb > 0.0
    use_basinkv = (family in BASINKV_FAMILIES) and want_sparse_kv and not use_nvfp4
    if use_nvfp4:
        args += ["--kv", "nvfp4"]
        reasons.append(f"native NVFP4 KV cache (576 B/cell, -47% vs Q8_0) for Qwen4 {regime} long/batch workload")
    elif use_basinkv and ram_gb > 0.0:
        if ram_gb <= 18.0:
            pool_mib = 384 if parallel <= 2 else 480
        elif ram_gb <= 24.0:
            pool_mib = 512 if parallel <= 2 else 768
        elif ram_gb <= 48.0 and parallel <= 2:
            pool_mib = 768
        else:
            pool_mib = 1024
        args += ["--basinkv", "--basinkv-index", "sphere", "--basinkv-kv-quant", "wht_int4",
                 "--basinkv-hot-quant", "q8_0", "--basinkv-pool-mib", str(pool_mib)]
        reasons.append(f"BasinKV paged sparse KV offload (pool {pool_mib} MiB) for {regime} long/batch workload")
    elif family in Q8_FAMILIES and (regime in ("partial_cache", "tight_fit") or context >= 32768 or parallel >= 2):
        args += ["--kv", "q8_0"]
        reasons.append("Q8_0 KV cache halves attention memory footprint")

    if regime == "all_cached" and ram_gb >= 48.0 and not use_basinkv and not use_nvfp4:
        args.append("--kv-whole")
        reasons.append("all_cached >=48 GB: --kv-whole pre-allocates KV in VRAM to preserve Metal ICB graph capture")

    if parallel <= 1 and draft and regime == "partial_cache" and family in GDN_FAMILIES:
        args += ["--window", "2"]
        reasons.append("partial-cache GDN single-stream: --window 2 saves rollback snapshots and cold-expert fanout")
    elif parallel >= 2 and draft and family in GDN_FAMILIES:
        args += ["--batch-mtp", "auto"]
        reasons.append("adaptive batched speculative decoding (--batch-mtp auto)")

    if regime == "partial_cache":
        args += ["--defer-rank", "0"]
        reasons.append("async cold-expert deferral overlaps CPU experts with Metal GPU execution")

    if ram_gb > 0.0 and (parallel >= 2 or context >= 16384 or (family == "qwen4" and ram_gb <= 24.0)):
        if ram_gb <= 16.0:
            sp_mib = 1024 if parallel >= 2 else 512
        elif ram_gb <= 24.0:
            sp_mib = 1024 if parallel >= 2 else 512
        elif ram_gb <= 48.0:
            sp_mib = 2048
        else:
            sp_mib = 4096
        args += ["--shared-prefix-mib", str(sp_mib)]
        reasons.append(f"shared-prefix KV cache ({sp_mib} MiB)")

    has_cache_snap = _has_flag(args, "--shared-prefix-mib") or _has_flag(args, "--conversation-cache-mib")
    if family == "qwen4" and (
        (0.0 < ram_gb <= 24.0 and has_cache_snap)
        or (parallel >= 2 and draft and (regime in ("partial_cache", "tight_fit") or 0.0 < ram_gb <= 32.0))
    ):
        args += ["--snap-dtype", "fp16"]
        reasons.append("FP16 GDN snapshots halve speculative rollback and KV-cache snapshot memory")

    if parallel >= 3 and regime in ("partial_cache", "tight_fit"):
        cfg_updates["max_active_decode"] = "auto"
        reasons.append("auto active-decode slot cap avoids memory thrash under high concurrency")

    if profile == "fast" and regime in ("partial_cache", "tight_fit"):
        if family == "qwen4" and regime == "partial_cache":
            args += ["--dense-requant", "q4_k"]
            reasons.append("fast profile: Q4_K dense requant frees VRAM for additional hot experts")
        if family in GDN_FAMILIES:
            if family == "qwen4" and 0.0 < ram_gb <= 24.0:
                if parallel <= 1:
                    args += ["--cache-bias", "1.0", "--cache-bias-from-rank", "2",
                             "--skip-weight", "0.06", "--tail-renorm",
                             "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "2048",
                             "--prefill-prefetch"]
                    reasons.append("fast profile: rank-gated VRAM cache-bias, 2048-token prefill cache-bias "
                                   "and prefetch for <=24 GB Qwen4")
                else:
                    args += ["--cache-bias", "1.0", "--cache-bias-from-rank", "2", "--consensus-bias", "0.8",
                             "--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "2048",
                             "--prefill-prefetch", "--skip-weight", "0.06", "--tail-renorm"]
                    reasons.append("fast profile: rank-gated consensus routing, 2048-token prefill cache-bias "
                                   "and tail pruning for <=24 GB Qwen4 batch")
            elif parallel <= 1:
                args += ["--cache-bias", "0.5", "--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "2048"]
                reasons.append("fast profile: single-stream VRAM cache-bias (0.5) reduces cold CPU misses")
            else:
                args += ["--cache-bias", "1.0", "--cache-bias-from-rank", "2", "--consensus-bias", "0.8",
                         "--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "2048",
                         "--skip-weight", "0.06", "--tail-renorm"]
                reasons.append("fast profile: rank-gated consensus routing and tail pruning for partial-cache batch")

    return {**base_plan, "args": args, "cfg_updates": cfg_updates, "reasons": reasons}


def _has_flag(arg_list, flag):
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in arg_list)


def _iter_flag_groups(arg_list):
    i = 0
    n = len(arg_list)
    while i < n:
        tok = arg_list[i]
        if tok in _BOOL_FLAGS or "=" in tok or i + 1 >= n:
            yield tok, None
            i += 1
        else:
            yield tok, arg_list[i + 1]
            i += 2


def _user_preserved_args(old: dict) -> list[str]:
    if not isinstance(old, dict):
        return []
    captured = user_args.capture(old, _SETUP_CHOICE_FLAGS)
    raw_user = old.get(user_args.USER_KEY)
    if isinstance(raw_user, list) and all(isinstance(x, str) for x in raw_user):
        written = old.get(user_args.WRITTEN_KEY)
        cur_args = old.get("args")
        if isinstance(written, list) and isinstance(cur_args, list):
            was_flags = {user_args.flag_of(g) for g in user_args.groups(written)}
            cur_flags = {user_args.flag_of(g) for g in user_args.groups(cur_args)}
            deleted = was_flags - cur_flags
        else:
            deleted = set()
        seen = {user_args.flag_of(g) for g in user_args.groups(captured)}
        for g in user_args.groups(raw_user):
            f = user_args.flag_of(g)
            if f and f not in seen and f not in deleted:
                captured.extend(g)
                seen.add(f)
    if user_args.WRITTEN_KEY not in old and isinstance(old.get("args"), list):
        seen = {user_args.flag_of(g) for g in user_args.groups(captured)}
        for g in user_args.groups(old["args"]):
            f = user_args.flag_of(g)
            if f in ("--basinkv", "--kv-sparse", "--ple-mmap", "--no-tail-renorm") and f not in seen:
                captured.extend(g)
                seen.add(f)
    return captured


def apply_auto_profile(cfg, a, old, *, info, family, model="", model_spec=None,
                       context=8192, parallel=1, draft=True, headers=(), estimate=None,
                       allow_auto_kv=True) -> dict:
    """Resolve --poly-profile (CLI > saved > lossless), plan flags, and merge without overriding explicit/user flags."""
    old = old if isinstance(old, dict) else {}
    req = getattr(a, "poly_profile", None)
    saved = old.get("poly_profile")
    if req in POLY_PROFILES:
        profile = req
    elif saved in POLY_PROFILES:
        profile = saved
    else:
        profile = "lossless"
    existing = cfg.setdefault("args", [])
    metal_memory = flag_value(existing, "--metal-memory", "balanced")
    plan = recommend_poly_args(
        info, family=family, model=model, model_spec=model_spec,
        context=context, parallel=parallel, draft=draft, profile=profile,
        headers=headers, estimate=estimate, metal_memory=metal_memory,
    )
    user_preserved = _user_preserved_args(old)
    old_basinkv_cfg = bool(old.get("basinkv"))
    has_user_kv = _has_flag(existing, "--kv") or _has_flag(user_preserved, "--kv")
    has_user_basinkv = (
        _has_flag(existing, "--basinkv") or _has_flag(existing, "--kv-sparse")
        or _has_flag(user_preserved, "--basinkv") or _has_flag(user_preserved, "--kv-sparse")
        or old_basinkv_cfg
    )
    has_user_kv_resident = _has_flag(existing, "--kv-resident") or _has_flag(user_preserved, "--kv-resident")
    has_user_ple = (
        _has_flag(existing, "--ple-direct") or _has_flag(existing, "--ple-mmap")
        or _has_flag(user_preserved, "--ple-direct") or _has_flag(user_preserved, "--ple-mmap")
    )
    has_user_tail_renorm = (
        _has_flag(existing, "--tail-renorm") or _has_flag(existing, "--no-tail-renorm")
        or _has_flag(user_preserved, "--tail-renorm") or _has_flag(user_preserved, "--no-tail-renorm")
    )
    user_pb_raw = flag_value(existing, "--prefill-cache-bias", None)
    if user_pb_raw is None:
        user_pb_raw = flag_value(user_preserved, "--prefill-cache-bias", None)
    try:
        user_pb_off = user_pb_raw is not None and float(user_pb_raw) <= 0.0
    except (TypeError, ValueError):
        user_pb_off = False
    user_sp_off = (
        cfg.get("shared_prefix_mib") == 0
        or old.get("shared_prefix_mib") == 0
        or flag_value(existing, "--shared-prefix-mib", None) == "0"
        or flag_value(user_preserved, "--shared-prefix-mib", None) == "0"
    )
    user_conv_off = (
        flag_value(existing, "--conversation-cache-mib", None) == "0"
        or flag_value(user_preserved, "--conversation-cache-mib", None) == "0"
    )
    applied_args = []
    auto_added_kv = False
    auto_added_sp_mib = False
    for flag, val in _iter_flag_groups(plan["args"]):
        if _has_flag(existing, flag) or _has_flag(user_preserved, flag):
            continue
        if has_user_kv and (flag == "--kv" or flag.startswith("--basinkv")):
            continue
        if flag == "--kv" and (not allow_auto_kv or (headers and kv_header_error(headers, val))):
            continue
        if has_user_basinkv and (flag == "--kv" or flag == "--basinkv"):
            continue
        if (has_user_basinkv or has_user_kv_resident) and flag == "--kv-whole":
            continue
        if old_basinkv_cfg and flag.startswith("--basinkv-"):
            cfg_key = "basinkv_" + flag[len("--basinkv-"):].replace("-", "_")
            if old.get(cfg_key) is not None:
                continue
        if has_user_ple and flag in ("--ple-direct", "--ple-mmap"):
            continue
        if has_user_tail_renorm and flag in ("--tail-renorm", "--no-tail-renorm"):
            continue
        if user_pb_off and flag == "--prefill-cache-bias-max":
            continue
        if user_sp_off and flag == "--shared-prefix-mib":
            continue
        if user_sp_off and user_conv_off and not (parallel >= 2 and draft) and flag == "--snap-dtype":
            continue
        existing.append(flag)
        applied_args.append(flag)
        if val is not None:
            existing.append(val)
            applied_args.append(val)
        if flag == "--kv":
            auto_added_kv = True
        elif flag == "--shared-prefix-mib":
            auto_added_sp_mib = True
    ram_gb = float((info or {}).get("ram_gb") or 0.0)
    has_sp_dir = (
        _has_flag(existing, "--shared-prefix-dir") or _has_flag(user_preserved, "--shared-prefix-dir")
        or bool(cfg.get("shared_prefix_dir")) or bool(old.get("shared_prefix_dir"))
    )
    if (auto_added_sp_mib and family == "qwen4" and 0.0 < ram_gb <= 24.0
            and not has_sp_dir and isinstance(cfg.get("tokenizer"), str) and cfg["tokenizer"].strip()):
        sp_dir = str(Path(cfg["tokenizer"]).parent / "shared-prefix")
        existing += ["--shared-prefix-dir", sp_dir]
        applied_args += ["--shared-prefix-dir", sp_dir]
    plan["applied_args"] = applied_args
    cfg["poly_profile"] = profile
    cfg["poly_auto_kv"] = auto_added_kv
    old_auto_mad = (old.get("poly_auto_max_active_decode") is True
                    and old.get("max_active_decode") == "auto")
    old_auto_defaults = old.get("poly_auto_cfg_defaults")
    if not isinstance(old_auto_defaults, dict):
        old_auto_defaults = {}
    auto_set_mad = False
    new_auto_defaults = {}
    for key, val in plan["cfg_updates"].items():
        if key == "poly_profile":
            continue
        if key == "max_active_decode":
            if key not in cfg and (key not in old or old_auto_mad):
                cfg[key] = val
                auto_set_mad = True
        else:
            was_auto = key in old_auto_defaults and old.get(key) == old_auto_defaults[key]
            if key not in cfg and (key not in old or was_auto):
                cfg[key] = val
                new_auto_defaults[key] = val
    cfg["poly_auto_max_active_decode"] = auto_set_mad
    if new_auto_defaults or old_auto_defaults:
        cfg["poly_auto_cfg_defaults"] = new_auto_defaults
    return plan


def reconcile_carried_config(done: dict, plan: dict | None, previous: dict | None) -> None:
    """Post-carry cleanup of auto-owned config keys and defensive mutual-exclusion on carried user flags."""
    prev = previous if isinstance(previous, dict) else {}
    if (prev.get("poly_auto_max_active_decode") is True
            and prev.get("max_active_decode") == "auto"
            and not done.get("poly_auto_max_active_decode")
            and done.get("max_active_decode") == "auto"):
        done.pop("max_active_decode", None)
    prev_auto_defaults = prev.get("poly_auto_cfg_defaults")
    cur_auto_defaults = done.get("poly_auto_cfg_defaults")
    if isinstance(prev_auto_defaults, dict):
        cur_map = cur_auto_defaults if isinstance(cur_auto_defaults, dict) else {}
        for key, auto_val in prev_auto_defaults.items():
            if key not in cur_map and done.get(key) == auto_val:
                done.pop(key, None)
    if done.get("poly_auto_cfg_defaults") == {}:
        done.pop("poly_auto_cfg_defaults", None)

    args_list = done.get("args")
    if not isinstance(args_list, list) or not isinstance(plan, dict):
        return
    applied_flags = {f for f, _ in _iter_flag_groups(plan.get("applied_args") or [])}
    if not applied_flags:
        return
    gs = user_args.groups(args_list)

    def _gflag(g):
        f = user_args.flag_of(g)
        return f.split("=", 1)[0] if f else ""

    final_flags = {_gflag(g) for g in gs if _gflag(g)}
    drop: set[str] = set()
    has_basinkv = ("--basinkv" in final_flags) or ("--kv-sparse" in final_flags) or bool(done.get("basinkv"))
    has_kv = "--kv" in final_flags
    if "--kv" in applied_flags and has_basinkv:
        drop.add("--kv")
        done["poly_auto_kv"] = False
    if "--basinkv" in applied_flags and has_kv:
        drop.update(f for f in applied_flags if f.startswith("--basinkv"))
    if "--kv-whole" in applied_flags and (has_basinkv or "--kv-resident" in final_flags):
        drop.add("--kv-whole")
    if "--ple-direct" in applied_flags and "--ple-mmap" in final_flags:
        drop.add("--ple-direct")
    if "--tail-renorm" in applied_flags and "--no-tail-renorm" in final_flags:
        drop.add("--tail-renorm")
    if "--shared-prefix-dir" in applied_flags:
        sp_val = flag_value(args_list, "--shared-prefix-mib", None)
        if done.get("shared_prefix_mib") == 0 or (sp_val is None and not done.get("shared_prefix_mib")) or sp_val == "0":
            drop.add("--shared-prefix-dir")
    if "--prefill-cache-bias-max" in applied_flags:
        pb_val = flag_value(args_list, "--prefill-cache-bias", None)
        try:
            if pb_val is None or float(pb_val) <= 0.0:
                drop.add("--prefill-cache-bias-max")
        except (TypeError, ValueError):
            drop.add("--prefill-cache-bias-max")
    if drop:
        done["args"] = user_args.flat([g for g in gs if _gflag(g) not in drop])


def report_plan(plan, say):
    """Print a concise plain-English summary of the hardware-aware auto-config plan."""
    hw = plan.get("hw") or {}
    chip = hw.get("chip") or "Apple Silicon"
    ram_gb = hw.get("ram_gb") or 0.0
    gpu_family = hw.get("gpu_family") or "unknown"
    bw = hw.get("est_bandwidth_gbs") or 0
    profile = plan.get("profile", "lossless")
    regime = plan.get("regime", "unknown")
    parts = [chip]
    if ram_gb > 0:
        parts.append(f"{ram_gb:g} GB RAM")
    if gpu_family != "unknown":
        parts.append(gpu_family)
    if bw > 0:
        parts.append(f"~{bw} GB/s")
    say(f"  Hardware auto-config ({profile}): {', '.join(parts)}; residency={regime}")
    if plan.get("gpu_budget_gb") and plan.get("active_weights_gb"):
        ple_note = f" (+ {plan['ple_gb']:.1f} GiB PLE table)" if plan.get("ple_gb") else ""
        say(f"  active weights ~{plan['active_weights_gb']:.1f} GiB vs Metal budget ~{plan['gpu_budget_gb']:.1f} GiB{ple_note}")
    auto_args = plan["applied_args"] if "applied_args" in plan else (plan.get("args") or [])
    if auto_args:
        say("  auto flags: " + " ".join(auto_args))
    elif profile == "off":
        say("  auto flags: none (--poly-profile off)")
    else:
        say("  auto flags: none (engine defaults fit this Mac)")
    if profile == "lossless" and regime == "partial_cache":
        say("  tip: add --poly-profile fast for opt-in cache-bias / dense-requant speedups on partial-cache Macs")
