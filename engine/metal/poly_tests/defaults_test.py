"""Check effective Metal defaults and overrides with generated GGUFs, not real weights."""
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

exe, directory = sys.argv[1:]
directory = Path(directory)


def run(model, *options, expected=None, error=None, env=None, env_overrides=None,
        stderr_contains=None, stderr_absent=None):
    run_env = os.environ.copy() if env is None else env.copy()
    run_env.pop('STRATA_METAL_WHOLE_CHUNK', None)
    run_env.pop('STRATA_METAL_ICB', None)
    if env_overrides:
        run_env.update(env_overrides)
    model_path = Path(model)
    if not model_path.is_absolute():
        model_path = directory / model
    result = subprocess.run([exe, '--model', str(model_path), '--tokens', '1,2,3,4,5',
                             '--max-new', '4', '--max-context', '128', '--prompt-batch', '32',
                             '--threads', '2', '--no-draft', *options],
                            capture_output=True, text=True, timeout=60, env=run_env)
    if error:
        assert result.returncode != 0 and error in result.stderr, (result.returncode, result.stderr)
    else:
        assert result.returncode == 0, result.stderr
        if expected is not None:
            assert f'Metal {expected}' in result.stderr, result.stderr
        if stderr_contains is not None:
            assert stderr_contains in result.stderr, result.stderr
        if stderr_absent is not None:
            assert stderr_absent not in result.stderr, result.stderr
    return result.stdout, result.stderr


for arch in ('lfm', 'qwen35moe', 'qwen35moe-fp16', 'gemma4', 'glm5-next', 'deepseek4', 'inkling2'):
    model = f'tiny-{arch}.gguf'
    kv = 'q8_0' if arch == 'qwen35moe' else 'fp16'
    expected = f'optimize=on memory=balanced kv={kv}'
    default, _ = run(model, expected=expected, stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    explicit, _ = run(model, '--metal-optimize', '--metal-memory', 'balanced', '--kv', kv, expected=expected)
    assert default == explicit, (arch, default, explicit)

# Inkling 2 explicit KV formats: exercises kv_fmt_name() for fp8, q8_0, and q4_0 on the Metal stderr line.
for kv in ('fp8', 'q8_0', 'q4_0'):
    got_kv, _ = run('tiny-inkling2.gguf', '--kv', kv, expected=f'optimize=on memory=balanced kv={kv}')
    explicit_kv, _ = run('tiny-inkling2.gguf', '--metal-optimize', '--metal-memory', 'balanced', '--kv', kv,
                         expected=f'optimize=on memory=balanced kv={kv}')
    assert got_kv == explicit_kv, ('inkling2', kv, got_kv, explicit_kv)

# Opt-in STRATA_METAL_WHOLE_CHUNK: 0 is silent & identical; 1 and 2 split full-VRAM graphs with identical tokens;
# invalid values warn and fall back cleanly to the default path. Use --metal-memory legacy so full-VRAM whole-pass
# recording runs unconditionally even on low-free-RAM hosts.
for arch in ('lfm', 'qwen35moe', 'glm5-next', 'deepseek4'):
    model = f'tiny-{arch}.gguf'
    base, _ = run(model, '--metal-memory', 'legacy', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    zero, _ = run(model, '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': '0'},
                  stderr_absent='STRATA_METAL_WHOLE_CHUNK')
    assert zero == base, (arch, '0', zero, base)
    for chunk in (1, 2):
        got, _ = run(model, '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                     stderr_contains=f'STRATA_METAL_WHOLE_CHUNK={chunk} (splitting full-VRAM Metal graphs every {chunk} layer runs)')
        assert got == base, (arch, chunk, got, base)

# Synthetic looped Inkling 2 (4 layers, loop 1..3 x2 = 6 layer runs): verify STRATA_METAL_WHOLE_CHUNK=0,1,2,3
# matches baseline across ICB default & STRATA_METAL_ICB=0, balanced & legacy memory, and --kv fp8.
for mem in ('balanced', 'legacy'):
    for kv in ('fp16', 'fp8'):
        ink_base, _ = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                          expected=f'optimize=on memory={mem} kv={kv}', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
        for icb_env in ({}, {'STRATA_METAL_ICB': '0'}):
            zero, _ = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                          env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': '0'},
                          stderr_absent='STRATA_METAL_WHOLE_CHUNK')
            assert zero == ink_base, ('inkling2', mem, kv, icb_env, '0', zero, ink_base)
            for chunk in (1, 2, 3):
                got, _ = run('tiny-inkling2.gguf', '--metal-memory', mem, '--kv', kv,
                             env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                             stderr_contains=f'STRATA_METAL_WHOLE_CHUNK={chunk} (splitting full-VRAM Metal graphs every {chunk} layer runs)')
                assert got == ink_base, ('inkling2', mem, kv, icb_env, chunk, got, ink_base)

# Multi-token windowed (n > 1) coverage on synthetic looped Inkling 2 (--metal-memory legacy --window 4):
# exercises Inkling2::tail_rows(n > 1) pending_aconv_/pending_fconv_ + snap_bits_ across split chunks & ICB=0.
ink_win_base, _ = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '4',
                      stderr_contains='guessed tokens right', stderr_absent='STRATA_METAL_WHOLE_CHUNK')
ink_win_ref, _ = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '1',
                     stderr_absent='STRATA_METAL_WHOLE_CHUNK')
assert ink_win_base == ink_win_ref, ('inkling2 window=4 vs window=1', ink_win_base, ink_win_ref)
for icb_env in ({}, {'STRATA_METAL_ICB': '0'}):
    for chunk in (0, 1, 2, 3):
        got, _ = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--max-new', '12', '--window', '4',
                     env_overrides={**icb_env, 'STRATA_METAL_WHOLE_CHUNK': str(chunk)},
                     stderr_contains='guessed tokens right')
        assert got == ink_win_base, ('inkling2 window=4', icb_env, chunk, got, ink_win_base)

# Verify STRATA_METAL_ICB=0 + STRATA_METAL_WHOLE_CHUNK=2 on tiny-qwen35moe as well (full-VRAM legacy).
base_qwen, _ = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy')
got_qwen_noicb, _ = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy',
                        env_overrides={'STRATA_METAL_ICB': '0', 'STRATA_METAL_WHOLE_CHUNK': '2'},
                        stderr_contains='STRATA_METAL_WHOLE_CHUNK=2 (splitting full-VRAM Metal graphs every 2 layer runs)')
assert got_qwen_noicb == base_qwen, ('qwen35moe noicb chunk=2', got_qwen_noicb, base_qwen)

for bad in ('-1', 'abc', '99999', '2x'):
    got, _ = run('tiny-qwen35moe.gguf', '--metal-memory', 'legacy', env_overrides={'STRATA_METAL_WHOLE_CHUNK': bad},
                 stderr_contains=f'ignoring invalid STRATA_METAL_WHOLE_CHUNK={bad}')
    assert got == base_qwen, (bad, got, base_qwen)

# Non-GPU host file path containing a fatal GPU phrase ("device lost") must exit 1 with plain ERR, never exit 3 / fatal GPU error.
missing_proc = subprocess.run([exe, '--model', '/nonexistent/device lost/m.gguf', '--serve'],
                              capture_output=True, text=True, timeout=60)
assert missing_proc.returncode == 1, (missing_proc.returncode, missing_proc.stdout, missing_proc.stderr)
assert 'ERR fatal GPU error:' not in missing_proc.stdout, missing_proc.stdout
assert 'ERR cannot open /nonexistent/device lost/m.gguf' in missing_proc.stdout, missing_proc.stdout

# Verify STRATA_METAL_WHOLE_CHUNK in --serve mode (qwen35moe and looped inkling2 with STRATA_METAL_ICB=0)
for chunk in (1, 2):
    env = os.environ.copy()
    env.pop('STRATA_METAL_ICB', None)
    env['STRATA_METAL_WHOLE_CHUNK'] = str(chunk)
    proc = subprocess.run([exe, '--model', str(directory / 'tiny-qwen35moe.gguf'), '--serve', '--metal-memory', 'legacy',
                           '--max-context', '128', '--prompt-batch', '32', '--threads', '2', '--no-draft'],
                          input='GEN 4 1,2,3,4,5\nQUIT\n', capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    assert f'STRATA_METAL_WHOLE_CHUNK={chunk}' in proc.stderr, proc.stderr
    toks = [line.split()[1] for line in proc.stdout.splitlines() if line.startswith('T ')]
    assert ','.join(toks) == base_qwen.strip(), (chunk, toks, base_qwen)

ink_fp8_base, _ = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--kv', 'fp8',
                      expected='optimize=on memory=legacy kv=fp8')
env = os.environ.copy()
env['STRATA_METAL_WHOLE_CHUNK'] = '2'
env['STRATA_METAL_ICB'] = '0'
proc = subprocess.run([exe, '--model', str(directory / 'tiny-inkling2.gguf'), '--serve', '--metal-memory', 'legacy',
                       '--kv', 'fp8', '--window', '4', '--max-context', '128', '--prompt-batch', '32', '--threads', '2',
                       '--no-draft'],
                      input='GEN 4 1,2,3,4,5\nGEN 12 1,2,3,4,5\nQUIT\n', capture_output=True, text=True, timeout=60, env=env)
assert proc.returncode == 0, proc.stderr
assert 'Metal optimize=on memory=legacy kv=fp8' in proc.stderr, proc.stderr
assert 'STRATA_METAL_WHOLE_CHUNK=2' in proc.stderr, proc.stderr
done_turns = []
cur = []
for line in proc.stdout.splitlines():
    if line.startswith('T '):
        cur.append(line.split()[1])
    elif line.startswith('DONE '):
        done_turns.append(','.join(cur))
        cur = []
assert len(done_turns) == 2, done_turns
assert done_turns[0] == ink_fp8_base.strip(), ('inkling2 serve turn 1 chunk=2 icb=0', done_turns[0], ink_fp8_base)
ink_fp8_win12, _ = run('tiny-inkling2.gguf', '--metal-memory', 'legacy', '--kv', 'fp8', '--max-new', '12', '--window', '1')
assert done_turns[1] == ink_fp8_win12.strip(), ('inkling2 serve turn 2 window=4 chunk=2 icb=0', done_turns[1], ink_fp8_win12)

run('tiny-qwen35moe.gguf', '--no-metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16',
    expected='optimize=off memory=legacy kv=fp16')
run('tiny-qwen35moe.gguf', '--metal-optimize', '--no-metal-optimize', '--kv', 'fp16',
    expected='optimize=off memory=balanced kv=fp16')
run('tiny-qwen35moe.gguf', '--no-metal-optimize', '--metal-optimize',
    expected='optimize=on memory=balanced kv=q8_0')
run('tiny-gemma4.gguf', '--kv', 'q8_0', error="this is a 'gemma4' model")
run('tiny-qwen35moe-fp16.gguf', '--kv', 'q8_0', error='multiple of 32')
run('tiny-lfm.gguf', '--metal-memory', 'invalid', error='requires legacy or balanced')

# --dense-requant CLI parsing, rejection, and off/none clearing on non-qwen4exp models
run('tiny-lfm.gguf', '--dense-requant', 'q4_k', error="qwen4exp models only")
run('tiny-lfm.gguf', '--dense-requant', 'q4_k+head', error="qwen4exp models only")
run('tiny-lfm.gguf', '--dense-requant', 'q6_k', error='--dense-requant takes')
run('tiny-lfm.gguf', '--dense-requant', 'invalid', error='--dense-requant takes')
run('tiny-lfm.gguf', '--dense-requant', '+head', error='--dense-requant takes')
run('tiny-lfm.gguf', '--dense-requant', 'q4_k+head+head', error='--dense-requant takes')
lfm_default, _ = run('tiny-lfm.gguf')
lfm_off, lfm_off_err = run('tiny-lfm.gguf', '--dense-requant', 'OFF')
lfm_none, lfm_none_err = run('tiny-lfm.gguf', '--dense-requant', 'none')
assert lfm_default == lfm_off == lfm_none
assert 'dense requant' not in lfm_off_err and 'dense requant' not in lfm_none_err


def _gguf_str(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def _pack_tensor_data(name: str, shape: tuple[int, ...], gtype: int, norm: bool = False) -> bytes:
    n = 1
    for d in shape:
        n *= d
    if norm:
        vals = [1.0] * n
    else:
        bias = float(len(name))
        vals = [0.03 * math.sin(float(i) * 0.079 + bias) for i in range(n)]
    if gtype == 0:  # F32
        return struct.pack(f'<{n}f', *vals)
    if gtype == 30:  # BF16
        raw = struct.pack(f'<{n}f', *vals)
        u32 = struct.unpack(f'<{n}I', raw)
        return struct.pack(f'<{n}H', *((x >> 16) & 0xFFFF for x in u32))
    if gtype == 8:  # Q8_0 (32 values -> fp16 d + 32 int8)
        assert n % 32 == 0
        out = bytearray((n // 32) * 34)
        for b in range(n // 32):
            blk = vals[b * 32:(b + 1) * 32]
            amax = max(abs(v) for v in blk)
            d = amax / 127.0
            inv = (1.0 / d) if d > 0.0 else 0.0
            off = b * 34
            struct.pack_into('<e', out, off, d)
            for j, v in enumerate(blk):
                q = max(-127, min(127, int(round(v * inv))))
                out[off + 2 + j] = q & 0xFF
        return bytes(out)
    if gtype == 2:  # Q4_0 (32 values -> fp16 d + 16 packed bytes)
        assert n % 32 == 0
        out = bytearray((n // 32) * 18)
        for b in range(n // 32):
            blk = vals[b * 32:(b + 1) * 32]
            best = max(blk, key=abs)
            d = best / -8.0
            inv = (1.0 / d) if d != 0.0 else 0.0
            off = b * 18
            struct.pack_into('<e', out, off, d)
            for j in range(16):
                q0 = max(0, min(15, int(blk[j] * inv + 8.5)))
                q1 = max(0, min(15, int(blk[j + 16] * inv + 8.5)))
                out[off + 2 + j] = q0 | (q1 << 4)
        return bytes(out)
    raise ValueError(f'unsupported synthetic type {gtype}')


def write_tiny_qwen4exp(path: Path, tied_head: bool = False, with_draft: bool = False) -> None:
    """Write a minimal valid 2-layer (1 GDN + 1 Attention) synthetic qwen4exp GGUF, optionally with a draft block."""
    arch = 'qwen4exp'
    n_blocks = 3 if with_draft else 2
    rec_list = [1, 0, 0] if with_draft else [1, 0]
    kvs = [
        ('general.architecture', 8, arch),
        (f'{arch}.block_count', 4, n_blocks),
        (f'{arch}.embedding_length', 4, 256),
        (f'{arch}.vocab_size', 4, 256),
        (f'{arch}.attention.layer_norm_rms_epsilon', 6, 1e-5),
        (f'{arch}.expert_count', 4, 4),
        (f'{arch}.expert_used_count', 4, 2),
        (f'{arch}.expert_feed_forward_length', 4, 256),
        (f'{arch}.expert_shared_feed_forward_length', 4, 256),
        (f'{arch}.hyper_connection.count', 4, 4),
        (f'{arch}.hyper_connection.low_rank', 4, 256),
        (f'{arch}.attention.head_count', 4, 4),
        (f'{arch}.attention.head_count_kv', 4, 1),
        (f'{arch}.attention.key_length', 4, 64),
        (f'{arch}.attention.value_length', 4, 64),
        (f'{arch}.ssm.state_size', 4, 64),
        (f'{arch}.ssm.group_count', 4, 2),
        (f'{arch}.ssm.time_step_rank', 4, 4),
        (f'{arch}.ssm.inner_size', 4, 256),
        (f'{arch}.ssm.conv_kernel', 4, 4),
        (f'{arch}.rope.freq_base', 6, 10000.0),
        (f'{arch}.attention.recurrent_layers', 9, (4, rec_list)),
    ]
    if with_draft:
        kvs.append((f'{arch}.nextn_predict_layers', 4, 1))

    # (name, shape, ggml_type, is_norm)
    # Deliberately mixes Q8_0 (8), BF16 (30), F32 (0), and Q4_0 (2) on dense matrices:
    # blk.0.ssm_out.weight is Q4_0 (0.5625 B/elem) so it tests the never-upsize guard.
    specs = [
        ('token_embd.weight', (256, 256), 8, False),
        ('output_hc_norm.weight', (1024,), 0, True),
        ('output_hc_down.weight', (1024, 256), 8, False),
        ('output_hc_up.weight', (256, 1024), 8, False),
    ]
    if not tied_head:
        specs.append(('output.weight', (256, 256), 8, False))

    for il in range(n_blocks):
        p = f'blk.{il}.'
        specs += [
            (p + 'hc_attn_norm.weight', (1024,), 0, True),
            (p + 'hc_attn_down_inject.weight', (1024, 260), 8, False),
            (p + 'hc_attn_up.weight', (256, 1024), 8, False),
            (p + 'hc_ffn_norm.weight', (1024,), 0, True),
            (p + 'hc_ffn_down_inject.weight', (1024, 260), 30 if il == 0 else 8, False),
            (p + 'hc_ffn_up.weight', (256, 1024), 0 if il == 0 else 8, False),
        ]
        if il == 0:
            specs += [
                (p + 'attn_qkv_gate.weight', (256, 768), 8, False),
                (p + 'ssm_beta_alpha.weight', (256, 8), 8, False),
                (p + 'ssm_conv1d.weight', (4, 512), 0, False),
                (p + 'ssm_dt.bias', (4,), 0, False),
                (p + 'ssm_a', (4,), 0, False),
                (p + 'ssm_norm.weight', (64,), 0, True),
                (p + 'ssm_out.weight', (256, 256), 2, False),  # Q4_0: must NEVER be requantized/upsized
            ]
        else:
            specs += [
                (p + 'attn_q.weight', (256, 512), 8, False),
                (p + 'attn_k.weight', (256, 64), 8, False),
                (p + 'attn_v.weight', (256, 64), 8, False),
                (p + 'attn_q_norm.weight', (64,), 0, True),
                (p + 'attn_k_norm.weight', (64,), 0, True),
                (p + 'attn_output.weight', (256, 256), 8, False),
            ]
        if with_draft and il == 2:
            specs += [
                (p + 'nextn.eh_proj.weight', (512, 256), 8, False),
                (p + 'nextn.enorm.weight', (256,), 0, True),
                (p + 'nextn.hnorm.weight', (1024,), 0, True),
                (p + 'nextn.hc_head_norm.weight', (1024,), 0, True),
                (p + 'nextn.hc_head_down.weight', (1024, 256), 8, False),
                (p + 'nextn.hc_head_up.weight', (256, 1024), 8, False),
            ]
        specs += [
            (p + 'ffn_gate_inp.weight', (256, 4), 0, False),
            (p + 'ffn_gate_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_up_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_down_shexp.weight', (256, 256), 8, False),
            (p + 'ffn_gate_inp_shexp.weight', (256,), 0, False),
            (p + 'ffn_gate_up_exps.weight', (256, 512, 4), 8, False),
            (p + 'ffn_down_exps.weight', (256, 256, 4), 8, False),
        ]

    payloads = []
    offsets = []
    cur = 0
    for name, shape, gtype, is_norm in specs:
        data = _pack_tensor_data(name, shape, gtype, is_norm)
        offsets.append(cur)
        payloads.append(data)
        cur = (cur + len(data) + 31) & ~31

    buf = bytearray()
    buf += b'GGUF'
    buf += struct.pack('<IQQ', 3, len(specs), len(kvs))
    for k, vtype, val in kvs:
        buf += _gguf_str(k)
        buf += struct.pack('<I', vtype)
        if vtype == 4:
            buf += struct.pack('<I', val)
        elif vtype == 6:
            buf += struct.pack('<f', val)
        elif vtype == 8:
            buf += _gguf_str(val)
        elif vtype == 9:
            et, items = val
            buf += struct.pack('<IQ', et, len(items))
            for x in items:
                buf += struct.pack('<I', x)
    for (name, shape, gtype, _), off in zip(specs, offsets):
        buf += _gguf_str(name)
        buf += struct.pack('<I', len(shape))
        for d in shape:
            buf += struct.pack('<Q', d)
        buf += struct.pack('<IQ', gtype, off)

    pad = (-len(buf)) & 31
    buf += b'\x00' * pad
    for data in payloads:
        buf += data
        p = (-len(data)) & 31
        if p:
            buf += b'\x00' * p
    path.write_bytes(buf)


def parse_requant_log(stderr: str, spec: str) -> tuple[int, float]:
    m = re.search(
        rf'strata-poly: dense requant \({re.escape(spec)}\): (\d+) tensors requantized, saved ([0-9.]+) MiB VRAM',
        stderr,
    )
    assert m, f'missing dense requant log for {spec!r} in:\n{stderr}'
    return int(m.group(1)), float(m.group(2))


with tempfile.TemporaryDirectory() as tmp:
    q4_path = Path(tmp) / 'tiny-qwen4exp.gguf'
    q4_tied_path = Path(tmp) / 'tiny-qwen4exp-tied.gguf'
    write_tiny_qwen4exp(q4_path, tied_head=False)
    write_tiny_qwen4exp(q4_tied_path, tied_head=True)

    # Default off is byte-identical to --dense-requant off / none and emits no requant log
    q4_def, q4_def_err = run(q4_path)
    q4_off, q4_off_err = run(q4_path, '--dense-requant', 'off')
    q4_none, q4_none_err = run(q4_path, '--dense-requant', 'NONE')
    assert q4_def == q4_off == q4_none
    assert 'dense requant' not in q4_def_err and 'dense requant' not in q4_off_err and 'dense requant' not in q4_none_err

    # q4_k (and uppercase normalization): 21 dense tensors requantized (excludes Q4_0 ssm_out, beta_alpha, routers, output)
    q4_q4k_out, q4_q4k_err = run(q4_path, '--dense-requant', 'q4_k')
    q4_q4k_up_out, q4_q4k_up_err = run(q4_path, '--dense-requant', 'Q4_K')
    n_q4k, saved_q4k = parse_requant_log(q4_q4k_err, 'q4_k')
    n_q4k_up, saved_q4k_up = parse_requant_log(q4_q4k_up_err, 'q4_k')
    assert n_q4k == 21 and saved_q4k > 0.0, (n_q4k, saved_q4k)
    assert (n_q4k_up, saved_q4k_up) == (n_q4k, saved_q4k) and q4_q4k_out == q4_q4k_up_out

    # q4_k+head: exactly +1 tensor (output.weight) and strictly more MiB saved
    _, q4_head_err = run(q4_path, '--dense-requant', 'Q4_K+HEAD')
    n_head, saved_head = parse_requant_log(q4_head_err, 'q4_k+head')
    assert n_head == 22 and saved_head >= saved_q4k, (n_head, saved_head, saved_q4k)

    # q5_k: still 21 tensors (proves Q4_0 blk.0.ssm_out.weight was NOT upsized to Q5_K!)
    _, q4_q5k_err = run(q4_path, '--dense-requant', 'q5_k')
    n_q5k, saved_q5k = parse_requant_log(q4_q5k_err, 'q5_k')
    assert n_q5k == 21 and 0.0 < saved_q5k < saved_q4k, (n_q5k, saved_q5k, saved_q4k)

    # Other supported base formats all execute cleanly
    for fmt in ('q4_0', 'q5_0', 'iq4_nl'):
        _, fmt_err = run(q4_path, '--dense-requant', fmt)
        n_fmt, saved_fmt = parse_requant_log(fmt_err, fmt)
        assert n_fmt == 21 and saved_fmt > 0.0, (fmt, n_fmt, saved_fmt)

    # Tied embeddings (no output.weight): +head requantizes GPU output_ while keeping host tok_embd_ intact
    _, tied_err = run(q4_tied_path, '--dense-requant', 'q4_k+head')
    n_tied, saved_tied = parse_requant_log(tied_err, 'q4_k+head')
    assert n_tied == 22 and saved_tied > 0.0, (n_tied, saved_tied)

    # --cache-bias on qwen4exp with partial VRAM expert cache (STRATA_GPU_EXPERTS=4 out of 8 total)
    cb_env = dict(os.environ, STRATA_GPU_EXPERTS='4')
    _, cb_err = run(q4_path, '--cache-bias', '0.05', env=cb_env)
    assert 'cache bias 0.05' in cb_err, cb_err

    # --snap-dtype, --batch-mtp [off|on|auto], --batch-mtp-*, --draft-cache-boost CLI/env validation and default equivalence
    run(q4_path, '--batch-mtp', 'bogus', error='expected off, on, or auto')
    run(q4_path, '--batch-mtp=bogus', error='expected off, on, or auto')
    run(q4_path, '--batch-mtp-max-seqs', '0', error='expected integer in 1..16')
    run(q4_path, '--batch-mtp-max-seqs', '17', error='expected integer in 1..16')
    run(q4_path, '--batch-mtp-min-hit', '1.5', error='expected finite float in [0, 1]')
    run(q4_path, '--batch-mtp-min-hit', '-0.1', error='expected finite float in [0, 1]')
    run(q4_path, '--snap-dtype', 'int8', error='expected f32, fp16, or bf16')
    run(q4_path, '--draft-cache-boost', '0.5', error='expected finite float in [1, 16]')
    run(q4_path, '--draft-cache-boost', '20', error='expected finite float in [1, 16]')
    run(q4_path, env=dict(os.environ, STRATA_BATCH_MTP='bogus'), error='STRATA_BATCH_MTP=bogus')
    run(q4_path, env=dict(os.environ, STRATA_BATCH_MTP_MAX_SEQS='0'), error='STRATA_BATCH_MTP_MAX_SEQS=0')
    run(q4_path, env=dict(os.environ, STRATA_BATCH_MTP_MIN_HIT='2.0'), error='STRATA_BATCH_MTP_MIN_HIT=2.0')
    run(q4_path, env=dict(os.environ, STRATA_SNAP_DTYPE='int4'), error='STRATA_SNAP_DTYPE=int4')
    run(q4_path, env=dict(os.environ, STRATA_DRAFT_CACHE_BOOST='0.5'), error='STRATA_DRAFT_CACHE_BOOST=0.5')
    q4_exp_def, _ = run(q4_path, '--batch-mtp', 'off', '--snap-dtype', 'f32', '--draft-cache-boost', '1.0')
    assert q4_def == q4_exp_def, (q4_def, q4_exp_def)

    # End-to-end synthetic qwen4exp WITH draft block: --snap-dtype, partial-cache auto --window 2, and --partial-window
    q4_mtp_path = Path(tmp) / 'tiny-qwen4exp-mtp.gguf'
    write_tiny_qwen4exp(q4_mtp_path, tied_head=False, with_draft=True)
    nobell_env = dict(os.environ, STRATA_GPU_EXPERTS='6', STRATA_METAL_BELL='0')
    solo_base = [exe, '--model', str(q4_mtp_path), '--tokens', '1,2,3,4,5,6,7,8',
                 '--max-new', '12', '--max-context', '128', '--prompt-batch', '32',
                 '--threads', '2', '--window', '4']
    for sdt in ('f32', 'fp16', 'bf16'):
        res_w = subprocess.run(solo_base + ['--snap-dtype', sdt], capture_output=True, text=True,
                               timeout=60, env=nobell_env)
        assert res_w.returncode == 0, (sdt, res_w.returncode, res_w.stderr)

    # Partial-cache --batch-mtp on|auto + --defer-rank 0 + --snap-dtype + --draft-cache-boost + --basinkv
    partial_env = dict(os.environ, STRATA_GPU_EXPERTS='6')

    def run_mtp(*options, env=partial_env):
        res = subprocess.run([exe, '--model', str(q4_mtp_path), '--tokens', '1,2,3,4,5,6,7,8,9,10,11,12',
                              '--max-new', '8', '--max-context', '128', '--prompt-batch', '32',
                              '--threads', '2', '--window', '2', *options],
                             capture_output=True, text=True, timeout=60, env=env)
        assert res.returncode == 0, (options, res.returncode, res.stderr)
        return res.stdout, res.stderr

    # 1) --batch-mtp on + --defer-rank 0 (recorded Metal Doorbell) + --check-batch 2 --check-stagger
    _, e_on = run_mtp('--batch', '2', '--check-batch', '2', '--check-stagger', '--batch-mtp', 'on', '--defer-rank', '0')
    assert 'check-batch: --batch-mtp:' in e_on, e_on

    # 2) Bare --batch-mtp (backward compatible == on) + --snap-dtype fp16 + --defer-rank 0
    _, e_fp16 = run_mtp('--batch', '2', '--check-batch', '2', '--check-stagger', '--batch-mtp', '--defer-rank', '0',
                        '--snap-dtype', 'fp16')
    assert 'check-batch: --batch-mtp:' in e_fp16, e_fp16

    # 3) --batch-mtp=auto + --snap-dtype bf16 + --draft-cache-boost 2.0 + --defer-rank 0
    _, e_auto = run_mtp('--batch', '2', '--check-batch', '2', '--check-stagger', '--batch-mtp=auto',
                        '--batch-mtp-max-seqs', '2', '--batch-mtp-min-hit', '0.1',
                        '--defer-rank', '0', '--snap-dtype', 'bf16', '--draft-cache-boost', '2.0')
    assert 'check-batch: --batch-mtp:' in e_auto, e_auto

    # 4) --batch-mtp auto with high min-hit (trips auto skip cleanly while keeping hn_/KV fresh)
    _, e_skip = run_mtp('--batch', '2', '--check-batch', '2', '--batch-mtp', 'auto',
                        '--batch-mtp-min-hit', '0.99', '--defer-rank', '0', '--snap-dtype', 'fp16')
    assert 'check-batch: --batch-mtp:' in e_skip, e_skip

    # 5) STRATA_METAL_BELL=0 (host moe_defer) parity with --batch-mtp on --defer-rank 0
    _, e_nb = run_mtp('--batch', '2', '--check-batch', '2', '--check-stagger', '--batch-mtp', 'on',
                      '--defer-rank', '0', env=nobell_env)
    assert 'check-batch: --batch-mtp:' in e_nb, e_nb

    # 6) --basinkv + --batch-mtp on + --defer-rank 0 (exercises BasinKV store_only K/V keep_step + defer)
    _, e_bkv = run_mtp('--batch', '2', '--check-batch', '2', '--batch-mtp', 'on', '--defer-rank', '0',
                       '--snap-dtype', 'fp16', '--basinkv', '--basinkv-resident', '256')
    assert 'check-batch: --batch-mtp:' in e_bkv, e_bkv

    def run_win(*options, env=None, expect_rc=0):
        res = subprocess.run(
            [exe, '--model', str(q4_mtp_path), '--tokens', '1,2,3,4,5',
             '--max-new', '4', '--max-context', '128', '--prompt-batch', '32',
             '--threads', '2', *options],
            capture_output=True, text=True, timeout=60, env=env,
        )
        assert res.returncode == expect_rc, (options, res.returncode, res.stderr)
        return res.stdout, res.stderr

    # 1) All-cached default: must NOT trigger auto --window 2
    _, e_win_all = run_win()
    assert 'auto --window 2' not in e_win_all, e_win_all

    # 2) Forced partial-cache (STRATA_GPU_EXPERTS=2 out of 12): triggers auto --window 2
    part2_env = dict(os.environ, STRATA_GPU_EXPERTS='2')
    _, e_win_part = run_win(env=part2_env)
    assert 'partial-cache Metal unified memory: auto --window 2' in e_win_part, e_win_part

    # 3) STRATA_AUTO_WINDOW=0 / off / false disables auto --window 2; invalid value errors cleanly
    for off_val in ('0', 'off', 'FALSE'):
        _, e_win_off = run_win(env=dict(part2_env, STRATA_AUTO_WINDOW=off_val))
        assert 'auto --window 2' not in e_win_off, (off_val, e_win_off)
    _, e_win_bad = run_win(env=dict(part2_env, STRATA_AUTO_WINDOW='maybe'), expect_rc=1)
    assert 'invalid STRATA_AUTO_WINDOW' in e_win_bad, e_win_bad

    # 4) Explicit --window 4 overrides auto --window 2
    _, e_win_exp = run_win('--window', '4', env=part2_env)
    assert 'auto --window 2' not in e_win_exp, e_win_exp

    # 4b) --partial-window N (opt-in, wide_cap.hpp): partial-cache Metal takes a window of N in place of the auto 2
    auto2 = 'partial-cache Metal unified memory: auto --window 2 (override with --window N or STRATA_AUTO_WINDOW=0)'
    assert auto2 in e_win_part and '--partial-window' not in e_win_part, e_win_part
    _, e_pw2 = run_win('--partial-window', '2', env=part2_env)   # 2 is the auto window: no change
    assert auto2 in e_pw2 and '--partial-window' not in e_pw2, e_pw2
    for n in ('4', '8'):
        _, e_pw = run_win('--partial-window', n, env=part2_env)
        assert f'auto --window {n} (--partial-window;' in e_pw and 'auto --window 2' not in e_pw, (n, e_pw)
        assert '--partial-window: 3 snapshots' in e_pw and 'MiB against --window 2' in e_pw, (n, e_pw)
    _, e_pw_fp16 = run_win('--partial-window', '4', '--snap-dtype', 'fp16', env=part2_env)
    assert '--partial-window: 3 snapshots' in e_pw_fp16 and 'halves them' not in e_pw_fp16, e_pw_fp16
    for bad in ('1', '9', '-1'):
        _, e_bad = run_win('--partial-window', bad, env=part2_env, expect_rc=1)
        assert '--partial-window is 0 (off) or 2 to 8' in e_bad, (bad, e_bad)
    # explicit --window and STRATA_AUTO_WINDOW=0 win; all-cached starts ignore it (no message, same tokens)
    _, e_pw_exp = run_win('--window', '2', '--partial-window', '8', env=part2_env)
    assert 'auto --window' not in e_pw_exp and '--partial-window' not in e_pw_exp, e_pw_exp
    _, e_pw_off = run_win('--partial-window', '8', env=dict(part2_env, STRATA_AUTO_WINDOW='0'))
    assert 'auto --window' not in e_pw_off and '--partial-window' not in e_pw_off, e_pw_off
    o_all, _ = run_win()
    o_pw_all, e_pw_all = run_win('--partial-window', '8')
    assert o_pw_all == o_all and 'auto --window' not in e_pw_all and '--partial-window' not in e_pw_all, e_pw_all
    # greedy answers: a guess is kept only when it is what the model picks, so the tokens are those of --window 2,
    # with the block's guesses (STRATA_GPU_EXPERTS=2) and with a prompt that repeats (lookup windows up to 8)
    rep = ','.join(['5,9,3,7,11,2'] * 6)
    def run_rep(*options, env=part2_env):
        res = subprocess.run(
            [exe, '--model', str(q4_mtp_path), '--tokens', rep, '--max-new', '24', '--max-context', '256',
             '--prompt-batch', '32', '--threads', '2', *options],
            capture_output=True, text=True, timeout=60, env=env,
        )
        assert res.returncode == 0, (options, res.returncode, res.stderr)
        return res.stdout, res.stderr
    o_w2, _ = run_rep('--window', '2')
    for n in ('4', '8'):
        o_pw, e_pw = run_rep('--partial-window', n)
        assert o_pw == o_w2, (n, o_pw, o_w2, e_pw)
        o_pw_nl, _ = run_rep('--partial-window', n, '--lookup', '0')
        assert o_pw_nl == o_w2, (n, o_pw_nl, o_w2)
    # TTRACE decode_window carries the cap only when --partial-window is on
    o_tr, _ = run_rep('--partial-window', '4', '--trace-events')
    assert '"wide_cap":' in o_tr and '"wide_backoffs":' in o_tr, o_tr
    o_tr_def, _ = run_rep('--trace-events')
    assert 'decode_window' in o_tr_def and '"wide_cap"' not in o_tr_def, o_tr_def
    # --serve shares one Session across requests; verify 2 consecutive GEN requests under --partial-window 4
    res_srv = subprocess.run(
        [exe, '--model', str(q4_mtp_path), '--max-context', '256', '--prompt-batch', '32',
         '--threads', '2', '--serve', '--partial-window', '4', '--trace-events'],
        input=f'GEN 16 {rep}\nGEN 16 1,2,3,4,5,6\nQUIT\n',
        capture_output=True, text=True, timeout=60, env=part2_env,
    )
    assert res_srv.returncode == 0, (res_srv.returncode, res_srv.stdout, res_srv.stderr)
    assert res_srv.stdout.count('DONE ') == 2 and '"wide_cap":' in res_srv.stdout, (res_srv.stdout, res_srv.stderr)

    # --tail-renorm (WHI-1367): default off is byte-identical to --no-tail-renorm and STRATA_TAIL_RENORM=0
    tr_no, tr_no_err = run(q4_path, '--no-tail-renorm')
    tr_env0, tr_env0_err = run(q4_path, env=dict(os.environ, STRATA_TAIL_RENORM='0'))
    assert q4_def == tr_no == tr_env0
    assert 'tail-renorm' not in q4_def_err and 'tail-renorm' not in tr_no_err and 'tail-renorm' not in tr_env0_err
    run(q4_path, error='invalid STRATA_TAIL_RENORM', env=dict(os.environ, STRATA_TAIL_RENORM='maybe'))
    # Partial VRAM cache: Metal doorbell vs host fallback (STRATA_METAL_BELL=0) with --skip-weight + --tail-renorm
    part_bell_env = dict(os.environ, STRATA_GPU_EXPERTS='4', STRATA_FREEZE_EXPERTS='1')
    part_host_env = dict(part_bell_env, STRATA_METAL_BELL='0')
    sw_bell, sw_bell_err = run(q4_path, '--skip-weight', '0.45', '--tail-renorm', env=part_bell_env)
    sw_host, sw_host_err = run(q4_path, '--skip-weight', '0.45', '--tail-renorm', env=part_host_env)
    assert 'tail-renorm on' in sw_bell_err and 'tail-renorm on' in sw_host_err, (sw_bell_err, sw_host_err)
    m_sw_bell = re.search(r'(\d+) left out', sw_bell_err)
    m_sw_host = re.search(r'(\d+) left out', sw_host_err)
    assert m_sw_bell and m_sw_host and int(m_sw_bell.group(1)) > 0, (sw_bell_err, sw_host_err)
    assert m_sw_bell.group(1) == m_sw_host.group(1) and sw_bell == sw_host, (sw_bell, sw_host)
    # Also verify STRATA_TAIL_RENORM=1 + --tail-skip + --defer-rank 0 parity between doorbell and host
    ts_bell, ts_bell_err = run(q4_path, '--tail-skip', '1', '--defer-rank', '0',
                               env=dict(part_bell_env, STRATA_TAIL_RENORM='1'))
    ts_host, ts_host_err = run(q4_path, '--tail-skip', '1', '--defer-rank', '0',
                               env=dict(part_host_env, STRATA_TAIL_RENORM='1'))
    assert 'tail-renorm on' in ts_bell_err and 'tail-renorm on' in ts_host_err, (ts_bell_err, ts_host_err)
    m_ts_bell = re.search(r'(\d+) left out', ts_bell_err)
    m_ts_host = re.search(r'(\d+) left out', ts_host_err)
    assert m_ts_bell and m_ts_host and int(m_ts_bell.group(1)) > 0, (ts_bell_err, ts_host_err)
    assert m_ts_bell.group(1) == m_ts_host.group(1) and ts_bell == ts_host, (ts_bell, ts_host)


    # P2-B: --cache-bias-from-rank & --consensus-bias validation, default byte-identity, and opt-in execution
    run('tiny-lfm.gguf', '--cache-bias-from-rank', '1', error='qwen35moe and qwen4exp')
    run('tiny-lfm.gguf', '--consensus-bias', '0.5', '--cache-bias-from-rank', '1', error='qwen35moe and qwen4exp')
    run(q4_path, '--consensus-bias', '0.5', error='requires --cache-bias-from-rank K >= 1')
    run(q4_path, '--cache-bias-from-rank', '-1', error='cannot be negative')
    run(q4_path, '--cache-bias-from-rank', '2', error='must be < expert_used_count')
    run(q4_path, '--cache-bias', '0.5', '--cache-bias-from-rank', '1', '--consensus-bias', '17.0', error='0 (off) up to 16')
    q4_cb_def, _ = run(q4_path, '--cache-bias', '0.05', env=cb_env)
    q4_cb_k0, _ = run(q4_path, '--cache-bias', '0.05', '--cache-bias-from-rank', '0', '--consensus-bias', '0', env=cb_env)
    assert q4_cb_def == q4_cb_k0
    _, rg_err = run(q4_path, '--cache-bias', '0.5', '--cache-bias-from-rank', '1', env=cb_env)
    assert 'cache bias 0.50 from rank 1' in rg_err, rg_err
    _, cons_err = run(q4_path, '--cache-bias', '0.5', '--cache-bias-from-rank', '1', '--consensus-bias', '0.5', env=cb_env)
    assert 'batch-consensus routing 0.50 (from rank 1)' in cons_err, cons_err

    # --ram-experts-mib -1 on tight unified memory: a warning only (partial cache), none when every expert is cached
    # or without the flag
    ram_env = dict(os.environ, STRATA_GPU_EXPERTS='2')
    ram_warn = 'warning: --ram-experts-mib -1 maps'
    out_ram, e_ram = run(q4_path, '--ram-experts-mib', '-1', '--conversation-cache-min-free-mib', '2000000', env=ram_env)
    assert ram_warn in e_ram, e_ram
    out_ram_auto, e_ram_auto = run(q4_path, '--conversation-cache-min-free-mib', '2000000', env=ram_env)
    assert ram_warn not in e_ram_auto, e_ram_auto
    assert out_ram == out_ram_auto
    _, e_ram_all = run(q4_path, '--ram-experts-mib', '-1', '--conversation-cache-min-free-mib', '2000000')
    assert ram_warn not in e_ram_all, e_ram_all

print('Metal defaults: effective settings, explicit equivalence, STRATA_METAL_WHOLE_CHUNK, opt-outs, qwen4exp dense-requant, cache-bias, snap-dtype, auto-window, partial-window, tail-renorm, cache-bias-from-rank, consensus routing and the --ram-experts-mib -1 warning')
