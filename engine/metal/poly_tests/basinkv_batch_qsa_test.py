"""End-to-end Metal test for BasinKV multi-sequence (--batch) and Qwen4 --basinkv-qsa / summary-index skip.

Builds a synthetic 4-trunk + 1-MTP qwen4exp GGUF: trunk attention layers blk.1 and blk.3 carry QSA indexer weights
(compress_ratio 4), the MTP draft blk.4 has compress_ratio 4 in its metadata but no indexer tensors, so it must stay
out of QSA. Prompts are longer than --basinkv-resident 256 so the sparse path runs. Paged pools are not covered here.
"""
import os
from pathlib import Path
import math
import queue
import struct
import subprocess
import sys
import tempfile
import threading

exe, build_dir = sys.argv[1:3]
build_dir = Path(build_dir)


def _gguf_str(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def _pack_tensor_data(name, shape, gtype, norm=False):
    n = 1
    for d in shape:
        n *= d
    if norm:
        vals = [1.0] * n
    else:
        bias = float(sum(ord(c) for c in name) % 97) * 0.13
        vals = [0.04 * math.sin(float(i) * 0.079 + bias) for i in range(n)]
    if gtype == 0:  # F32
        return struct.pack(f'<{n}f', *vals)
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
    raise ValueError(f'unsupported synthetic type {gtype}')


def write_tiny_qwen4exp_qsa(path: Path, idx_block: int = 4) -> None:
    """Write a 4-trunk (2 GDN + 2 QSA attn) + 1-MTP synthetic qwen4exp GGUF.

    blk.0: GDN
    blk.1: Full Attn + QSA indexer (compress_ratio=idx_block)
    blk.2: GDN
    blk.3: Full Attn + QSA indexer (compress_ratio=idx_block)
    blk.4: MTP draft Full Attn (compress_ratio=4 in metadata, NO indexer tensors on purpose!)
    """
    arch = 'qwen4exp'
    n_blocks = 5
    rec_list = [1, 0, 1, 0, 0]
    compress_ratios = [0, idx_block, 0, idx_block, 4]
    idx_top_k = max(16, idx_block * 4)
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
        (f'{arch}.attention.head_count_kv', 4, 2),
        (f'{arch}.attention.key_length', 4, 64),
        (f'{arch}.attention.value_length', 4, 64),
        (f'{arch}.attention.indexer.head_count', 4, 2),
        (f'{arch}.attention.indexer.key_length', 4, 64),
        (f'{arch}.attention.indexer.top_k', 4, idx_top_k),
        (f'{arch}.ssm.state_size', 4, 64),
        (f'{arch}.ssm.group_count', 4, 2),
        (f'{arch}.ssm.time_step_rank', 4, 4),
        (f'{arch}.ssm.inner_size', 4, 256),
        (f'{arch}.ssm.conv_kernel', 4, 4),
        (f'{arch}.rope.freq_base', 6, 10000.0),
        (f'{arch}.attention.recurrent_layers', 9, (4, rec_list)),
        (f'{arch}.attention.compress_ratios', 9, (4, compress_ratios)),
        (f'{arch}.nextn_predict_layers', 4, 1),
    ]

    specs = [
        ('token_embd.weight', (256, 256), 8, False),
        ('output_hc_norm.weight', (1024,), 0, True),
        ('output_hc_down.weight', (1024, 256), 8, False),
        ('output_hc_up.weight', (256, 1024), 8, False),
        ('output.weight', (256, 256), 8, False),
    ]

    for il in range(n_blocks):
        p = f'blk.{il}.'
        specs += [
            (p + 'hc_attn_norm.weight', (1024,), 0, True),
            (p + 'hc_attn_down_inject.weight', (1024, 260), 8, False),
            (p + 'hc_attn_up.weight', (256, 1024), 8, False),
            (p + 'hc_ffn_norm.weight', (1024,), 0, True),
            (p + 'hc_ffn_down_inject.weight', (1024, 260), 8, False),
            (p + 'hc_ffn_up.weight', (256, 1024), 8, False),
        ]
        if rec_list[il]:
            specs += [
                (p + 'attn_qkv_gate.weight', (256, 768), 8, False),
                (p + 'ssm_beta_alpha.weight', (256, 8), 8, False),
                (p + 'ssm_conv1d.weight', (4, 512), 0, False),
                (p + 'ssm_dt.bias', (4,), 0, False),
                (p + 'ssm_a', (4,), 0, False),
                (p + 'ssm_norm.weight', (64,), 0, True),
                (p + 'ssm_out.weight', (256, 256), 8, False),
            ]
        else:
            specs += [
                (p + 'attn_q.weight', (256, 512), 8, False),
                (p + 'attn_k.weight', (256, 128), 8, False),
                (p + 'attn_v.weight', (256, 128), 8, False),
                (p + 'attn_q_norm.weight', (64,), 0, True),
                (p + 'attn_k_norm.weight', (64,), 0, True),
                (p + 'attn_output.weight', (256, 256), 8, False),
            ]
            # Trunk QSA layers (blk.1, blk.3) have indexer weights; MTP blk.4 deliberately omits them.
            if il < 4:
                specs += [
                    (p + 'indexer.q_proj.weight', (256, 128), 8, False),
                    (p + 'indexer.k_proj.weight', (256, 64), 8, False),
                    (p + 'indexer.q_norm.weight', (64,), 0, True),
                    (p + 'indexer.k_norm.weight', (64,), 0, True),
                ]
        if il == 4:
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

    payloads, offsets = [], []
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


def fmt_ids(ids):
    return ','.join(str(x) for x in ids)


def run_cli(model, tokens, *options, max_new=12, expect_err=None):
    cmd = [
        exe, '--model', str(model), '--tokens', fmt_ids(tokens),
        '--max-new', str(max_new), '--max-context', '512', '--prompt-batch', '64',
        '--threads', '2', '--vram-reserve-mib', '0', *options,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if expect_err is not None:
        assert res.returncode != 0 and expect_err in res.stderr, (
            f'expected error {expect_err!r}, got rc={res.returncode}\nstderr:\n{res.stderr}')
    else:
        assert res.returncode == 0, f'rc={res.returncode}\ncmd={cmd}\nstderr:\n{res.stderr}'
    return res.stdout, res.stderr


def serve(model, options, commands, n_bgen=0):
    """Runs one --serve session over `commands`; with `n_bgen`, waits for that many batched requests to finish
    before QUIT. Returns (stdout lines without SESSION progress, stderr)."""
    env = dict(os.environ, STRATA_FREEZE_EXPERTS='1')
    cmd = [
        exe, '--model', str(model), '--serve',
        '--max-context', '512', '--prompt-batch', '64', '--threads', '2', '--vram-reserve-mib', '0',
        '--conversation-cache-mib', '0', '--conversation-cache-min-free-mib', '0', *options,
    ]
    log = tempfile.TemporaryFile(mode='w+')
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                            env=env)
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    out = []
    try:
        proc.stdin.write(commands)
        proc.stdin.flush()
        done = 0
        while done < n_bgen:
            line = lines.get(timeout=90)
            assert line is not None, f'engine ended early; saw {out}'
            out.append(line)
            assert not line.startswith('ERR') and not line.startswith('SERR'), f'unexpected error: {line}\n{out}'
            if line.startswith('BDONE ') or (line.startswith('BADM ') and line.split()[2] == '0'):
                done += 1
        proc.stdin.write('QUIT\n')
        proc.stdin.flush()
        assert proc.wait(timeout=60) == 0, f'rc={proc.returncode}'
        while True:
            line = lines.get(timeout=30)
            if line is None:
                break
            out.append(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.seek(0)
        err = log.read()
        log.close()
    return [l for l in out if not l.startswith('SESSION ')], err


def batch_tokens(lines):
    """Tokens per slot of the BGEN requests in `lines` (first token is the T line before BADM, the rest BT)."""
    toks, pending = {}, []
    for l in lines:
        assert not l.startswith('ERR') and not l.startswith('SERR'), f'unexpected error: {l}\n{lines}'
        if l.startswith('T '):
            pending.append(int(l.split()[1]))
        elif l.startswith('BADM '):
            toks[int(l.split()[1])] = [pending.pop(0)]
        elif l.startswith('BT '):
            _, s, t = l.split()[:3]
            toks[int(s)].append(int(t))
    return toks


def assert_check_batch(err, n_new):
    for j in (1, 2):
        assert f'check-batch: sequence {j}: the first' in err, err
    bad = [l for l in err.splitlines() if l.startswith('check-batch: sequence') and
           l.split('the first ')[1].split(' of ')[0] != l.split(' of ')[1].split()[0]]
    assert not bad, f'batched sequences differ from their solo runs: {bad}\n{err}'


with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    q4 = tmp_dir / 'tiny-qwen4exp-qsa.gguf'
    write_tiny_qwen4exp_qsa(q4)
    q35 = build_dir / 'tiny-qwen35moe.gguf'
    assert q35.exists(), f'missing fixture {q35}'

    LONG = [((i * 19 + 7) % 240) + 1 for i in range(300)]       # > 256 resident tokens
    SYS = [((i * 37 + 11) % 240) + 1 for i in range(282)]       # > 256 and not a multiple of 4
    SUF_A = [((i * 13 + 3) % 240) + 1 for i in range(20)]
    SUF_B = [((i * 17 + 5) % 240) + 1 for i in range(20)]
    RES = ('--basinkv-resident', '256')
    Q8_SPHERE = ('--basinkv-hot-quant', 'q8_0', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')

    # 1) Opt-in validation
    run_cli(q4, [1, 2, 3, 4], '--no-draft', '--basinkv-qsa', expect_err='--basinkv-qsa requires --basinkv')
    run_cli(q35, [1, 2, 3, 4], '--no-draft', '--basinkv', *RES, '--basinkv-qsa',
            expect_err='--basinkv-qsa is supported only for Qwen4 (qwen4exp) models')

    # 1b) A QSA index block that does not divide BasinKV's 16-token block is refused at load (with --basinkv-qsa
    #     only); the same models still load without it
    for bad_block in (6, 24):
        bad = tmp_dir / f'tiny-qwen4exp-qsa-{bad_block}.gguf'
        write_tiny_qwen4exp_qsa(bad, idx_block=bad_block)
        run_cli(bad, LONG, '--no-draft', '--basinkv', '--basinkv-qsa', *RES,
                expect_err=f'idx_block {bad_block}, layer 1) does not divide the BasinKV block size 16')
        run_cli(bad, LONG, '--no-draft', '--basinkv', *RES)

    # 2) --basinkv alone does not turn QSA on
    _, err = run_cli(q4, LONG, '--no-draft', '--basinkv', *RES)
    assert 'BasinKV-QSA' not in err, err

    # 3) Single sequence, long context: QSA is deterministic and the MTP draft (no indexer) does not change the answer
    out_nd, err = run_cli(q4, LONG, '--no-draft', '--basinkv', '--basinkv-qsa', *RES)
    assert 'Qwen4 BasinKV-QSA: trunk indexer resident' in err and '2 attn layers' in err, err
    out_nd2, _ = run_cli(q4, LONG, '--no-draft', '--basinkv', '--basinkv-qsa', *RES)
    assert out_nd == out_nd2, 'BasinKV-QSA must be deterministic'
    out_mtp, err = run_cli(q4, LONG, '--window', '2', '--basinkv', '--basinkv-qsa', *RES)
    assert '3 attn layers' in err, err
    assert out_mtp == out_nd, f'MTP draft changed the QSA answer:\n{out_mtp!r}\n!=\n{out_nd!r}'
    out_q8, _ = run_cli(q4, LONG, '--no-draft', '--basinkv', '--basinkv-qsa', *RES, *Q8_SPHERE)
    out_q8m, _ = run_cli(q4, LONG, '--window', '2', '--basinkv', '--basinkv-qsa', *RES, *Q8_SPHERE)
    assert out_q8 == out_q8m, 'MTP draft changed the QSA answer with the Q8_0 hot slab'

    # 4) --batch 2: every batched sequence gives its solo answer (staggered prompt lengths)
    for model, opts in (
        (q35, ('--no-draft', '--basinkv', *RES)),
        (q35, ('--no-draft', '--basinkv', *RES, *Q8_SPHERE)),
        (q4, ('--no-draft', '--basinkv', *RES)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES, *Q8_SPHERE)),
        (q4, ('--window', '2', '--batch-mtp', 'on', '--basinkv', '--basinkv-qsa', *RES, '--basinkv-hot-quant', 'q8_0')),
    ):
        _, err = run_cli(model, LONG, '--batch', '2', '--check-batch', '2', '--check-stagger', *opts)
        assert_check_batch(err, 12)

    # 4b) --batch-mtp with BasinKV graph capture and eager (--no-graphs) at 16-token block and resident boundaries
    #     (plen % 16 == 15): anchor selection must isolate the sparse working set from the speculative guess row
    #     (including rotated blocks) so graph capture and eager emit identical tokens and match their solo runs.
    for plen, max_new, extra in (
        (303, 12, ('--basinkv-kv-quant', 'int8')),
        (287, 30, ('--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4', '--basinkv-cap', '2')),
        (287, 30, ('--basinkv-kv-quant', 'wht_int4', '--basinkv-cap', '2')),
        (255, 20, ('--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4', '--basinkv-hot-quant', 'q8_0',
                   '--basinkv-cap', '2')),
        (287, 20, ('--basinkv-qsa', '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4',
                   '--basinkv-hot-quant', 'q8_0', '--basinkv-cap', '2')),
    ):
        p0 = [((i * 19 + 7) % 240) + 1 for i in range(plen)]
        p1 = [((i * 17 + 3) % 240) + 1 for i in range(plen)]
        mtp_opts = ('--window', '2', '--batch-mtp', 'on', '--defer-rank', '0', '--basinkv', *RES, *extra)
        for g_opt in ((), ('--no-graphs',)):
            _, err = run_cli(q4, p0, '--batch', '2', '--check-batch', '2', '--check-stagger', *mtp_opts, *g_opt,
                             max_new=max_new)
            assert_check_batch(err, max_new)
        cmds = f'BGEN 0 {max_new} temperature=0 {fmt_ids(p0)}\nBGEN 1 {max_new} temperature=0 {fmt_ids(p1)}\n'
        g_toks = batch_tokens(serve(q4, ('--batch', '2', *mtp_opts), cmds, 2)[0])
        ng_toks = batch_tokens(serve(q4, ('--batch', '2', *mtp_opts, '--no-graphs'), cmds, 2)[0])
        assert len(g_toks.get(0, [])) == max_new and len(g_toks.get(1, [])) == max_new, (plen, g_toks)
        assert g_toks == ng_toks, (
            f'BasinKV batch-MTP graph vs --no-graphs mismatch (plen={plen}, {extra}):\n'
            f'graphs:    {g_toks}\nno-graphs: {ng_toks}')

    # 5) Served batch (BGEN prefill in the scratch sequence, then copy_seq into the slot): two concurrent long
    #    requests give exactly their solo answers
    for model, opts in (
        (q35, ('--no-draft', '--basinkv', *RES)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES)),
        (q4, ('--no-draft', '--basinkv', '--basinkv-qsa', *RES, *Q8_SPHERE)),
    ):
        pa, pb = SYS + SUF_A, SYS + SUF_B
        solo_a = batch_tokens(serve(model, ('--batch', '2', *opts), f'BGEN 0 12 temperature=0 {fmt_ids(pa)}\n', 1)[0])[0]
        solo_b = batch_tokens(serve(model, ('--batch', '2', *opts), f'BGEN 1 12 temperature=0 {fmt_ids(pb)}\n', 1)[0])[1]
        both = batch_tokens(serve(model, ('--batch', '2', *opts),
                                  f'BGEN 0 12 temperature=0 {fmt_ids(pa)}\nBGEN 1 12 temperature=0 {fmt_ids(pb)}\n', 2)[0])
        assert len(solo_a) == 12 and len(solo_b) == 12, (solo_a, solo_b)
        assert both.get(0) == solo_a and both.get(1) == solo_b, (
            f'concurrent BasinKV batch differs from solo ({model.name} {opts}):\n{both}\n{solo_a}\n{solo_b}')

    # 6) Session SAVE / RESTORE with QSA (290 % 4 == 2 leaves a partial indexer block), and no restore across modes
    qsa = ('--no-draft', '--basinkv', '--basinkv-qsa', *RES, '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    noqsa = ('--no-draft', '--basinkv', *RES, '--basinkv-index', 'sphere', '--basinkv-kv-quant', 'wht_int4')
    p290 = LONG[:290]
    sq, sn = tmp_dir / 'qsa.bin', tmp_dir / 'noqsa.bin'
    out, _ = serve(q4, qsa, f'GEN 1 temperature=0 {fmt_ids(p290)}\nSAVE {sq}\n')
    t0 = [int(l.split()[1]) for l in out if l.startswith('T ')]
    assert len(t0) == 1 and any(l.startswith('SAVED 290 ') for l in out), out
    cont = p290 + t0 + SUF_A[:16]
    out, _ = serve(q4, qsa, f'GEN 1 temperature=0 {fmt_ids(p290)}\nGEN 10 temperature=0 {fmt_ids(cont)}\n')
    want = [l for l in out if l.startswith('T ')][1:]
    out, _ = serve(q4, qsa, f'RESTORE {sq}\nGEN 10 temperature=0 {fmt_ids(cont)}\n')
    assert any(l.startswith('RESTORED 290 ') for l in out) and 'RESUME 290' in out, out
    got = [l for l in out if l.startswith('T ')]
    assert len(want) == 10 and got == want, f'QSA session restore mismatch: {got} != {want}'
    out, _ = serve(q4, noqsa, f'RESTORE {sq}\n')
    assert any(l.startswith('SERR ') for l in out), f'a QSA session must not restore without QSA: {out}'
    out, _ = serve(q4, noqsa, f'GEN 1 temperature=0 {fmt_ids(p290)}\nSAVE {sn}\n')
    assert any(l.startswith('SAVED 290 ') for l in out), out
    out, _ = serve(q4, qsa, f'RESTORE {sn}\n')
    assert any(l.startswith('SERR ') for l in out), f'a non-QSA session must not restore with QSA: {out}'

print('basinkv_batch_qsa_test: ALL PASSED')
