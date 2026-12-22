"""Mac poly controls and GGUF-derived memory estimates; no GPU/network/model payloads."""
import argparse
import json
import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import metal_poly_setup as P
from tools import test_setup_mac as H

M = H.M


def args(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--family')
    P.add_arguments(parser)
    return parser.parse_args(argv)


def inkling_header(arch='inkling2_loop', *, key_length=128, value_length=None, relative_length=16, heads=None):
    vlen = key_length if value_length is None else value_length
    pattern24 = [i % 6 != 5 for i in range(24)]
    if arch == 'inkling2':
        # Unsloth top-level inkling2: block_count=48 visits, expanded pattern of 48 entries
        pattern = pattern24[:6] + pattern24[6:18] * 3 + pattern24[18:]
        meta = {
            'general.architecture': 'inkling2',
            'inkling2.block_count': 48,
            'inkling2.attention.head_count_kv': [8] * 48 if heads is None else heads,
            'inkling2.attention.key_length': key_length,
            'inkling2.attention.value_length': vlen,
            'inkling2.attention.sliding_window': 1024,
            'inkling2.attention.sliding_window_pattern': pattern,
            'inkling2.loop.core_start': 6,
            'inkling2.loop.core_end': 18,
            'inkling2.num_loops': 3,
        }
        if relative_length is not None:
            meta['inkling2.attention.relative_length'] = relative_length
    else:
        meta = {
            'general.architecture': 'inkling2_loop',
            'inkling2_loop.block_count': 24,
            'inkling2_loop.attention.head_count_kv': [8] * 24 if heads is None else heads,
            'inkling2_loop.attention.key_length': key_length,
            'inkling2_loop.attention.value_length': vlen,
            'inkling2_loop.attention.sliding_window': 1024,
            'inkling2_loop.attention.sliding_window_pattern': pattern24,
            'inkling2_loop.loop.start': 6,
            'inkling2_loop.loop.end': 18,
            'inkling2_loop.loop.count': 3,
        }
        if relative_length is not None:
            meta['inkling2_loop.attention.relative_length'] = relative_length
    return SimpleNamespace(metadata=meta, tensors=[])


def header(draft=True):
    meta = {'general.architecture': 'qwen35moe', 'qwen35moe.block_count': 41 if draft else 40,
            'qwen35moe.nextn_predict_layers': int(draft), 'qwen35moe.attention.head_count_kv': 2,
            'qwen35moe.attention.key_length': 256, 'qwen35moe.attention.value_length': 256, 'qwen35moe.ssm.state_size': 128,
            'qwen35moe.ssm.group_count': 16, 'qwen35moe.ssm.time_step_rank': 32,
            'qwen35moe.ssm.inner_size': 4096}
    names = [f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv.weight'
             for i in range(41 if draft else 40)]
    if draft:
        names.append('blk.40.nextn.eh_proj.weight')
    return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])


class Options(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)               # the installer runs below call test_setup_mac's tests directly, without their setUp

    def test_defaults_enable_optimization_and_balanced_memory(self):
        a = args('--family', 'tiel')
        self.assertFalse(P.requested(a))
        command = ['--model', 'existing.gguf']
        P.apply_options(command, a, {})
        self.assertEqual(command, ['--model', 'existing.gguf', '--metal-optimize', '--metal-memory', 'balanced'])

    def test_explicit_flags_and_scoped_preservation(self):
        old = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0', '--custom', 'x']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'][:-2])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-memory', 'legacy', '--poly-kv', 'fp16'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize'), {})
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced'])

    def test_saved_opt_outs_and_explicit_overrides(self):
        old = {'args': ['--no-metal-optimize', '--metal-memory', 'legacy', '--kv', 'fp16']}
        command = []
        P.apply_options(command, args('--family', 'tiel'), old)
        self.assertEqual(command, old['args'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--metal-optimize', '--metal-memory', 'balanced',
                                      '--poly-kv', 'q8_0'), old)
        self.assertEqual(command, ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'q8_0'])
        command = []
        P.apply_options(command, args('--family', 'tiel', '--no-metal-optimize'), {'args': ['--metal-optimize']})
        self.assertEqual(command, ['--no-metal-optimize', '--metal-memory', 'balanced'])
        for argv, enabled in ((['--metal-optimize', '--no-metal-optimize'], False),
                              (['--no-metal-optimize', '--metal-optimize'], True)):
            self.assertEqual(args('--family', 'tiel', *argv).metal_optimize, enabled)
            command = []
            P.apply_options(command, args('--family', 'tiel'), {'args': argv})
            self.assertEqual(command[0], '--metal-optimize' if enabled else '--no-metal-optimize')

    def test_non_poly_and_unsupported_q8_rejected_before_setup(self):
        for argv in (['--family', 'qwen', '--metal-optimize'],
                     ['--family', 'qwen', '--no-metal-optimize'],
                     ['--family', 'lfm25', '--poly-kv', 'q8_0'],
                     ['--metal-memory', 'balanced']):
            with self.subTest(argv=argv), mock.patch.object(M.S, 'data_folder', side_effect=AssertionError('side effect')):
                with self.assertRaises(SystemExit) as ex:
                    M.main(argv)
                self.assertEqual(ex.exception.code, 2)
        for family in P.Q8_FAMILIES:
            P.validate(args('--family', family, '--poly-kv', 'q8_0'), M.MAC_POLY_FAMILIES)
        P.validate(args('--family', 'lfm25', '--poly-kv', 'fp16'), M.MAC_POLY_FAMILIES)

    def test_broken_existing_config_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'cfg.json'
            self.assertEqual(P.read_config(p), {})
            p.write_text('[]')
            self.assertEqual(P.read_config(p), {})
            p.write_text(json.dumps({'args': ['--metal-optimize']}))
            self.assertEqual(P.read_config(p)['args'], ['--metal-optimize'])

    def test_actual_setup_defaults_and_estimate_policy(self):
        captured = []
        original_apply = P.apply_options
        def apply(command, a, old, **kw):
            original_apply(command, a, {}, **kw)
            captured.append(command.copy())
        with mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)), \
                mock.patch.object(P, 'estimate', wraps=P.estimate) as estimate:
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIsNone(P.flag_value(command, '--kv'))
        self.assertTrue(estimate.call_args_list)
        for call in estimate.call_args_list:
            self.assertEqual(call.kwargs['memory'], 'balanced')
            self.assertEqual(call.kwargs['kv'], 'auto')

    def test_actual_setup_forwards_options(self):
        # Reuse the no-download installer harness over every poly family, with legal options.
        original = M.main
        captured = []
        def run(argv):
            family = argv[argv.index('--family') + 1]
            kv = 'q8_0' if family in P.Q8_FAMILIES else 'fp16'
            extra = ['--metal-optimize', '--metal-memory', 'balanced', '--poly-kv', kv]
            return original(argv + extra)
        original_apply = P.apply_options
        def apply(command, a, old, **kw):
            original_apply(command, a, old, **kw)
            captured.append(command.copy())
        with mock.patch.object(M, 'main', side_effect=run), mock.patch.object(P, 'apply_options', side_effect=apply), \
                mock.patch.object(P, 'read_headers', return_value=([header()], None)):
            H.SmallerModelSetup('test_existing_files_keep_shared_server_features').test_existing_files_keep_shared_server_features()
        self.assertTrue(captured)
        for command in captured:
            self.assertIn('--metal-optimize', command)
            self.assertEqual(P.flag_value(command, '--metal-memory'), 'balanced')
            self.assertIn(P.flag_value(command, '--kv'), ('fp16', 'q8_0'))
        self.assertTrue(any(P.flag_value(command, '--kv') == 'q8_0' for command in captured))

    def test_inkling_kv_attn_requant_and_prompt_flag_validation(self):
        # Inkling accepts q8_0, q4_0, and --attn-requant
        for argv in (['--family', 'inkling', '--poly-kv', 'q8_0'],
                     ['--family', 'inkling', '--poly-kv', 'q4_0'],
                     ['--family', 'qwen4', '--poly-kv', 'q8_0'],
                     ['--family', 'inkling', '--attn-requant', 'q5_k'],
                     ['--family', 'inkling', '--attn-requant', 'off'],
                     ['--family', 'inkling', '--prompt-cache', '0'],
                     ['--family', 'inkling', '--prompt-batch', '512'],
                     ['--family', 'inkling', '--prompt-batch', '4096'],
                     ['--family', 'tiel', '--prompt-cache', '2'],
                     ['--family', 'tiel', '--prompt-batch', '256']):
            with self.subTest(ok=argv):
                a = args(*argv)
                self.assertTrue(P.requested(a))
                P.validate(a, M.MAC_POLY_FAMILIES)
        # Rejected combinations
        for argv in (['--family', 'lfm25', '--poly-kv', 'q4_0'],
                     ['--family', 'tiel', '--poly-kv', 'q4_0'],
                     ['--family', 'qwen4', '--poly-kv', 'q4_0'],
                     ['--family', 'tiel', '--attn-requant', 'q5_k'],
                     ['--family', 'lfm25', '--attn-requant', 'off'],
                     ['--family', 'inkling', '--prompt-cache', '-1'],
                     ['--family', 'inkling', '--prompt-batch', '0'],
                     ['--family', 'inkling', '--prompt-batch', '-16'],
                     ['--family', 'inkling', '--prompt-batch', '4097'],
                     ['--family', 'qwen', '--attn-requant', 'q5_k'],
                     ['--family', 'qwen', '--prompt-cache', '1'],
                     ['--family', 'qwen', '--prompt-batch', '512']):
            with self.subTest(bad=argv):
                with self.assertRaises(ValueError):
                    P.validate(args(*argv), M.MAC_POLY_FAMILIES)

    def test_small_mac_inkling_defaults_opt_outs_and_big_mac_unchanged(self):
        # <= 20 GB Mac gets Inkling memory-saving defaults
        for ram_gb in (16, 18, 20):
            self.assertTrue(P.is_small_mac_inkling('inkling', ram_gb))
            command = []
            P.apply_options(command, args('--family', 'inkling'), {}, family='inkling', ram_gb=ram_gb)
            self.assertEqual(command, [
                '--metal-optimize', '--metal-memory', 'balanced',
                '--kv', 'q8_0', '--attn-requant', 'q5_k', '--prompt-cache', '1', '--prompt-batch', '512',
            ])
        # Explicit opt-outs override small-Mac defaults AND survive setup reruns
        command = []
        P.apply_options(
            command,
            args('--family', 'inkling', '--poly-kv', 'fp16', '--attn-requant', 'off',
                 '--prompt-cache', '6', '--prompt-batch', '1024'),
            {},
            family='inkling',
            ram_gb=16,
        )
        self.assertEqual(command, [
            '--metal-optimize', '--metal-memory', 'balanced',
            '--kv', 'fp16', '--attn-requant', 'off', '--prompt-cache', '6', '--prompt-batch', '1024',
        ])
        rerun = []
        P.apply_options(rerun, args('--family', 'inkling'), {'args': command}, family='inkling', ram_gb=16)
        self.assertEqual(rerun, command)
        # --prompt-cache 0 overrides small-Mac default 1 and survives reruns
        zero = []
        P.apply_options(zero, args('--family', 'inkling', '--prompt-cache', '0'), {}, family='inkling', ram_gb=16)
        self.assertEqual(P.flag_value(zero, '--prompt-cache'), '0')
        zero_rerun = []
        P.apply_options(zero_rerun, args('--family', 'inkling'), {'args': zero}, family='inkling', ram_gb=16)
        self.assertEqual(P.flag_value(zero_rerun, '--prompt-cache'), '0')
        # Pre-existing flags in args are replaced, never duplicated
        dup = ['--model', 'm.gguf', '--kv', 'fp16', '--prompt-cache=4', '--prompt-batch=1024', '--no-metal-optimize']
        P.apply_options(dup, args('--family', 'inkling'), {}, family='inkling', ram_gb=16)
        self.assertEqual(dup.count('--kv'), 1)
        self.assertEqual(dup.count('--prompt-cache'), 1)
        self.assertEqual(dup.count('--prompt-batch'), 1)
        self.assertEqual(P.flag_value(dup, '--kv'), 'q8_0')
        self.assertEqual(P.flag_value(dup, '--prompt-cache'), '1')
        self.assertEqual(P.flag_value(dup, '--prompt-batch'), '512')
        self.assertNotIn('--no-metal-optimize', dup)
        # Unknown RAM (0.0) and > 20 GB Macs do NOT get forced small-Mac defaults
        for ram_gb in (0, 0.0, None, 24, 24.0, 32, 256):
            self.assertFalse(P.is_small_mac_inkling('inkling', ram_gb))
            big = []
            P.apply_options(big, args('--family', 'inkling'), {}, family='inkling', ram_gb=ram_gb)
            self.assertEqual(big, ['--metal-optimize', '--metal-memory', 'balanced'])
            self.assertIsNone(P.flag_value(big, '--prompt-batch'))
        # Small-Mac Inkling with parallel >= 2 does NOT auto-default --kv q8_0 (which would disable batching)
        par = []
        P.apply_options(par, args('--family', 'inkling'), {}, family='inkling', ram_gb=16, parallel=2)
        self.assertEqual(par, [
            '--metal-optimize', '--metal-memory', 'balanced',
            '--attn-requant', 'q5_k', '--prompt-cache', '1', '--prompt-batch', '512',
        ])
        # Non-inkling on 16 GB Mac does NOT get Inkling defaults
        self.assertFalse(P.is_small_mac_inkling('tiel', 16))
        self.assertFalse(P.is_small_mac_inkling('qwen4', 16))
        other = []
        P.apply_options(other, args('--family', 'tiel'), {}, family='tiel', ram_gb=16)
        self.assertEqual(other, ['--metal-optimize', '--metal-memory', 'balanced'])

    def test_setup_mac_gguf_header_check_for_inkling_kv_formats(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        draft_name = Path(fam['models'][model]['draft_model']).name
        qwen4_hdr = SimpleNamespace(metadata={'general.architecture': 'qwen4exp'}, tensors=[])
        self.assertIsNone(P.kv_header_error([qwen4_hdr], 'q8_0'))
        self.assertIsNotNone(P.kv_header_error([qwen4_hdr], 'q4_0'))
        cases = [
            ('q8_0', [inkling_header('inkling2_loop')], True),
            ('q8_0', [inkling_header('inkling2')], True),
            ('q8_0', [inkling_header('inkling2_loop', key_length=64)], True),
            ('q8_0', [qwen4_hdr], True),
            ('q8_0', [inkling_header('inkling2_loop', key_length=48)], False),
            ('q8_0', [inkling_header('inkling2_loop', key_length=128, value_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop')], True),
            ('q4_0', [inkling_header('inkling2')], True),
            ('q4_0', [header()], False),
            ('q4_0', [qwen4_hdr], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=48)], False),
            ('q4_0', [inkling_header('inkling2_loop', key_length=128, value_length=64)], False),
            ('q4_0', [inkling_header('inkling2_loop', relative_length=8)], False),
            ('q4_0', [inkling_header('inkling2_loop', relative_length=None)], False),
            ('q4_0', [], False),
        ]
        for kv, hdrs, should_pass in cases:
            with self.subTest(kv=kv, ok=should_pass), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
                (root / draft_name).write_bytes(b'fixture')
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                write = patch(M.S, 'write_setup_config')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=(hdrs, None if hdrs else 'missing'))
                for fn in ('say', 'ok', 'step', 'warn'):
                    patch(M.S, fn)
                argv = ['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                        '--no-start', '--no-download-models', '--vision', 'no', '--poly-kv', kv,
                        '--prompt-batch', '512']
                if should_pass:
                    self.assertEqual(M.main(argv), 0)
                    cfg = write.call_args.args[1]
                    self.assertEqual(P.flag_value(cfg['args'], '--kv'), kv)
                    self.assertEqual(P.flag_value(cfg['args'], '--attn-requant'), 'q5_k')
                    self.assertEqual(P.flag_value(cfg['args'], '--prompt-cache'), '1')
                    self.assertEqual(P.flag_value(cfg['args'], '--prompt-batch'), '512')
                else:
                    with self.assertRaises(SystemExit):
                        M.main(argv)

    def test_auto_default_kv_strips_with_warning_and_inherited_kv_fails_on_bad_header(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        draft_name = Path(fam['models'][model]['draft_model']).name
        def run_once(root, extra_argv, hdrs, *, real_write=False):
            with ExitStack() as stack:
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                write = None if real_write else patch(M.S, 'write_setup_config')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=(hdrs, None if hdrs else 'missing'))
                warns = patch(M.S, 'warn')
                for fn in ('say', 'ok', 'step'):
                    patch(M.S, fn)
                argv = ['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                        '--no-start', '--no-download-models', '--vision', 'no', *extra_argv]
                rc = M.main(argv)
                return rc, (None if real_write else write.call_args.args[1]), [str(c.args[0]) for c in warns.call_args_list]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root / draft_name).write_bytes(b'fixture')
            # 1) Auto-defaulted --kv q8_0 with missing/incompatible header warns and strips --kv instead of failing
            rc, cfg, warns = run_once(root, [], [])
            self.assertEqual(rc, 0)
            self.assertIsNone(P.flag_value(cfg['args'], '--kv'))
            self.assertTrue(any('skipped automatic --kv q8_0' in w for w in warns), warns)

            # 2) Explicit --parallel 2 with explicit --poly-kv q8_0 warns about one-sequence mode
            rc, cfg, warns = run_once(root, ['--parallel', '2', '--poly-kv', 'q8_0'], [inkling_header()])
            self.assertEqual(rc, 0)
            self.assertTrue(any('one sequence at a time' in w for w in warns), warns)

            # 3) Inherited --kv q4_0 from saved config MUST fail when header becomes incompatible
            rc, _, _ = run_once(root, ['--poly-kv', 'q4_0'], [inkling_header()], real_write=True)
            self.assertEqual(rc, 0)
            with self.assertRaises(SystemExit):
                run_once(root, [], [inkling_header(relative_length=8)], real_write=True)

    def test_explicit_cli_overrides_beat_hand_edited_user_args_on_rerun(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        draft_name = Path(fam['models'][model]['draft_model']).name
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root / draft_name).write_bytes(b'fixture')
            def run_real(extra_argv):
                with ExitStack() as stack:
                    def patch(obj, name, **kw):
                        return stack.enter_context(mock.patch.object(obj, name, **kw))
                    patch(M, 'ROOT', new=root)
                    patch(M.S, '_CONTROL_HOME', new=root)
                    patch(M.S, 'feed_models_setup')
                    patch(M, 'mac_configs', return_value=[])
                    patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16, 'macos': '26.0', 'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                    patch(M.S, 'data_folder', return_value=(root, []))
                    patch(M.S, 'free_gb', return_value=1000)
                    patch(M.S, 'pip_install')
                    patch(M.S, 'llama_override', return_value=root / 'llama')
                    patch(M, 'build_engine', return_value=root / 'strata-poly')
                    patch(M.S, 'download', side_effect=AssertionError('download'))
                    patch(M.S, 'done', return_value=True)
                    patch(M.S, 'verify_sha256')
                    patch(M.S, 'check_shards')
                    patch(M.S, 'run')
                    patch(M.S, 'find_in', return_value=None)
                    patch(M.shutil, 'copyfile')
                    patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                    patch(M, 'start', side_effect=AssertionError('start'))
                    patch(P, 'read_headers', return_value=([inkling_header()], None))
                    for fn in ('say', 'ok', 'step', 'warn'):
                        patch(M.S, fn)
                    return M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                                   '--no-start', '--no-download-models', '--vision', 'no', *extra_argv])
            # Run 1: initial 16 GB Inkling setup writes config with real S.write_setup_config
            self.assertEqual(run_real([]), 0)
            cfg_path = root / f'strata-{tag.lower()}.json'
            saved = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(P.flag_value(saved['args'], '--kv'), 'q8_0')
            self.assertEqual(P.flag_value(saved['args'], '--attn-requant'), 'q5_k')
            self.assertEqual(P.flag_value(saved['args'], '--prompt-cache'), '1')
            self.assertEqual(P.flag_value(saved['args'], '--prompt-batch'), '512')
            # User hand-edits the config JSON
            edited = list(saved['args'])
            edited[edited.index('--attn-requant') + 1] = 'q4_0'
            edited[edited.index('--prompt-cache') + 1] = '0'
            edited[edited.index('--metal-optimize')] = '--no-metal-optimize'
            saved['args'] = edited
            cfg_path.write_text(json.dumps(saved), encoding='utf-8')
            # Run 2: explicit CLI flags MUST override the hand edits and strip conflicting --no-metal-optimize
            self.assertEqual(run_real(['--attn-requant', 'off', '--prompt-cache', '6',
                                       '--poly-kv', 'fp16', '--metal-optimize']), 0)
            after = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(P.flag_value(after['args'], '--attn-requant'), 'off')
            self.assertEqual(P.flag_value(after['args'], '--prompt-cache'), '6')
            self.assertEqual(P.flag_value(after['args'], '--kv'), 'fp16')
            self.assertIn('--metal-optimize', after['args'])
            self.assertNotIn('--no-metal-optimize', after['args'])
            self.assertNotIn('--no-metal-optimize', after.get('user_args', []))
            # Run 3: explicit --no-metal-optimize strips --metal-optimize from both args and user_args
            self.assertEqual(run_real(['--no-metal-optimize']), 0)
            after3 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIn('--no-metal-optimize', after3['args'])
            self.assertNotIn('--metal-optimize', after3['args'])
            self.assertNotIn('--metal-optimize', after3.get('user_args', []))

    def test_small_mac_inkling_draft_defaults_opt_in_and_clearing(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        draft_name = Path(fam['models'][model]['draft_model']).name

        def run_real(root, ram_gb, extra_argv):
            with ExitStack() as stack:
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': ram_gb, 'macos': '26.0',
                                                   'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=([inkling_header()], None))
                for fn in ('say', 'ok', 'step', 'warn'):
                    patch(M.S, fn)
                return M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                               '--no-start', '--no-download-models', '--vision', 'no', *extra_argv])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            cfg_path = root / f'strata-{tag.lower()}.json'

            # 1) Fresh 16 GB Inkling defaults to mtp: False and no --draft-model, without requiring draft file
            self.assertEqual(run_real(root, 16.0, []), 0)
            cfg1 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg1.get('mtp'), False)
            self.assertNotIn('--draft-model', cfg1['args'])
            self.assertEqual(P.flag_value(cfg1['args'], '--prompt-batch'), '512')

            # 2) Passing --mtp on enables --draft-model, replaces stale mtp: False with mtp: True,
            #    strips stale --no-draft from user_args, and survives a subsequent bare rerun
            (root / draft_name).write_bytes(b'fixture')
            cfg1['user_args'] = ['--no-draft']
            cfg1['args'] = [*cfg1['args'], '--no-draft']
            cfg_path.write_text(json.dumps(cfg1), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, ['--mtp', 'on']), 0)
            cfg2 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg2.get('mtp'), True)
            self.assertEqual(P.flag_value(cfg2['args'], '--draft-model'), str(root / draft_name))
            self.assertNotIn('--no-draft', cfg2['args'])
            self.assertNotIn('user_args', cfg2)

            self.assertEqual(run_real(root, 16.0, []), 0)
            cfg2_rerun = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cfg2_rerun.get('mtp'), True)
            self.assertEqual(P.flag_value(cfg2_rerun['args'], '--draft-model'), str(root / draft_name))

            # 3) Passing --no-draft or --mtp off clears a hand-edited --draft-model from user_args and args
            for flag_argv in (['--no-draft'], ['--mtp', 'off']):
                cfg_dirty = json.loads(cfg_path.read_text(encoding='utf-8'))
                cfg_dirty['user_args'] = ['--draft-model', str(root / 'custom-draft.safetensors')]
                cfg_dirty['args'] = [*cfg_dirty['args'], '--draft-model', str(root / 'custom-draft.safetensors')]
                cfg_path.write_text(json.dumps(cfg_dirty), encoding='utf-8')
                self.assertEqual(run_real(root, 16.0, flag_argv), 0)
                cleared = json.loads(cfg_path.read_text(encoding='utf-8'))
                self.assertIs(cleared.get('mtp'), False)
                self.assertNotIn('--draft-model', cleared['args'])
                self.assertNotIn('user_args', cleared)

            # 4) Bare rerun with mtp: False and hand-edited user_args --draft-model strips the contradiction
            cfg_contra = json.loads(cfg_path.read_text(encoding='utf-8'))
            cfg_contra['mtp'] = False
            cfg_contra['user_args'] = ['--draft-model', str(root / 'custom-draft.safetensors')]
            cfg_path.write_text(json.dumps(cfg_contra), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, []), 0)
            cleaned = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(cleaned.get('mtp'), False)
            self.assertNotIn('--draft-model', cleaned['args'])
            self.assertNotIn('user_args', cleaned)

            # 5) Pre-change 16 GB config with --draft-model=<path> (equals form, no mtp key) keeps drafting
            cfg_eq = {'args': ['--model', str(root / M.S.model_file(fam, model, 1)),
                               f'--draft-model={root / draft_name}']}
            cfg_path.write_text(json.dumps(cfg_eq), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, []), 0)
            after_eq = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertIs(after_eq.get('mtp'), True)
            self.assertEqual(P.flag_value(after_eq['args'], '--draft-model'), str(root / draft_name))

            # 6) Pre-change 16 GB config with --draft-model (no mtp key) survives --parallel 2 -> --parallel 1
            cfg_legacy = {'args': ['--model', str(root / M.S.model_file(fam, model, 1)),
                                   '--draft-model', str(root / draft_name)]}
            cfg_path.write_text(json.dumps(cfg_legacy), encoding='utf-8')
            self.assertEqual(run_real(root, 16.0, ['--parallel', '2']), 0)
            after_par2 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(after_par2.get('parallel'), 2)
            self.assertIs(after_par2.get('mtp'), True)
            self.assertNotIn('--draft-model', after_par2['args'])
            self.assertEqual(run_real(root, 16.0, ['--parallel', '1']), 0)
            after_par1 = json.loads(cfg_path.read_text(encoding='utf-8'))
            self.assertEqual(after_par1.get('parallel'), 1)
            self.assertIs(after_par1.get('mtp'), True)
            self.assertEqual(P.flag_value(after_par1['args'], '--draft-model'), str(root / draft_name))

        with tempfile.TemporaryDirectory() as tmp24:
            root24 = Path(tmp24)
            (root24 / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
            (root24 / draft_name).write_bytes(b'fixture')
            cfg24_path = root24 / f'strata-{tag.lower()}.json'

            # 7) Fresh 24 GB Inkling keeps --draft-model by default, does not set mtp or --prompt-batch
            self.assertEqual(run_real(root24, 24.0, []), 0)
            cfg24 = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertNotIn('mtp', cfg24)
            self.assertEqual(P.flag_value(cfg24['args'], '--draft-model'), str(root24 / draft_name))
            self.assertIsNone(P.flag_value(cfg24['args'], '--prompt-batch'))

            # 8) 24 GB Inkling: --no-draft sets mtp: False, and --mtp on removes mtp instead of keeping False
            self.assertEqual(run_real(root24, 24.0, ['--no-draft']), 0)
            cfg24_off = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertIs(cfg24_off.get('mtp'), False)
            self.assertNotIn('--draft-model', cfg24_off['args'])
            self.assertEqual(run_real(root24, 24.0, ['--mtp', 'on']), 0)
            cfg24_on = json.loads(cfg24_path.read_text(encoding='utf-8'))
            self.assertNotIn('mtp', cfg24_on)
            self.assertEqual(P.flag_value(cfg24_on['args'], '--draft-model'), str(root24 / draft_name))

    def test_small_mac_inkling_vision_max_tokens_and_prompt_batch(self):
        from contextlib import ExitStack
        fam = M.S.FAMILIES['inkling']
        model = 'UD-Q2_K_XL'
        tag = fam['tag'] + model
        mmproj_name = fam['mmproj']

        def run_vision(extra_argv):
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                (root / M.S.model_file(fam, model, 1)).write_bytes(b'fixture')
                (root / mmproj_name).write_bytes(b'fixture')
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': 'M4', 'ram_gb': 16.0, 'macos': '26.0',
                                                   'arm64': True, 'clt': '/tools', 'perf_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=1000)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M, 'build_vision', return_value=root / 'strata-vision')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=([inkling_header()], None))
                warns = patch(M.S, 'warn')
                for fn in ('say', 'ok', 'step'):
                    patch(M.S, fn)
                rc = M.main(['--family', 'inkling', '--model', model, '--gguf-dir', str(root), '--yes',
                             '--no-start', '--no-download-models', '--vision', 'yes', *extra_argv])
                cfg = json.loads((root / f'strata-{tag.lower()}.json').read_text(encoding='utf-8'))
                return rc, cfg, [str(c.args[0]) for c in warns.call_args_list]

        # 1) 16 GB Inkling + --vision yes (no --vision-tokens): caps vision max_tokens to prompt-batch 512
        rc, cfg1, warns1 = run_vision([])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg1['args'], '--prompt-batch'), '512')
        self.assertEqual(cfg1['vision']['max_tokens'], 512)
        self.assertFalse(any('exceeds --prompt-batch' in w for w in warns1), warns1)

        # 2) 16 GB Inkling + --vision yes --vision-tokens 1024 (no --prompt-batch): raises --prompt-batch to 1024
        rc, cfg2, warns2 = run_vision(['--vision-tokens', '1024'])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg2['args'], '--prompt-batch'), '1024')
        self.assertEqual(cfg2['vision']['max_tokens'], 1024)
        self.assertFalse(any('exceeds --prompt-batch' in w for w in warns2), warns2)

        # 3) Explicit conflict --vision-tokens 1024 --prompt-batch 512: keeps both and warns
        rc, cfg3, warns3 = run_vision(['--vision-tokens', '1024', '--prompt-batch', '512'])
        self.assertEqual(rc, 0)
        self.assertEqual(P.flag_value(cfg3['args'], '--prompt-batch'), '512')
        self.assertEqual(cfg3['vision']['max_tokens'], 1024)
        self.assertTrue(any('--vision-tokens 1024 exceeds --prompt-batch 512' in w for w in warns3), warns3)


class Estimates(unittest.TestCase):
    def test_auto_format_uses_geometry_and_unknown_stays_unknown(self):
        h = header()
        auto = P.estimate([h], 256000, kv='auto', memory='balanced')
        explicit = P.estimate([h], 256000, kv='q8_0', memory='balanced')
        self.assertEqual(auto, explicit)
        h.metadata['qwen35moe.attention.key_length'] = 48
        h.metadata['qwen35moe.attention.value_length'] = 48
        self.assertEqual(P.estimate([h], 8192, kv='auto')['kv_format'], 'fp16')
        del h.metadata['qwen35moe.attention.key_length']
        unknown = P.estimate([h], 8192, kv='auto')
        self.assertIsNone(unknown['kv_max_bytes'])
        self.assertNotIn('kv_format', unknown)
        self.assertIsNone(P.estimate([], 8192, kv='auto')['kv_initial_bytes'])

    def test_tiel_256k_includes_draft_and_balanced_initial(self):
        legacy = P.estimate([header()], 256000)
        self.assertEqual(legacy['kv_max_bytes'], 5767168000)
        self.assertEqual(legacy['kv_initial_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(legacy['attention_layers'], 11)
        self.assertTrue(legacy['draft_enabled'])
        balanced = P.estimate([header()], 256000, memory='balanced')
        self.assertEqual(balanced['kv_initial_bytes'], 11 * 2048 * 4096)
        self.assertEqual(balanced['kv_max_bytes'], legacy['kv_max_bytes'])
        self.assertEqual(P.estimate([header()], 1024, memory='balanced')['kv_initial_bytes'], 11 * 2048 * 1024)

    def test_q8_and_parallel_base_slot(self):
        estimate = P.estimate([header()], 8192, kv='q8_0', parallel=3)
        self.assertEqual(estimate['sequence_count'], 4)
        self.assertEqual(estimate['kv_max_bytes'], 11 * (2 * 2 * (256 + 8 * 2)) * 8192 * 4)
        self.assertEqual(P.estimate([header()], 8192, batch=2)['sequence_count'], 3)
        self.assertEqual(P.estimate([header()], 8192, parallel=1)['sequence_count'], 1)

    def test_disabled_missing_and_separate_draft(self):
        self.assertEqual(P.estimate([header()], 8192, draft=False)['attention_layers'], 10)
        plain = header(False)
        self.assertFalse(P.estimate([plain], 8192)['draft_enabled'])
        draft = header()
        draft.tensors = [t for t in draft.tensors if t.name.startswith('blk.40.')]
        self.assertEqual(P.estimate([plain, draft], 8192)['attention_layers'], 11)

    def test_recurrent_state_is_separate_from_unknown_working_memory(self):
        e = P.estimate([header()], 8192, parallel=2)
        self.assertEqual(e['recurrent_bytes'], 30 * (3 * (2 * 16 * 128 + 4096) + 32 * 128 * 128) * 4 * 3)
        self.assertIsNone(e['working_bytes'])
        h = header()
        del h.metadata['qwen35moe.ssm.state_size']
        self.assertIsNone(P.estimate([h], 8192)['recurrent_bytes'])

    def test_missing_geometry_and_unsupported_architecture_are_unknown(self):
        for h in (SimpleNamespace(metadata={'general.architecture': 'gemma4'}, tensors=[]),
                  SimpleNamespace(metadata={'general.architecture': 'qwen35moe'}, tensors=[])):
            self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        h = header()
        h.tensors.pop(0)
        self.assertIsNone(P.estimate([h], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([], 8192)['kv_max_bytes'])
        self.assertIsNone(P.estimate([header()], 8192, parallel='invalid')['kv_max_bytes'])
        lines = []
        P.report(P.estimate([], 8192), lines.append)
        self.assertIn('initially unknown', lines[0])
        self.assertIn('not a total memory requirement', lines[-1])

    def test_inkling_estimates_for_fp16_q8_q4_and_incomplete_headers(self):
        # Inkling 2 Mini: 24 layers, core [6, 18) x 3 -> 48 visits = 8 full + 40 SWA.
        # 8 KV heads, dim=128, sliding_window=1024, prompt_batch=1024 -> swa_rows=2048.
        h_loop = inkling_header('inkling2_loop')
        h_unsloth = inkling_header('inkling2')
        for h in (h_loop, h_unsloth):
            auto = P.estimate([h], 32768, kv='auto', memory='balanced')
            fp16 = P.estimate([h], 32768, kv='fp16', memory='balanced')
            self.assertEqual(auto, fp16)
            self.assertEqual(fp16['kv_format'], 'fp16')
            self.assertEqual(fp16['attention_layers'], 48)
            self.assertEqual(fp16['sequence_count'], 1)
            self.assertFalse(fp16['draft_enabled'])
            self.assertIsNone(fp16['reason'])
            fp16_row = 2 * 8 * 128 * 2
            self.assertEqual(fp16['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * fp16_row)
            self.assertEqual(fp16['kv_max_bytes'], (40 * 2048 + 8 * 32768) * fp16_row)

            q8 = P.estimate([h], 32768, kv='q8_0', memory='balanced')
            q8_row = 2 * 8 * (128 + 4 * 2)
            self.assertEqual(q8['kv_format'], 'q8_0')
            self.assertEqual(q8['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * q8_row)
            self.assertEqual(q8['kv_max_bytes'], (40 * 2048 + 8 * 32768) * q8_row)

            q4 = P.estimate([h], 32768, kv='q4_0', memory='balanced')
            q4_row = 2 * 8 * (64 + 4 * 2)
            self.assertEqual(q4['kv_format'], 'q4_0')
            self.assertEqual(q4['kv_initial_bytes'], (40 * 2048 + 8 * 4096) * q4_row)
            self.assertEqual(q4['kv_max_bytes'], (40 * 2048 + 8 * 32768) * q4_row)

        # Legacy memory allocates full context up front; scalar head_count_kv & custom prompt_batch work
        h_scalar = inkling_header('inkling2_loop', heads=8)
        legacy = P.estimate([h_scalar], 8192, kv='q8_0', memory='legacy', prompt_batch=512, draft=False)
        q8_row = 2 * 8 * (128 + 4 * 2)
        self.assertEqual(legacy['kv_initial_bytes'], (40 * 1536 + 8 * 8192) * q8_row)
        self.assertEqual(legacy['kv_max_bytes'], legacy['kv_initial_bytes'])
        self.assertFalse(legacy['draft_enabled'])

        # Incomplete or inconsistent Inkling headers stay unknown
        for drop in ('inkling2_loop.loop.count', 'inkling2_loop.attention.sliding_window',
                     'inkling2_loop.attention.sliding_window_pattern', 'inkling2_loop.attention.key_length'):
            bad = inkling_header('inkling2_loop')
            del bad.metadata[drop]
            unknown = P.estimate([bad], 8192, kv='q8_0')
            self.assertIsNone(unknown['kv_max_bytes'])
            self.assertNotIn('kv_format', unknown)
        # Parallel slots: Inkling q8_0/q4_0 force single sequence (slots=1); fp16 scales with slots
        fp16_par = P.estimate([h_loop], 8192, kv='fp16', memory='balanced', parallel=4)
        self.assertEqual(fp16_par['sequence_count'], 5)
        self.assertFalse(fp16_par['draft_enabled'])
        for qkv in ('q8_0', 'q4_0'):
            qpar = P.estimate([h_loop], 8192, kv=qkv, memory='balanced', parallel=4)
            qone = P.estimate([h_loop], 8192, kv=qkv, memory='balanced', parallel=1)
            self.assertEqual(qpar['sequence_count'], 1)
            self.assertEqual(qpar['kv_max_bytes'], qone['kv_max_bytes'])
            self.assertFalse(qpar['draft_enabled'])

        bad_dim = inkling_header('inkling2_loop', key_length=48)
        self.assertIsNone(P.estimate([bad_dim], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([bad_dim], 8192, kv='q4_0')['kv_max_bytes'])
        self.assertIsNotNone(P.estimate([bad_dim], 8192, kv='fp16')['kv_max_bytes'])
        # q4_0 additionally requires dim == 128 and attention.relative_length == 16
        dim64 = inkling_header('inkling2_loop', key_length=64)
        self.assertIsNotNone(P.estimate([dim64], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([dim64], 8192, kv='q4_0')['kv_max_bytes'])
        bad_rel = inkling_header('inkling2_loop', relative_length=8)
        self.assertIsNotNone(P.estimate([bad_rel], 8192, kv='q8_0')['kv_max_bytes'])
        self.assertIsNone(P.estimate([bad_rel], 8192, kv='q4_0')['kv_max_bytes'])
        no_rel = inkling_header('inkling2_loop', relative_length=None)
        self.assertIsNone(P.estimate([no_rel], 8192, kv='q4_0')['kv_max_bytes'])

    def test_bad_gguf_is_unknown_without_download(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'tiny.gguf'
            p.write_bytes(b'bad')
            headers, why = P.read_headers([p])
            self.assertEqual(headers, [])
            self.assertIn('unavailable', why)


def qwen4_header(draft=True, has_ple=True, key_len=256, n_head=16, n_kv=2):
    meta = {
        'general.architecture': 'qwen4exp',
        'qwen4exp.block_count': 41 if draft else 40,
        'qwen4exp.nextn_predict_layers': int(draft),
        'qwen4exp.attention.head_count': n_head,
        'qwen4exp.attention.head_count_kv': n_kv,
        'qwen4exp.attention.key_length': key_len,
        'qwen4exp.attention.value_length': key_len,
        'qwen4exp.ssm.state_size': 128,
        'qwen4exp.ssm.group_count': 16,
        'qwen4exp.ssm.time_step_rank': 32,
        'qwen4exp.ssm.inner_size': 4096,
    }
    names = [
        f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv_gate.weight'
        for i in range(41 if draft else 40)
    ]
    if draft:
        names.append('blk.40.nextn.eh_proj.weight')
    if has_ple:
        names.append('per_layer_token_embd.weight')
    return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])


class AppleChipClassification(unittest.TestCase):
    def test_parse_apple_chip_all_generations_and_tiers(self):
        from strata_control import mac_fit
        cases = [
            ('Apple M1', 1, 'base', 'apple7', 68),
            ('Apple M1 Pro', 1, 'pro', 'apple7', 200),
            ('Apple M1 Max', 1, 'max', 'apple7', 400),
            ('Apple M1 Ultra', 1, 'ultra', 'apple7', 800),
            ('Apple M2', 2, 'base', 'apple8', 100),
            ('Apple M2 Pro', 2, 'pro', 'apple8', 200),
            ('Apple M2 Max', 2, 'max', 'apple8', 400),
            ('Apple M2 Ultra', 2, 'ultra', 'apple8', 800),
            ('Apple M3', 3, 'base', 'apple9', 100),
            ('Apple M3 Pro', 3, 'pro', 'apple9', 150),
            ('Apple M3 Max', 3, 'max', 'apple9', 400),
            ('Apple M4', 4, 'base', 'apple9', 120),
            ('Apple M4 Pro', 4, 'pro', 'apple9', 273),
            ('Apple M4 Max', 4, 'max', 'apple9', 546),
            ('Apple M5', 5, 'base', 'apple10', 153),
            ('Apple M5 Max', 5, 'max', 'apple10', 614),
            ('Apple M5 Ultra', 5, 'ultra', 'apple10', 1024),
            ('Apple M6 Max', 6, 'max', 'apple10', 400),
            ('M1 Pro', 1, 'pro', 'apple7', 200),
            ('Intel Core i9', 0, 'base', 'unknown', 120),
            ('unknown chip', 0, 'base', 'unknown', 120),
            ('', 0, 'base', 'unknown', 120),
        ]
        for chip, gen, tier, gpu_family, bw in cases:
            with self.subTest(chip=chip):
                parsed = mac_fit.parse_apple_chip(chip, ram_gb=32, perf_cores=8, gpu_cores=16)
                self.assertEqual(parsed['gen'], gen)
                self.assertEqual(parsed['tier'], tier)
                self.assertEqual(parsed['gpu_family'], gpu_family)
                self.assertEqual(parsed['est_bandwidth_gbs'], bw)
                self.assertEqual(parsed['ram_gb'], 32.0)
                self.assertEqual(parsed['perf_cores'], 8)
                self.assertEqual(parsed['gpu_cores'], 16)

    def test_probe_gpu_cores_and_mac_info_no_ioreg(self):
        import subprocess
        from strata_control import mac_fit
        self.assertEqual(
            mac_fit.probe_gpu_cores(lambda cmd, **kw: subprocess.CompletedProcess(
                cmd, 0, '    "model" = "Apple M4"\n    "gpu-core-count" = 10\n', '')),
            10,
        )
        self.assertEqual(
            mac_fit.probe_gpu_cores(lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, '"model" = "Apple M4"', '')),
            0,
        )
        self.assertEqual(
            mac_fit.probe_gpu_cores(lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, '"gpu-core-count" = 40', '')),
            0,
        )
        def fail_run(*a, **kw):
            raise OSError('no ioreg')
        self.assertEqual(mac_fit.probe_gpu_cores(fail_run), 0)
        # mac_info must keep fake_run compatibility (never invokes ioreg) and include eff_cores.
        with mock.patch.object(mac_fit.platform, 'machine', return_value='arm64'):
            info = mac_fit.mac_info(H.fake_run({**H.M5, 'hw.perflevel1.physicalcpu': '6'}))
        self.assertEqual(info['perf_cores'], 12)
        self.assertEqual(info['eff_cores'], 6)


class Qwen4Estimates(unittest.TestCase):
    def test_qwen4exp_auto_fp16_explicit_q8_draft_and_ple(self):
        h = qwen4_header(draft=True, has_ple=True)
        # Engine defaults qwen4exp to fp16 when --kv is omitted; explicit q8_0 uses Q8_0 row sizing.
        auto = P.estimate([h], 16384, kv='auto', memory='balanced')
        explicit_fp16 = P.estimate([h], 16384, kv='fp16', memory='balanced')
        self.assertEqual(auto, explicit_fp16)
        self.assertEqual(auto['architecture'], 'qwen4exp')
        self.assertEqual(auto['kv_format'], 'fp16')
        self.assertTrue(auto['has_ple'])
        self.assertTrue(auto['draft_enabled'])
        self.assertEqual(auto['attention_layers'], 11)
        row_fp16 = 2 * 2 * (256 * 2)
        self.assertEqual(auto['kv_initial_bytes'], 11 * row_fp16 * 4096)
        self.assertEqual(auto['kv_max_bytes'], 11 * row_fp16 * 16384)
        self.assertEqual(auto['recurrent_bytes'], 30 * (3 * (2 * 16 * 128 + 4096) + 32 * 128 * 128) * 4)

        q8 = P.estimate([h], 16384, kv='q8_0', memory='balanced')
        row_q8 = 2 * 2 * (256 + 8 * 2)
        self.assertEqual(q8['kv_format'], 'q8_0')
        self.assertEqual(q8['kv_initial_bytes'], 11 * row_q8 * 4096)
        self.assertEqual(q8['kv_max_bytes'], 11 * row_q8 * 16384)

        fp16 = P.estimate([qwen4_header(draft=False, has_ple=False)], 8192, kv='fp16', memory='legacy', parallel=2)
        self.assertEqual(fp16['kv_format'], 'fp16')
        self.assertFalse(fp16['has_ple'])
        self.assertFalse(fp16['draft_enabled'])
        self.assertEqual(fp16['attention_layers'], 10)
        self.assertEqual(fp16['sequence_count'], 3)
        self.assertEqual(fp16['kv_initial_bytes'], fp16['kv_max_bytes'])
        self.assertEqual(fp16['kv_max_bytes'], 10 * (2 * 2 * 512) * 8192 * 3)

        odd = qwen4_header(key_len=48)
        self.assertEqual(P.estimate([odd], 8192, kv='auto')['kv_format'], 'fp16')

        broken = qwen4_header()
        del broken.metadata['qwen4exp.attention.key_length']
        res = P.estimate([broken], 8192, kv='auto')
        self.assertIsNone(res['kv_max_bytes'])
        self.assertIn('Qwen4', res['reason'])


class HardwareAutoConfigMatrix(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)
        self.qwen4 = M.S.QWEN4_FAMILIES['qwen4']['models']

    def _plan(self, chip, ram_gb, family='qwen4', model='UD-IQ2_XS', *, context=8192, parallel=1,
              draft=True, profile='lossless', model_spec=None, headers=(), estimate=None, metal_memory='balanced'):
        if model_spec is None:
            model_spec = M.S.family_models(family)[model]
        return P.recommend_poly_args(
            {'chip': chip, 'ram_gb': ram_gb, 'perf_cores': 4},
            family=family, model=model, model_spec=model_spec,
            context=context, parallel=parallel, draft=draft, profile=profile,
            headers=headers, estimate=estimate, metal_memory=metal_memory,
        )

    def test_16gb_m1_and_m4_qwen4_ud_iq2_xs_matrix(self):
        for chip in ('Apple M1', 'Apple M4'):
            with self.subTest(chip=chip):
                # Single 16K lossless
                p1 = self._plan(chip, 16, 'qwen4', 'UD-IQ2_XS', context=16384, parallel=1, profile='lossless')
                self.assertEqual(p1['regime'], 'partial_cache')
                a1 = p1['args']
                self.assertIn('--ple-direct', a1)
                self.assertEqual(P.flag_value(a1, '--conversation-cache-min-free-mib'), '1024')
                self.assertEqual(P.flag_value(a1, '--conversation-cache-mib'), '1024')
                self.assertEqual(P.flag_value(a1, '--kv'), 'q8_0')
                self.assertEqual(P.flag_value(a1, '--window'), '2')
                self.assertEqual(P.flag_value(a1, '--defer-rank'), '0')
                self.assertEqual(P.flag_value(a1, '--shared-prefix-mib'), '512')
                self.assertEqual(P.flag_value(a1, '--snap-dtype'), 'fp16')
                self.assertNotIn('effort_position', p1['cfg_updates'])
                self.assertNotIn('reasoning_budget_tokens', p1['cfg_updates'])
                for forbidden in ('--ram-experts-mib', '--cold-q2-lut', '--basinkv', '--cache-bias',
                                  '--prefill-cache-bias', '--dense-requant'):
                    self.assertNotIn(forbidden, a1)

                # Single 8K lossless still gets shared-prefix + conversation-cache (effort_position stays default start)
                p1_8k = self._plan(chip, 16, 'qwen4', 'UD-IQ2_XS', context=8192, parallel=1, profile='lossless')
                self.assertEqual(P.flag_value(p1_8k['args'], '--shared-prefix-mib'), '512')
                self.assertEqual(P.flag_value(p1_8k['args'], '--conversation-cache-mib'), '1024')
                self.assertEqual(P.flag_value(p1_8k['args'], '--snap-dtype'), 'fp16')
                self.assertNotIn('effort_position', p1_8k['cfg_updates'])
                self.assertNotIn('reasoning_budget_tokens', p1_8k['cfg_updates'])

                # Single 16K fast
                p1f = self._plan(chip, 16, 'qwen4', 'UD-IQ2_XS', context=16384, parallel=1, profile='fast')
                a1f = p1f['args']
                self.assertEqual(P.flag_value(a1f, '--dense-requant'), 'q4_k')
                self.assertEqual(P.flag_value(a1f, '--cache-bias'), '1.0')
                self.assertEqual(P.flag_value(a1f, '--cache-bias-from-rank'), '2')
                self.assertEqual(P.flag_value(a1f, '--skip-weight'), '0.06')
                self.assertIn('--tail-renorm', a1f)
                self.assertEqual(P.flag_value(a1f, '--prefill-cache-bias'), '1.0')
                self.assertEqual(P.flag_value(a1f, '--prefill-cache-bias-max'), '2048')
                self.assertIn('--prefill-prefetch', a1f)
                self.assertEqual(P.flag_value(a1f, '--conversation-cache-mib'), '1024')
                self.assertEqual(P.flag_value(a1f, '--shared-prefix-mib'), '512')
                self.assertEqual(P.flag_value(a1f, '--snap-dtype'), 'fp16')
                self.assertEqual(a1f.count('--snap-dtype'), 1)
                self.assertNotIn('effort_position', p1f['cfg_updates'])
                self.assertNotIn('reasoning_budget_tokens', p1f['cfg_updates'])
                self.assertNotIn('--ram-experts-mib', a1f)
                self.assertNotIn('--cold-q2-lut', a1f)

                # Batch=2 32K lossless -> switches from --kv q8_0 to native NVFP4 KV
                p2 = self._plan(chip, 16, 'qwen4', 'UD-IQ2_XS', context=32768, parallel=2, profile='lossless')
                a2 = p2['args']
                self.assertEqual(P.flag_value(a2, '--kv'), 'nvfp4')
                self.assertFalse(any(tok.startswith('--basinkv') for tok in a2))
                self.assertEqual(P.flag_value(a2, '--batch-mtp'), 'auto')
                self.assertEqual(P.flag_value(a2, '--snap-dtype'), 'fp16')
                self.assertEqual(P.flag_value(a2, '--shared-prefix-mib'), '1024')
                self.assertEqual(P.flag_value(a2, '--defer-rank'), '0')
                self.assertIn('--ple-direct', a2)
                self.assertEqual(P.flag_value(a2, '--conversation-cache-min-free-mib'), '1024')
                self.assertNotIn('--window', a2)

                # Batch=4 64K fast -> native NVFP4 KV + auto active-decode cap
                p4 = self._plan(chip, 16, 'qwen4', 'UD-IQ2_XS', context=65536, parallel=4, profile='fast')
                a4 = p4['args']
                self.assertEqual(P.flag_value(a4, '--kv'), 'nvfp4')
                self.assertFalse(any(tok.startswith('--basinkv') for tok in a4))
                self.assertEqual(p4['cfg_updates'].get('max_active_decode'), 'auto')
                self.assertEqual(P.flag_value(a4, '--cache-bias'), '1.0')
                self.assertEqual(P.flag_value(a4, '--cache-bias-from-rank'), '2')
                self.assertEqual(P.flag_value(a4, '--consensus-bias'), '0.8')
                self.assertEqual(P.flag_value(a4, '--prefill-cache-bias'), '1.0')
                self.assertEqual(P.flag_value(a4, '--prefill-cache-bias-max'), '2048')
                self.assertIn('--prefill-prefetch', a4)
                self.assertEqual(P.flag_value(a4, '--skip-weight'), '0.06')
                self.assertIn('--tail-renorm', a4)
                self.assertEqual(P.flag_value(a4, '--dense-requant'), 'q4_k')

    def test_24gb_m3_and_m4_qwen4_tiers(self):
        for chip, model in (('Apple M3', 'UD-IQ2_XS'), ('Apple M4', 'UD-Q2_K_XL')):
            with self.subTest(chip=chip, model=model):
                p2 = self._plan(chip, 24, 'qwen4', model, context=32768, parallel=2)
                self.assertEqual(p2['regime'], 'partial_cache')
                self.assertEqual(P.flag_value(p2['args'], '--conversation-cache-min-free-mib'), '1536')
                self.assertIn('--ple-direct', p2['args'])
                self.assertEqual(P.flag_value(p2['args'], '--kv'), 'nvfp4')
                self.assertFalse(any(tok.startswith('--basinkv') for tok in p2['args']))
                p4 = self._plan(chip, 24, 'qwen4', model, context=32768, parallel=4)
                self.assertEqual(P.flag_value(p4['args'], '--kv'), 'nvfp4')
                self.assertFalse(any(tok.startswith('--basinkv') for tok in p4['args']))
                self.assertEqual(p4['cfg_updates'].get('max_active_decode'), 'auto')

    def test_32gb_m1_pro_and_m4_all_cached_vs_tight_fit(self):
        for chip in ('Apple M1 Pro', 'Apple M4'):
            with self.subTest(chip=chip):
                small = self._plan(chip, 32, 'qwen4', 'UD-IQ2_XS', context=8192, parallel=1)
                self.assertEqual(small['regime'], 'all_cached')
                self.assertIn('--ple-direct', small['args'])
                for absent in ('--conversation-cache-min-free-mib', '--defer-rank', '--window', '--basinkv', '--kv'):
                    self.assertNotIn(absent, small['args'])

                big_single = self._plan(chip, 32, 'qwen4', 'UD-Q4_K_XL', context=8192, parallel=1)
                self.assertIn(big_single['regime'], ('tight_fit', 'partial_cache'))
                self.assertEqual(P.flag_value(big_single['args'], '--kv'), 'q8_0')
                self.assertIn('--ple-direct', big_single['args'])

                big_batch = self._plan(chip, 32, 'qwen4', 'UD-Q4_K_XL', context=32768, parallel=2)
                self.assertIn(big_batch['regime'], ('tight_fit', 'partial_cache'))
                self.assertEqual(P.flag_value(big_batch['args'], '--kv'), 'nvfp4')
                self.assertNotIn('--basinkv', big_batch['args'])
                self.assertEqual(P.flag_value(big_batch['args'], '--batch-mtp'), 'auto')
                self.assertEqual(P.flag_value(big_batch['args'], '--snap-dtype'), 'fp16')

    def test_non_qwen4_basinkv_tiers_and_qwen4_nvfp4_header_fallback(self):
        # Non-Qwen4 BASINKV_FAMILIES (e.g. qwen36) keep BasinKV + pool sizing (384/480/512/768/1024) unchanged.
        for ram, model, par, ctx, exp_pool in (
            (16, 'UD-Q2_K_XL', 2, 32768, '384'),
            (16, 'UD-Q2_K_XL', 4, 65536, '480'),
            (24, 'UD-Q2_K_XL', 2, 32768, '512'),
            (24, 'UD-Q2_K_XL', 4, 32768, '768'),
            (32, 'UD-Q4_K_M', 2, 32768, '768'),
            (32, 'UD-Q4_K_M', 4, 32768, '1024'),
        ):
            with self.subTest(ram=ram, model=model, par=par, ctx=ctx):
                p = self._plan('Apple M4', ram, 'qwen36', model, context=ctx, parallel=par)
                a = p['args']
                self.assertIn('--basinkv', a)
                self.assertEqual(P.flag_value(a, '--basinkv-index'), 'sphere')
                self.assertEqual(P.flag_value(a, '--basinkv-kv-quant'), 'wht_int4')
                self.assertEqual(P.flag_value(a, '--basinkv-hot-quant'), 'q8_0')
                self.assertEqual(P.flag_value(a, '--basinkv-pool-mib'), exp_pool)
                self.assertNotIn('--kv', a)

        # Qwen4 with valid header uses --kv nvfp4; incompatible header (head_dim=512) falls back cleanly.
        p_ok = self._plan('Apple M4', 16, 'qwen4', 'UD-IQ2_XS', context=32768, parallel=2,
                          headers=[qwen4_header(key_len=256)])
        self.assertEqual(P.flag_value(p_ok['args'], '--kv'), 'nvfp4')
        self.assertNotIn('--basinkv', p_ok['args'])

        p_bad = self._plan('Apple M4', 16, 'qwen4', 'UD-IQ2_XS', context=32768, parallel=2,
                           headers=[qwen4_header(key_len=512)])
        self.assertNotEqual(P.flag_value(p_bad['args'], '--kv'), 'nvfp4')
        self.assertNotIn('--kv', p_bad['args'])
        self.assertIn('--basinkv', p_bad['args'])
        self.assertEqual(P.flag_value(p_bad['args'], '--basinkv-pool-mib'), '384')

        # >= 48 GB tight Qwen4 at 64K emits --kv nvfp4 WITHOUT --kv-whole.
        p48_tight = self._plan('Apple M4 Max', 48, 'qwen4', 'UD-Q6_K_XL', context=65536, parallel=2)
        self.assertEqual(p48_tight['regime'], 'tight_fit')
        self.assertEqual(P.flag_value(p48_tight['args'], '--kv'), 'nvfp4')
        self.assertNotIn('--kv-whole', p48_tight['args'])
        self.assertNotIn('--basinkv', p48_tight['args'])

        # NVFP4_FAMILIES variants (qwen4-gsq) also estimate KV bytes without an explicit estimate dict.
        p_gsq = self._plan('Apple M4', 32, 'qwen4-gsq', 'IQ3_S', context=131072, parallel=4)
        self.assertGreater(p_gsq['kv_q8_max_gb'], 0.0)
        self.assertEqual(p_gsq['regime'], 'tight_fit')
        self.assertEqual(P.flag_value(p_gsq['args'], '--kv'), 'nvfp4')

    def test_36gb_and_48gb_m4_pro_max(self):
        # 36 GB + UD-Q3_K_XL: all_cached; 48 GB + UD-Q4_K_XL: all_cached without --ple-direct or fast distortion
        p36_q3 = self._plan('Apple M4 Pro', 36, 'qwen4', 'UD-Q3_K_XL', context=8192, parallel=1, profile='fast')
        self.assertEqual(p36_q3['regime'], 'all_cached')
        for absent in ('--defer-rank', '--basinkv', '--dense-requant', '--cache-bias', '--window'):
            self.assertNotIn(absent, p36_q3['args'])

        p48_q4 = self._plan('Apple M4 Max', 48, 'qwen4', 'UD-Q4_K_XL', context=8192, parallel=1, profile='fast')
        self.assertEqual(p48_q4['regime'], 'all_cached')
        self.assertIn('--kv-whole', p48_q4['args'])
        self.assertEqual(P.flag_value(p48_q4['args'], '--conversation-cache-mib'), '2048')
        self.assertNotIn('effort_position', p48_q4['cfg_updates'])
        for absent in ('--ple-direct', '--defer-rank', '--basinkv', '--dense-requant', '--cache-bias',
                       '--prefill-cache-bias', '--prefill-cache-bias-max',
                       '--snap-dtype', '--window'):
            self.assertNotIn(absent, p48_q4['args'])
        self.assertNotIn('reasoning_budget_tokens', p48_q4['cfg_updates'])

    def test_64gb_to_256gb_high_ram_macs_stay_clean_even_in_fast_mode(self):
        cases = [
            ('Apple M4 Max', 64, 'UD-Q4_K_XL', False),
            ('Apple M4 Max', 64, 'UD-Q8_K_XL', True),   # 38.81 + 21.76 + 6.0 > 64 -> keeps PLE direct!
            ('Apple M4 Max', 96, 'UD-Q8_K_XL', False),
            ('Apple M5 Max', 128, 'UD-Q4_K_XL', False),
            ('Apple M5 Max', 128, 'UD-Q8_K_XL', False),
            ('Apple M5 Ultra', 256, 'UD-Q8_K_XL', False),
        ]
        for chip, ram, model, expect_ple in cases:
            with self.subTest(chip=chip, ram=ram, model=model):
                exp_conv = '8192' if ram >= 96 else '2048'
                p_single = self._plan(chip, ram, 'qwen4', model, context=32768, parallel=1, profile='fast')
                self.assertEqual(p_single['regime'], 'all_cached')
                self.assertEqual('--ple-direct' in p_single['args'], expect_ple)
                self.assertIn('--kv-whole', p_single['args'])
                self.assertEqual(P.flag_value(p_single['args'], '--conversation-cache-mib'), exp_conv)
                self.assertNotIn('effort_position', p_single['cfg_updates'])
                for absent in ('--basinkv', '--defer-rank', '--window', '--cache-bias', '--dense-requant',
                               '--conversation-cache-min-free-mib'):
                    self.assertNotIn(absent, p_single['args'])

                p_batch = self._plan(chip, ram, 'qwen4', model, context=32768, parallel=4, profile='fast')
                self.assertEqual(p_batch['regime'], 'all_cached')
                self.assertIn('--kv-whole', p_batch['args'])
                self.assertEqual(P.flag_value(p_batch['args'], '--conversation-cache-mib'), exp_conv)
                self.assertNotIn('effort_position', p_batch['cfg_updates'])
                self.assertEqual(P.flag_value(p_batch['args'], '--batch-mtp'), 'auto')
                self.assertEqual(P.flag_value(p_batch['args'], '--shared-prefix-mib'), '4096')
                self.assertNotIn('--snap-dtype', p_batch['args'])
                self.assertNotIn('--basinkv', p_batch['args'])
                self.assertNotIn('--cache-bias', p_batch['args'])
                self.assertNotIn('--dense-requant', p_batch['args'])

    def test_non_qwen_families_never_emit_unsupported_flags(self):
        unsupported = (
            '--kv', '--basinkv', '--ple-direct', '--dense-requant',
            '--cache-bias', '--consensus-bias', '--batch-mtp', '--window',
            '--ram-experts-mib', '--cold-q2-lut',
        )
        for family in ('lfm25', 'gemma4', 'deepseek', 'glm'):
            model = next(iter(M.S.family_models(family)))
            for ram in (16, 24, 32, 64):
                for profile in ('lossless', 'fast'):
                    for parallel in (1, 2):
                        with self.subTest(family=family, ram=ram, profile=profile, parallel=parallel):
                            plan = self._plan('Apple M4', ram, family, model, context=32768, parallel=parallel, profile=profile)
                            for flag in unsupported:
                                self.assertNotIn(flag, plan['args'])

    def test_profile_off_and_validation(self):
        cfg = {'args': ['--metal-optimize', '--metal-memory', 'balanced']}
        a = args('--family', 'qwen4', '--poly-profile', 'off')
        plan = P.apply_auto_profile(
            cfg, a, {}, info={'chip': 'Apple M4', 'ram_gb': 16, 'perf_cores': 4},
            family='qwen4', model='UD-IQ2_XS', model_spec=self.qwen4['UD-IQ2_XS'], context=32768, parallel=2,
        )
        self.assertEqual(plan['args'], [])
        self.assertEqual(cfg['args'], ['--metal-optimize', '--metal-memory', 'balanced'])
        self.assertEqual(cfg['poly_profile'], 'off')

        # Persists across reruns when CLI omits --poly-profile
        cfg2 = {'args': ['--metal-optimize', '--metal-memory', 'balanced']}
        P.apply_auto_profile(
            cfg2, args('--family', 'qwen4'), {'poly_profile': 'off'},
            info={'chip': 'Apple M4', 'ram_gb': 16, 'perf_cores': 4},
            family='qwen4', model='UD-IQ2_XS', model_spec=self.qwen4['UD-IQ2_XS'], context=32768, parallel=2,
        )
        self.assertEqual(cfg2['args'], ['--metal-optimize', '--metal-memory', 'balanced'])
        self.assertEqual(cfg2['poly_profile'], 'off')

        # Non-poly family rejects --poly-profile before setup side effects
        with mock.patch.object(M.S, 'data_folder', side_effect=AssertionError('side effect')):
            with self.assertRaises(SystemExit) as ex:
                M.main(['--family', 'qwen', '--poly-profile', 'fast'])
            self.assertEqual(ex.exception.code, 2)

    def test_explicit_flag_precedence_and_saved_profile_override(self):
        info = {'chip': 'Apple M4', 'ram_gb': 16, 'perf_cores': 4}
        spec = self.qwen4['UD-IQ2_XS']

        # Explicit --kv fp16 or --kv q8_0 suppresses auto --kv nvfp4 / --basinkv*; explicit --window / min-free / --ple-mmap win.
        for user_kv in ('fp16', 'q8_0'):
            cfg = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--kv', user_kv,
                            '--window', '4', '--conversation-cache-min-free-mib', '2048', '--ple-mmap']}
            P.apply_auto_profile(
                cfg, args('--family', 'qwen4'), {}, info=info, family='qwen4', model='UD-IQ2_XS',
                model_spec=spec, context=32768, parallel=2,
            )
            self.assertEqual(P.flag_value(cfg['args'], '--kv'), user_kv)
            self.assertEqual(cfg['args'].count('--kv'), 1)
            self.assertFalse(any(tok.startswith('--basinkv') for tok in cfg['args']))
            self.assertEqual(P.flag_value(cfg['args'], '--window'), '4')
            self.assertEqual(P.flag_value(cfg['args'], '--conversation-cache-min-free-mib'), '2048')
            self.assertNotIn('--ple-direct', cfg['args'])
            self.assertIn('--defer-rank', cfg['args'])

        # Explicit --basinkv already present suppresses auto --kv q8_0 and auto --kv nvfp4
        for ctx, par in ((8192, 1), (32768, 2)):
            cfg_bkv = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--basinkv']}
            P.apply_auto_profile(
                cfg_bkv, args('--family', 'qwen4'), {}, info=info, family='qwen4', model='UD-IQ2_XS',
                model_spec=spec, context=ctx, parallel=par,
            )
            self.assertNotIn('--kv', cfg_bkv['args'])

        # Saved poly_profile='fast' persists on rerun, unless overridden by --poly-profile lossless
        cfg_fast = {'args': ['--metal-optimize', '--metal-memory', 'balanced']}
        P.apply_auto_profile(
            cfg_fast, args('--family', 'qwen4'), {'poly_profile': 'fast', 'max_active_decode': 0},
            info=info, family='qwen4', model='UD-IQ2_XS', model_spec=spec, context=16384, parallel=4,
        )
        self.assertEqual(cfg_fast['poly_profile'], 'fast')
        self.assertEqual(P.flag_value(cfg_fast['args'], '--dense-requant'), 'q4_k')
        self.assertNotIn('max_active_decode', cfg_fast)  # old user value (0) not overwritten

        cfg_lossless = {'args': ['--metal-optimize', '--metal-memory', 'balanced']}
        P.apply_auto_profile(
            cfg_lossless, args('--family', 'qwen4', '--poly-profile', 'lossless'), {'poly_profile': 'fast'},
            info=info, family='qwen4', model='UD-IQ2_XS', model_spec=spec, context=16384, parallel=1,
        )
        self.assertEqual(cfg_lossless['poly_profile'], 'lossless')
        self.assertNotIn('--dense-requant', cfg_lossless['args'])
        self.assertNotIn('--cache-bias', cfg_lossless['args'])

    def test_report_plan_and_global_invariants(self):
        lines = []
        p_part = self._plan('Apple M4', 16, 'qwen4', 'UD-IQ2_XS', context=16384, parallel=1, profile='lossless')
        P.report_plan(p_part, lines.append)
        text = '\n'.join(lines)
        self.assertIn('Apple M4', text)
        self.assertIn('partial_cache', text)
        self.assertIn('--poly-profile fast', text)

        lines_big = []
        p_big = self._plan('Apple M5 Max', 128, 'qwen4', 'UD-Q4_K_XL', context=8192, parallel=1, profile='lossless')
        P.report_plan(p_big, lines_big.append)
        self.assertNotIn('--poly-profile fast', '\n'.join(lines_big))

        # Global safety invariants across every RAM x family x profile x workload
        for ram in (16, 24, 32, 36, 48, 64, 96, 128, 256):
            for family in M.MAC_POLY_FAMILIES:
                model = next(iter(M.S.family_models(family)))
                for profile in P.POLY_PROFILES:
                    for parallel in (1, 2, 4):
                        for ctx in (8192, 32768, 65536):
                            p = self._plan('Apple M4 Max', ram, family, model, context=ctx, parallel=parallel, profile=profile)
                            a = p['args']
                            self.assertNotIn('--ram-experts-mib', a)
                            self.assertNotIn('--cold-q2-lut', a)
                            self.assertFalse('--basinkv' in a and '--kv' in a, (ram, family, profile, parallel, ctx, a))
                            flags_seen = [f for f, _ in P._iter_flag_groups(a)]
                            self.assertEqual(len(flags_seen), len(set(flags_seen)), flags_seen)


    def test_continuous_min_free_unknown_ram_and_snap16_scope(self):
        # Fix 5: continuous proportional default_min_free_mib matching Layer 1 C++ helper
        self.assertEqual(P.default_min_free_mib(8), 512)
        self.assertEqual(P.default_min_free_mib(16), 1024)
        self.assertEqual(P.default_min_free_mib(18), 1152)
        self.assertEqual(P.default_min_free_mib(24), 1536)
        self.assertIsNone(P.default_min_free_mib(32))
        self.assertIsNone(P.default_min_free_mib(0))

        p8 = self._plan('Apple M1', 8, 'qwen4', 'UD-IQ2_XS', context=8192, parallel=1)
        self.assertEqual(P.flag_value(p8['args'], '--conversation-cache-min-free-mib'), '512')
        p18 = self._plan('Apple M3 Pro', 18, 'qwen4', 'UD-IQ2_XS', context=8192, parallel=1)
        self.assertEqual(P.flag_value(p18['args'], '--conversation-cache-min-free-mib'), '1152')

        # Unknown RAM (ram_gb=0): regime='unknown' and no bogus RAM-sized flags
        p0 = self._plan('unknown chip', 0, 'qwen4', 'UD-IQ2_XS', context=32768, parallel=2)
        self.assertEqual(p0['regime'], 'unknown')
        for absent in ('--shared-prefix-mib', '--conversation-cache-min-free-mib', '--basinkv', '--ple-direct'):
            self.assertNotIn(absent, p0['args'])

        # Fix 8: --snap-dtype fp16 is scoped strictly to family='qwen4' (supports_snap16() == true)
        p_q36 = self._plan('Apple M4', 16, 'qwen36', 'UD-Q2_K_XL', context=16384, parallel=2)
        self.assertEqual(P.flag_value(p_q36['args'], '--batch-mtp'), 'auto')
        self.assertNotIn('--snap-dtype', p_q36['args'])
        p_q4 = self._plan('Apple M4', 16, 'qwen4', 'UD-IQ2_XS', context=16384, parallel=2)
        self.assertEqual(P.flag_value(p_q4['args'], '--batch-mtp'), 'auto')
        self.assertEqual(P.flag_value(p_q4['args'], '--snap-dtype'), 'fp16')

        # report_plan prints applied_args rather than skipped flags
        cfg = {'args': ['--metal-optimize', '--metal-memory', 'balanced', '--kv', 'fp16']}
        plan = P.apply_auto_profile(
            cfg, args('--family', 'qwen4'), {},
            info={'chip': 'Apple M4', 'ram_gb': 16, 'perf_cores': 4},
            family='qwen4', model='UD-IQ2_XS', model_spec=self.qwen4['UD-IQ2_XS'],
            context=32768, parallel=2,
        )
        lines = []
        P.report_plan(plan, lines.append)
        joined = '\n'.join(lines)
        self.assertNotIn('--basinkv', joined)
        self.assertNotIn('--kv nvfp4', joined)

    def test_recommend_linger_tier_boundaries(self):
        t16 = P.recommend_linger_tier(16)
        self.assertEqual((t16['tier'], t16['mode'], t16['context'], t16['parallel'], t16['kv'],
                          t16['basinkv_pool_mib'], t16['snap_dtype'], t16['conversation_cache_mib'],
                          t16['shared_prefix_mib'], t16['min_free_mib'], t16['swap_adaptive']),
                         ('<=18GB', 'linger-compact-batch2', 24576, 2, 'nvfp4', None, 'fp16', 512, 512, 1024, True))
        t18 = P.recommend_linger_tier(18)
        self.assertEqual((t18['tier'], t18['mode'], t18['parallel'], t18['kv'], t18['basinkv_pool_mib'],
                          t18['min_free_mib'], t18['swap_adaptive']),
                         ('<=18GB', 'linger-compact-batch2', 2, 'nvfp4', None, 1152, True))

        t24 = P.recommend_linger_tier(24)
        self.assertEqual((t24['tier'], t24['mode'], t24['context'], t24['parallel'], t24['kv'],
                          t24['basinkv_pool_mib'], t24['snap_dtype'], t24['shared_prefix_mib'], t24['min_free_mib'],
                          t24['swap_adaptive']),
                         ('24-36GB', 'linger-batch2', 32768, 2, 'nvfp4', None, 'fp16', 512, 1536, True))
        t32 = P.recommend_linger_tier(32)
        self.assertEqual((t32['tier'], t32['kv'], t32['basinkv_pool_mib'], t32['min_free_mib'], t32['swap_adaptive']),
                         ('24-36GB', 'nvfp4', None, 2560, False))

        for ram in (48, 64):
            t = P.recommend_linger_tier(ram)
            self.assertEqual((t['tier'], t['mode'], t['context'], t['parallel'], t['max_active_decode'],
                              t['decode_quantum'], t['kv'], t['kv_whole'], t['lossless'], t['snap_dtype'],
                              t['conversation_cache_mib'], t['shared_prefix_mib'], t['min_free_mib'],
                              t['swap_adaptive'], t['reasoning_budget_tokens']),
                             ('48-95GB', 'linger-lossless-batch4', 65536, 4, 4, 8, 'q8_0', True, True, None,
                              2048, 2048, 2560, False, 0))

        for ram in (96, 128, 256):
            t = P.recommend_linger_tier(ram)
            self.assertEqual((t['tier'], t['mode'], t['context'], t['parallel'], t['max_active_decode'],
                              t['decode_quantum'], t['kv'], t['kv_whole'], t['lossless'], t['snap_dtype'],
                              t['conversation_cache_mib'], t['shared_prefix_mib'], t['min_free_mib'],
                              t['swap_adaptive'], t['effort_position'], t['reasoning_budget_tokens']),
                             ('>=96GB', 'linger-flagship-batch8', 131072, 8, 8, 16, 'q8_0', True, True, None,
                              8192, 8192, 2560, False, 'start', 0))

    def test_setup_mac_qwen4_default_model_and_context_by_ram(self):
        from contextlib import ExitStack
        fam = M.S.QWEN4_FAMILIES['qwen4']
        cases = [
            (16.0, 'Apple M4', 'UD-IQ2_XS', 8192),
            (24.0, 'Apple M4', 'UD-IQ2_XS', 8192),
            (32.0, 'Apple M4 Pro', 'UD-Q3_K_XL', 32768),
            (48.0, 'Apple M4 Max', 'UD-Q4_K_XL', 32768),
            (64.0, 'Apple M4 Max', 'UD-Q4_K_XL', 32768),
            (96.0, 'Apple M5 Max', 'UD-Q4_K_XL', 131072),
            (256.0, 'Apple M5 Ultra', 'UD-Q4_K_XL', 131072),
        ]
        for ram_gb, chip, want_model, want_ctx in cases:
            with self.subTest(ram_gb=ram_gb), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                for i in range(1, M.S.model_shards(fam, want_model) + 1):
                    (root / M.S.model_file(fam, want_model, i)).write_bytes(b'fixture')
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(M, 'ROOT', new=root)
                patch(M.S, '_CONTROL_HOME', new=root)
                patch(M.S, 'feed_models_setup')
                patch(M, 'mac_configs', return_value=[])
                patch(M, 'mac_info', return_value={'chip': chip, 'ram_gb': ram_gb, 'macos': '26.0',
                                                   'arm64': True, 'clt': '/tools', 'perf_cores': 12, 'eff_cores': 4})
                patch(M.S, 'data_folder', return_value=(root, []))
                patch(M.S, 'free_gb', return_value=500.0)
                patch(M.S, 'pip_install')
                patch(M.S, 'llama_override', return_value=root / 'llama')
                patch(M, 'build_engine', return_value=root / 'strata-poly')
                patch(M.S, 'download', side_effect=AssertionError('download'))
                patch(M.S, 'done', return_value=True)
                patch(M.S, 'verify_sha256')
                patch(M.S, 'check_shards')
                patch(M.S, 'run')
                patch(M.S, 'find_in', return_value=None)
                patch(M.shutil, 'copyfile')
                patch(M.S, 'write_run_script', return_value=root / 'run.sh')
                patch(M, 'start', side_effect=AssertionError('start'))
                patch(P, 'read_headers', return_value=([qwen4_header(draft=True, has_ple=True)], None))
                for fn in ('say', 'ok', 'step', 'warn'):
                    patch(M.S, fn)

                rc = M.main(['--family', 'qwen4', '--gguf-dir', str(root), '--yes', '--no-start',
                             '--no-download-models', '--vision', 'no'])
                self.assertEqual(rc, 0)
                cfg_file = root / f'strata-{fam["tag"]}{want_model.lower()}.json'
                self.assertTrue(cfg_file.is_file(), f'expected {cfg_file.name}')
                cfg = json.loads(cfg_file.read_text(encoding='utf-8'))
                self.assertEqual(P.flag_value(cfg['args'], '--max-context'), str(want_ctx))

        for ram in (16, 18, 24, 32, 48, 64, 128):
            with self.subTest(ram_gb=ram):
                t = P.recommend_linger_tier(ram)
                self.assertEqual(t['effort_position'], 'start')
                self.assertEqual(t['reasoning_budget_tokens'], 0)

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_sh_reasoning_budget_default_and_override(self):
        import os
        import shutil
        import subprocess
        if not shutil.which('bash'):
            self.skipTest('bash unavailable')
        script = Path(__file__).resolve().parent / 'run-qwen4.sh'
        self.assertTrue(script.is_file(), f'missing launcher: {script}')
        subprocess.run(['bash', '-n', str(script)], check=True)
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / 'Qwen4-35B-A3B-00001-of-00002.gguf'
            model_file.write_bytes(b'GGUF')
            cache_dir = Path(td) / 'cache'

            def dry_run_cfg(*extra):
                env = {**os.environ, 'POLYSTRATA_TEST_RAM_GB': '16'}
                proc = subprocess.run(
                    ['bash', str(script), '--model', str(model_file), '--cache-dir', str(cache_dir),
                     '--dry-run', *extra],
                    capture_output=True, text=True, check=True, env=env,
                )
                marker = 'Config JSON ('
                idx = proc.stdout.index(marker)
                return json.loads(proc.stdout[proc.stdout.index('\n', idx) + 1:].strip())

            cfg_default = dry_run_cfg('--mode', 'linger')
            self.assertEqual(cfg_default['effort_position'], 'start')
            self.assertEqual(cfg_default['reasoning_budget_tokens'], 0)

            cfg_override = dry_run_cfg('--mode', 'linger', '--reasoning-budget', '2048')
            self.assertEqual(cfg_override['effort_position'], 'start')
            self.assertEqual(cfg_override['reasoning_budget_tokens'], 2048)

            bad = subprocess.run(
                ['bash', str(script), '--model', str(model_file), '--dry-run', '--reasoning-budget', '-1'],
                capture_output=True, text=True, env={**os.environ, 'POLYSTRATA_TEST_RAM_GB': '16'},
            )
            self.assertEqual(bad.returncode, 2)

    def test_apply_options_auto_kv_provenance_and_header_guard(self):
        opt = SimpleNamespace(metal_optimize=None, metal_memory=None, poly_kv=None,
                              attn_requant=None, prompt_cache=None, prompt_batch=None,
                              poly_profile=None)
        # Unmodified auto-generated --kv is ephemeral across reruns (drops back to default None).
        args = []
        old_auto = {'poly_auto_kv': True, 'args': ['--kv', 'q8_0'], 'args_written': ['--kv', 'q8_0']}
        P.apply_options(args, opt, old_auto, family='qwen4', ram_gb=16.0, parallel=1)
        self.assertIsNone(P.flag_value(args, '--kv', None))

        # User hand-edited --kv (differs from args_written) is preserved even when poly_auto_kv was True.
        args_edited = []
        old_edited = {'poly_auto_kv': True, 'args': ['--kv', 'fp16'], 'args_written': ['--kv', 'q8_0']}
        P.apply_options(args_edited, opt, old_edited, family='qwen4', ram_gb=16.0, parallel=1)
        self.assertEqual(P.flag_value(args_edited, '--kv', None), 'fp16')

        # Explicit non-auto --kv (poly_auto_kv=False) is preserved as before.
        args_explicit = []
        old_explicit = {'poly_auto_kv': False, 'args': ['--kv', 'q8_0'], 'args_written': ['--kv', 'q8_0']}
        P.apply_options(args_explicit, opt, old_explicit, family='qwen4', ram_gb=16.0, parallel=1)
        self.assertEqual(P.flag_value(args_explicit, '--kv', None), 'q8_0')

        # apply_auto_profile skips auto --kv when allow_auto_kv=False or header rejects q8_0 (key_length % 32 != 0).
        model_spec = M.S.family_models('qwen4')['UD-IQ2_XS']
        info = {'chip': 'Apple M4', 'ram_gb': 16.0, 'perf_cores': 4}
        cfg_disallowed = {'args': ['--metal-memory', 'balanced']}
        P.apply_auto_profile(cfg_disallowed, opt, {}, info=info, family='qwen4', model='UD-IQ2_XS',
                             model_spec=model_spec, context=8192, parallel=1, allow_auto_kv=False)
        self.assertIsNone(P.flag_value(cfg_disallowed['args'], '--kv', None))

        cfg_bad_hdr = {'args': ['--metal-memory', 'balanced']}
        bad_hdr = SimpleNamespace(
            metadata={'general.architecture': 'inkling2_loop',
                      'inkling2_loop.attention.key_length': 48,
                      'inkling2_loop.attention.value_length': 48},
            tensors=[],
        )
        P.apply_auto_profile(cfg_bad_hdr, opt, {}, info=info, family='qwen4', model='UD-IQ2_XS',
                             model_spec=model_spec, context=8192, parallel=1, headers=[bad_hdr])
        self.assertIsNone(P.flag_value(cfg_bad_hdr['args'], '--kv', None))

    def test_qwen4_nvfp4_and_fp4_validation_headers_estimates_and_rerun(self):
        def qwen4_hdr(*, dim=256, vdim=None, n_head=16, n_kv=2, draft=True):
            meta = {
                'general.architecture': 'qwen4exp',
                'qwen4exp.block_count': 41 if draft else 40,
                'qwen4exp.nextn_predict_layers': int(draft),
                'qwen4exp.attention.head_count': n_head,
                'qwen4exp.attention.head_count_kv': n_kv,
                'qwen4exp.attention.key_length': dim,
                'qwen4exp.attention.value_length': dim if vdim is None else vdim,
                'qwen4exp.ssm.state_size': 128,
                'qwen4exp.ssm.group_count': 16,
                'qwen4exp.ssm.time_step_rank': 32,
                'qwen4exp.ssm.inner_size': 4096,
            }
            names = [f'blk.{i}.attn_k.weight' if i % 4 == 3 or i == 40 else f'blk.{i}.attn_qkv_gate.weight'
                     for i in range(41 if draft else 40)]
            if draft:
                names.append('blk.40.nextn.eh_proj.weight')
            return SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])

        # 1) CLI validation & normalization (fp4 -> nvfp4)
        for fam in ('qwen4', 'qwen4-gsq', 'qwen4-gsq-swift'):
            for kv in ('nvfp4', 'fp4'):
                a = args('--family', fam, '--poly-kv', kv)
                self.assertTrue(P.requested(a))
                P.validate(a, M.MAC_POLY_FAMILIES)
                self.assertEqual(P.explicit_args(a), ['--kv', 'nvfp4'])
                cmd = []
                P.apply_options(cmd, a, {}, family=fam)
                self.assertEqual(P.flag_value(cmd, '--kv'), 'nvfp4')

        # Hand-edited saved JSON with --kv fp4 normalizes to --kv nvfp4 on rerun
        cmd_saved = []
        P.apply_options(cmd_saved, args('--family', 'qwen4'), {'args': ['--kv', 'fp4']}, family='qwen4')
        self.assertEqual(P.flag_value(cmd_saved, '--kv'), 'nvfp4')

        # Non-Qwen4 families reject --poly-kv nvfp4 and fp4
        for fam in ('qwen36', 'tiel', 'inkling', 'lfm25', 'qwen'):
            for kv in ('nvfp4', 'fp4'):
                with self.subTest(bad_family=fam, kv=kv):
                    with self.assertRaises(ValueError):
                        P.validate(args('--family', fam, '--poly-kv', kv), M.MAC_POLY_FAMILIES)

        # 2) GGUF header checks
        self.assertIsNone(P.kv_header_error([qwen4_hdr()], 'nvfp4'))
        self.assertIsNone(P.kv_header_error([qwen4_hdr()], 'fp4'))
        self.assertIsNone(P.kv_header_error([qwen4_hdr(dim=128, n_head=32, n_kv=2)], 'nvfp4'))
        for bad_hdrs in (
            [],
            [header()],                                       # qwen35moe (non-Qwen4)
            [inkling_header()],                               # inkling2_loop (non-Qwen4)
            [qwen4_hdr(dim=512)],                             # dim > 256
            [qwen4_hdr(dim=40)],                              # dim % 16 != 0
            [qwen4_hdr(dim=256, vdim=128)],                   # value_length != key_length
            [qwen4_hdr(n_head=34, n_kv=2)],                   # G = 17 > 16
            [qwen4_hdr(n_head=15, n_kv=2)],                   # n_head % n_kv != 0
        ):
            self.assertIsNotNone(P.kv_header_error(bad_hdrs, 'nvfp4'))
            self.assertIsNotNone(P.kv_header_error(bad_hdrs, 'fp4'))

        # 3) Exact NVFP4 memory estimates (576 B/token/layer for n_kv=2, head_dim=256)
        hdr = qwen4_hdr()
        est = P.estimate([hdr], 32768, kv='nvfp4', memory='balanced', parallel=1, draft=True)
        est_fp4 = P.estimate([hdr], 32768, kv='fp4', memory='balanced', parallel=1, draft=True)
        self.assertEqual(est, est_fp4)
        self.assertEqual(est['kv_format'], 'nvfp4')
        self.assertIsNone(est['reason'])
        self.assertEqual(est['attention_layers'], 11)
        self.assertEqual(est['kv_max_bytes'], 11 * 576 * 32768)
        self.assertEqual(est['kv_initial_bytes'], 11 * 576 * 4096)

        est_par = P.estimate([hdr], 32768, kv='nvfp4', memory='legacy', parallel=2, draft=False)
        self.assertEqual(est_par['attention_layers'], 10)
        self.assertEqual(est_par['sequence_count'], 3)
        self.assertEqual(est_par['kv_max_bytes'], 10 * 576 * 32768 * 3)
        self.assertEqual(est_par['kv_initial_bytes'], est_par['kv_max_bytes'])

        # Reject NVFP4 estimate on non-Qwen4 or invalid geometry
        self.assertIsNone(P.estimate([header()], 8192, kv='nvfp4')['kv_max_bytes'])
        self.assertIsNone(P.estimate([qwen4_hdr(dim=512)], 8192, kv='nvfp4')['kv_max_bytes'])

        # recommend_poly_args uses exact NVFP4 kv_max_bytes directly (no 544/1024 fp16 rescaling)
        plan = P.recommend_poly_args(
            {'chip': 'Apple M4', 'ram_gb': 64.0, 'perf_cores': 4},
            family='qwen4', model='UD-IQ2_XS',
            model_spec=M.S.family_models('qwen4')['UD-IQ2_XS'],
            context=32768, parallel=1, draft=True, estimate=est,
        )
        self.assertAlmostEqual(plan['kv_q8_max_gb'], round(est['kv_max_bytes'] / (1 << 30), 3), places=3)


if __name__ == '__main__':
    unittest.main()
