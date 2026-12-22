"""CPU-only regression for opt-in reasoning recovery: python -m unittest serve.test_reasoning_loop_recovery."""
import tempfile
import threading
import unittest
from itertools import islice
from pathlib import Path

from serve.server import (Service, ByteTokenizer, MockEngine, HIGH_EFFORT, LOOP_HESITATION_THRESHOLD,
                          LOOP_WRAP_CHECK_EVERY, REASONING_WRAP_UP, focused_recovery_prompt, model_settings,
                          reasoning_hesitation_score, reasoning_repeat_coverage, run_config)


ACTION_STUBS = "\n\n".join([
    "Let me run.", "Let me write it.", "Executing now.", "Let me do it.",
    "I'll run the debug command.", "Let me write it.", "OK.", "Let me execute.",
    "Let me do it.", "I'll run.", "Writing the command.", "Let me execute.",
    "OK.", "Let me do it.", "I'll run the debug.", "Let me write it.",
    "Executing.", "Let me do it.", "OK.", "Let me run the command.",
])
HESITATION_LOOP = (ACTION_STUBS + "\n\n") * 32


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts, *, burst_size=1):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.burst_size = burst_size
        self.calls = []
        self.sampling_calls = []
        self.sampling_objects = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        tokens = super().generate(ids, max_new, sampling, cancel, **kwargs)
        if self.burst_size == 1:
            yield from tokens
        else:
            while burst := tuple(islice(tokens, self.burst_size)):
                yield burst


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(self.loop), .9)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_user_instruction_is_never_rewritten(self):
        ids = self.tok.encode('<|im_start|>user\n' + HIGH_EFFORT, parse_special=True)
        self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

    def test_preserves_task_and_exact_generated_tokens(self):
        generated = self.tok.encode('中文 partially checked code', parse_special=False)
        prompt = focused_recovery_prompt(self.tok, self.ids, generated)
        self.assertEqual(prompt[-len(generated):], generated)
        self.assertIn('Solve this unchanged task', self.tok.decode(prompt))
        self.assertNotIn('</think>', self.tok.decode(prompt))

    def run_case(self, enabled):
        engine = RecordingEngine(self.tok, [self.loop,
            'I have verified the solution.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = enabled
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        return engine, events

    def test_old_explicit_sampler_recovers_without_mutating_request(self):
        engine = RecordingEngine(self.tok, [self.loop,
            'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        request = {'temperature': .2, 'presence_penalty': 0, 'top_p': .95, 'top_k': 64, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[1]['top_k'], 64)      # a client's top_k and top_p are never touched
        self.assertEqual(engine.sampling_calls[1]['top_p'], .95)
        self.assertEqual(engine.sampling_calls[1]['seed'], request['seed'])
        self.assertEqual(request['temperature'], .2)
        self.assertEqual(request['presence_penalty'], 0)

    def test_frozen_cohort_sampler_is_unchanged_during_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 1.5, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, sampler, threading.Event()))
        self.assertEqual(len(engine.sampling_objects), 2)
        self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
        self.assertIs(engine.sampling_objects[1], sampler)

    def test_a_lower_top_p_and_top_k_are_never_raised_or_lowered(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "recover"
        list(service.run(self.ids, True, [], 40000, {'temperature': 0, 'top_p': .5, 'top_k': 5}, threading.Event()))
        self.assertEqual((engine.sampling_calls[1]['top_p'], engine.sampling_calls[1]['top_k']), (.5, 5))
        self.assertEqual((engine.sampling_calls[1]['temperature'], engine.sampling_calls[1]['presence_penalty']), (1.0, 1.5))

    def test_the_splice_keeps_a_literal_think_tag_as_text(self):
        """#537: the prompt is spliced as token ids, never decoded and encoded again."""
        from serve.frontend import THINK_TAGS
        head = '<|im_start|>system\n' + HIGH_EFFORT
        marked = self.tok.encode(head + '<|im_end|>\n<|im_start|>user\nquote ' + THINK_TAGS['</think>'] +
                                 ' please<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        spliced = focused_recovery_prompt(self.tok, marked, [])
        tail = marked[len(self.tok.encode(head, parse_special=True)):]
        self.assertEqual(spliced[-len(tail):], tail)             # everything after the sentence is the same ids
        self.assertNotEqual(spliced, marked)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine = RecordingEngine(self.tok, ['9^104 = ' + '58747693387' * 3000])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 5000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_disabled_is_one_pass(self):
        engine, events = self.run_case(False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_default_single_token_guard_does_not_detect_passage_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(service.repeat_stop_tokens, 256)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertFalse(any(e.kind == 'content' for kind, e in events if kind == 'event'))

    def test_recovery_is_once_and_never_extends_output_limit(self):
        engine = RecordingEngine(self.tok, [self.loop, self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_repeated_final_text_does_not_change_sampler_or_prompt(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_missing_native_high_hint_skips_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        ids = self.tok.encode('<|im_start|>user\nTask<|im_end|>\n', parse_special=True)
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Unused'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nAnswer.'])
        engine.batch = 2
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], .25)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})

    def test_natural_answer_with_shared_budget_and_preserved_prefix(self):
        engine, events = self.run_case(True)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        head_size = len(focused_recovery_prompt(self.tok, self.ids, []))
        retained = engine.calls[1][0][head_size:]
        self.assertEqual(retained, self.tok.encode(self.loop)[:len(retained)])
        self.assertEqual(engine.calls[1][1], 40000 - len(retained))
        self.assertNotIn('</think>', self.tok.decode(engine.calls[1][0]))

    def test_wrap_config_and_legacy_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'strata-test.json'
            path.write_text('{"reasoning_loop_recovery": "wrap"}', encoding='utf-8')
            self.assertEqual(model_settings(run_config(path))['reasoning_loop_recovery'], 'wrap')
        self.assertIs(model_settings({})['reasoning_loop_recovery'], False)
        for value, expected in ((False, False), ('stop', 'stop'), ('recover', 'recover'), (True, 'recover')):
            with self.subTest(value=value):
                self.assertEqual(model_settings({'reasoning_loop_recovery': value})['reasoning_loop_recovery'], expected)
        for value in (None, 0, 'retry', 'WRAP'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'reasoning_loop_recovery'):
                model_settings({'reasoning_loop_recovery': value})

    def test_hesitation_score_detects_varied_and_single_word_stubs(self):
        for text in (ACTION_STUBS, 'Wait.\n' * 16, 'OK.\nWait.\nHmm.\n' * 8):
            with self.subTest(text=text[:32]):
                self.assertGreaterEqual(reasoning_hesitation_score(text), LOOP_HESITATION_THRESHOLD)

    def test_hesitation_score_ignores_structured_lines(self):
        cases = {
            'numbered': '\n'.join(f'{i}. Check the build' for i in range(1, 25)),
            'plus bullets': '+ Repeat the baseline test\n+ Record the baseline results\n' * 9,
            'JSON strings': '[\n' + '"Wait.",\n' * 24 + '"OK."\n]',
            'JSON literals': '[\n' + 'true,\nfalse,\nnull,\n' * 9 + 'true\n]',
            'source code': 'x = compute(val[0])\n' * 24,
            'closed fence': '```sh\n' + 'git status\ngit diff\n' * 9 + '```',
            'open fence': '~~~sh\n' + 'git status\ngit diff\n' * 9,
            'indented code': '    git status\n    git diff\n' * 9,
            'only 14 short prose lines': 'Let me run.\n' * 14 + '+ Check the build\n1. Record the result',
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertEqual(reasoning_hesitation_score(text), 0.0)
        self.assertEqual(reasoning_hesitation_score('Let me run.\n' * 15 + '+ Check the build'), 1.0)

    def test_hesitation_score_looks_for_repeats_only_in_recent_prose(self):
        topics = ('logs', 'build', 'tests', 'output')
        prose = '\n'.join(f'Check {first} and then review {second}.' for first in topics for second in topics)
        self.assertEqual(reasoning_hesitation_score(prose), 0.0)
        self.assertEqual(reasoning_hesitation_score(prose + '\n\n' + prose), 0.0)

    def wrap_service(self, scripts, *, batch=0, burst_size=1):
        engine = RecordingEngine(self.tok, scripts, burst_size=burst_size)
        engine.batch = batch
        service = Service(engine, self.tok, None)
        service.apply_settings(model_settings({'reasoning_loop_recovery': 'wrap', 'answer_room': False}))
        return service, engine

    def test_wrap_cuts_the_engine_at_the_first_match_and_reports_both_scores(self):
        # A Qwen4-style prompt without the Qwen3.8 high-effort string. The first pass alone would hit the cap.
        ids = self.tok.encode('<|im_start|>user\nDebug the parser<|im_end|>\n<|im_start|>assistant\n<think>\n',
                              parse_special=True)
        sampler = {'temperature': 0.6, 'presence_penalty': 0.0}
        original_sampler = sampler.copy()
        cap, cut_at = 2048, 2 * LOOP_WRAP_CHECK_EVERY
        prefix = self.tok.encode(HESITATION_LOOP)[:cut_at]
        closing = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        for batch, burst_size in ((0, 1), (2, 37)):
            with self.subTest(batch=batch):
                service, engine = self.wrap_service([HESITATION_LOOP, 'Final answer after wrap.',
                                                     'Thinking.\n</think>\nAnother answer.'],
                                                    batch=batch, burst_size=burst_size)
                service.api_monitor = bool(batch)  # status must also work without the trace
                trace = service.begin_request('/v1/chat/completions', {})
                events = list(service.run(ids, True, [], cap, sampler, threading.Event()))
                self.assertEqual(engine.calls, [(ids, cap), (ids + prefix + closing, cap - cut_at - len(closing))])
                self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
                self.assertEqual(events[-1][1]['finish'], 'stop')
                self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
                self.assertEqual(engine.sampling_calls[0], engine.sampling_calls[1])
                self.assertEqual(sampler, original_sampler)
                content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
                self.assertEqual(content, 'Final answer after wrap.')
                score = service.status['reasoning_hesitation_score']
                self.assertGreaterEqual(score, LOOP_HESITATION_THRESHOLD)
                records = [service.status, service.history[-1]]
                if trace is not None:
                    records.append(trace)
                for record in records:
                    self.assertEqual(record['reasoning_recoveries'], 1)
                    self.assertEqual(record['reasoning_repeat_coverage'], 0.0)
                    self.assertEqual(record['reasoning_hesitation_score'], score)
                service.begin_request('/v1/chat/completions', {})
                list(service.run(ids, True, [], cap, sampler, threading.Event()))
                self.assertEqual(service.status['reasoning_recoveries'], 0)
                self.assertIsNone(service.status.get('reasoning_hesitation_score'))
                service.apply_settings(model_settings({'answer_room': False}))
                service.begin_request('/v1/chat/completions', {})
                list(service.run(ids, True, [], cap, sampler, threading.Event()))
                self.assertNotIn('reasoning_hesitation_score', service.status)
                self.assertNotIn('reasoning_repeat_coverage', service.status)

    def test_wrap_prevents_a_later_natural_answer_from_the_first_pass(self):
        service, _ = self.wrap_service([HESITATION_LOOP[:512] + '\n</think>\nOld answer.', 'New answer.'])
        events = list(service.run(self.ids, True, [], 2048, {}, threading.Event()))
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'New answer.')

    def test_wrap_uses_passage_repetition_to_transition_to_a_tool_call(self):
        call = '<tool_call>\n<function=lookup>\n<parameter=query>\nparser\n</parameter>\n</function>\n</tool_call>'
        tools = [{'name': 'lookup', 'input_schema': {'type': 'object', 'properties': {'query': {'type': 'string'}}}}]
        service, engine = self.wrap_service([self.loop, call])
        events = list(service.run(self.ids, True, tools, 8192, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        calls = [ev.call for kind, ev in events if kind == 'event' and ev.kind == 'tool_call']
        self.assertEqual([call.name for call in calls], ['lookup'])
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.status['reasoning_repeat_coverage'], 0.25)
        self.assertEqual(service.status['reasoning_hesitation_score'], 0.0)

    def test_wrap_does_not_report_recovery_when_there_is_no_room_to_continue(self):
        service, engine = self.wrap_service([HESITATION_LOOP])
        cap = 2 * LOOP_WRAP_CHECK_EVERY
        events = list(service.run(self.ids, True, [], cap, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        self.assertIsNone(service.status.get('reasoning_hesitation_score'))


if __name__ == '__main__':
    unittest.main()
