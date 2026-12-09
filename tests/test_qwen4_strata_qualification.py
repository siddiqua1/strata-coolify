"""Offline unit tests for scripts/qualify-qwen4-strata.py.

No credentials, network, GPU, model preparation, or service commands are used.
The real pack tokenizer/template are not needed here: `build_document` accepts
the tokenizer and renderer as seams, so the tests exercise the budget, depth,
count-contract, truncation, degeneration, decoder-evidence and redaction logic.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib import error, request


SPEC = importlib.util.spec_from_file_location(
    "qualify_qwen4_strata",
    Path(__file__).resolve().parents[1] / "scripts" / "qualify-qwen4-strata.py")
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)


class FakeTokenizer:
    """A deterministic, deliberately non-BPE tokenizer (one token per two chars)."""

    def __init__(self, divisor=2):
        self.divisor = divisor
        self.calls = 0

    def encode(self, text, parse_special=True):
        self.calls += 1
        if not text:
            return []
        return [0] * max(1, len(text) // self.divisor)


def render(messages, kwargs):
    return ("<|im_start|>user\n" + messages[0]["content"]
            + "<|im_end|>\n<|im_start|>assistant\n")


class DocumentTests(unittest.TestCase):
    def make(self, context=8192, fraction=0.5, reply=128, margin=64, seed=7):
        tokenizer = FakeTokenizer()
        document = q.build_document(
            tokenizer, render, context=context, fraction=fraction,
            reply_tokens=reply, margin=margin, seed=seed, label="TEST",
            template_kwargs={"reasoning_effort": "low", "_mode": "low"})
        return tokenizer, document

    def test_budget_uses_real_rendered_token_count_not_chars_over_four(self):
        tokenizer, document = self.make()
        self.assertEqual(document["window_tokens"], 4096)
        self.assertEqual(document["prompt_budget"], 3904)
        self.assertEqual(document["prompt_tokens"],
                         len(tokenizer.encode(document["rendered_prompt"], parse_special=True)))
        self.assertLessEqual(document["prompt_tokens"] + 128 + 64, document["window_tokens"])
        self.assertTrue(q._budget_ok(document))
        # One token per two characters: a characters/4 estimate would be wrong.
        self.assertNotEqual(document["prompt_tokens"], len(document["rendered_prompt"]) // 4)

    def test_full_fraction_budget_and_frozen_prompt_hash(self):
        tokenizer, document = self.make(context=8192, fraction=1.0)
        self.assertEqual(document["window_tokens"], 8192)
        self.assertEqual(document["prompt_budget"], 8000)
        self.assertTrue(q._budget_ok(document))
        self.assertEqual(document["rendered_prompt_sha256"],
                         q.sha256_text(document["rendered_prompt"]))
        self.assertEqual(document["user_document_sha256"],
                         q.sha256_text(document["user_document"]))
        self.assertEqual(document["prompt_tokens"],
                         len(tokenizer.encode(document["rendered_prompt"], parse_special=True)))

    def test_needles_are_unique_and_near_ten_fifty_ninety_percent(self):
        _, document = self.make()
        self.assertEqual(len(set(document["needles"])), 3)
        for needle in document["needles"]:
            self.assertEqual(document["rendered_prompt"].count(needle), 1)
            self.assertIn('EXACT NEEDLE CODE: "%s"' % needle, document["user_document"])
        for actual, target in zip(document["needle_token_fractions"],
                                  document["needle_depths_target"]):
            self.assertAlmostEqual(actual, target, delta=q.NEEDLE_DEPTH_TOLERANCE)
        self.assertLess(document["needle_token_fractions"][0], 0.3)
        self.assertGreater(document["needle_token_fractions"][2], 0.7)

    def test_over_budget_document_is_rejected(self):
        _, document = self.make()
        broken = dict(document)
        broken["prompt_tokens"] = broken["window_tokens"]
        self.assertFalse(q._budget_ok(broken))
        with self.assertRaises(q.QualificationError):
            q._validate_document(broken, "broken")

    def test_fixture_validation_rejects_hash_needle_and_budget_mismatches(self):
        _, document = self.make()
        q._validate_document(document, "ok")
        cases = []

        broken = dict(document, rendered_prompt_sha256="0" * 64)
        cases.append(broken)
        broken = dict(document, needles=[document["needles"][0]] * 3)
        cases.append(broken)
        broken = dict(document, prompt_tokens=document["window_tokens"])
        cases.append(broken)
        broken = dict(document, prompt_budget=document["prompt_budget"] + 1)
        cases.append(broken)
        for broken in cases:
            with self.subTest(broken=list(broken)[:3]), self.assertRaises(q.QualificationError):
                q._validate_document(broken, "broken")

    def test_small_window_is_rejected(self):
        with self.assertRaises(q.QualificationError):
            q.build_document(FakeTokenizer(), render, context=2048, fraction=0.5,
                             reply_tokens=256, margin=256, seed=1, label="SMALL",
                             template_kwargs={"reasoning_effort": "low", "_mode": "low"})


class NeedleTests(unittest.TestCase):
    def test_exact_json_array_requires_order_and_all_values(self):
        needles = ["NEEDLE_A_1", "NEEDLE_B_2", "NEEDLE_C_3"]
        self.assertTrue(q.validate_needles(json.dumps(needles), needles))
        self.assertTrue(q.validate_needles("```json\n%s\n```" % json.dumps(needles), needles))
        for text in ('["NEEDLE_C_3","NEEDLE_B_2","NEEDLE_A_1"]',
                     '["NEEDLE_A_1","NEEDLE_B_2"]',
                     '{"values":["NEEDLE_A_1","NEEDLE_B_2","NEEDLE_C_3"]}',
                     '["NEEDLE_A_1","NEEDLE_B_2","NEEDLE_C_3","extra"]'):
            with self.subTest(text=text):
                self.assertFalse(q.validate_needles(text, needles))

    def test_invalid_json_is_a_qualification_error(self):
        with self.assertRaises(q.QualificationError):
            q.validate_needles("not json", ["a", "b", "c"])


class CountContractTests(unittest.TestCase):
    def make_document(self):
        return {"prompt_tokens": 1000, "needles": ["A", "B", "C"]}

    def result(self, prompt=1000, completion=10, finish="stop", content='["A","B","C"]'):
        return {"content": content, "reasoning_content": "thinking",
                "finish_reason": finish, "usage": {"prompt_tokens": prompt,
                                                  "completion_tokens": completion},
                "start": 1.0, "first_semantic": 1.5, "last_semantic": 2.0, "end": 2.5}

    def test_prompt_count_must_match_prepared_count_exactly(self):
        document = self.make_document()
        good = q.validate_retrieval_result(self.result(), document)
        self.assertTrue(good["passed"])
        self.assertTrue(good["prompt_token_count_matches"])
        for prompt in (999, 1001):
            bad = q.validate_retrieval_result(self.result(prompt=prompt), document)
            self.assertFalse(bad["passed"])
            self.assertFalse(bad["prompt_token_count_matches"])

    def test_length_finish_is_truncation_and_fails(self):
        document = self.make_document()
        bad = q.validate_retrieval_result(self.result(finish="length"), document)
        self.assertFalse(bad["passed"])
        self.assertTrue(bad["truncated"])
        self.assertFalse(bad["gates"]["completed_without_truncation"])

    def test_missing_or_zero_completion_tokens_fail(self):
        document = self.make_document()
        for completion in (0, None):
            result = self.result(completion=completion)
            if completion is None:
                result["usage"].pop("completion_tokens", None)
            bad = q.validate_retrieval_result(result, document)
            self.assertFalse(bad["passed"])

    def test_bad_final_content_and_empty_output_fail(self):
        document = self.make_document()
        for content in ("", "not json", '["A","B"]', '["A","C","B"]'):
            with self.subTest(content=content):
                bad = q.validate_retrieval_result(self.result(content=content), document)
                self.assertFalse(bad["passed"])
                self.assertFalse(bad["exact_needles_match"])

    def test_reasoning_tags_in_final_content_are_not_separated(self):
        document = self.make_document()
        bad = q.validate_retrieval_result(
            self.result(content='<think>reason</think>["A","B","C"]'), document)
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["reasoning_separated"])

    def test_degenerate_text_is_flagged(self):
        self.assertFalse(q.generation_sanity(" \n\t")["passed"])
        repeated = q.generation_sanity("alpha beta gamma delta epsilon zeta " * 10)
        self.assertFalse(repeated["passed"])
        self.assertTrue(repeated["excessive_repeated_six_word_shingles"])
        self.assertTrue(q.generation_sanity(
            "Independent validation records a short archival note.")["passed"])

    def test_usage_normalization_rejects_booleans_and_negatives(self):
        self.assertIsNone(q.normalize_usage({"prompt_tokens": True, "completion_tokens": 1}))
        self.assertIsNone(q.normalize_usage({"prompt_tokens": -1, "completion_tokens": 1}))
        usage = q.normalize_usage({"prompt_tokens": 10, "completion_tokens": 2,
                                  "prompt_tokens_details": {"cached_tokens": 8},
                                  "completion_tokens_details": {"reasoning_tokens": 1}})
        self.assertEqual(usage["cached_tokens"], 8)
        self.assertEqual(usage["reasoning_tokens"], 1)


class DecoderEvidenceTests(unittest.TestCase):
    @staticmethod
    def slots(value, state="decoding", ids=range(4)):
        return [{"id": slot, "state": state, "generated": value + slot} for slot in ids]

    def test_admission_or_reading_is_not_four_decoders(self):
        window = q.FourDecoderWindow()
        window.observe(1.0, self.slots(1, state="reading"))
        window.observe(2.0, self.slots(2, state="reading"))
        report = window.report()
        self.assertFalse(report["valid_rate"])
        self.assertIsNone(report["first_timestamp"])
        self.assertEqual(report["unavailable_reason"], "no_four_decoded_slot_snapshot")
        self.assertEqual(q.processing_slots([
            {"id": slot, "is_processing": True} for slot in range(4)]), 4)

    def test_four_decoding_counters_prove_a_real_window(self):
        window = q.FourDecoderWindow()
        window.observe(10.0, self.slots(10))
        window.observe(11.5, self.slots(50))
        report = window.report()
        self.assertTrue(report["valid_rate"])
        self.assertEqual(report["token_delta"], 160)
        self.assertEqual(report["span_seconds"], 1.5)
        self.assertEqual(report["tokens_per_second"], 160 / 1.5)
        self.assertEqual(report["per_slot_token_deltas"], {0: 40, 1: 40, 2: 40, 3: 40})
        self.assertEqual(report["counter_source"],
                         "metrics.live.slots[].generated while state == decoding")
        self.assertTrue(report["prefill_excluded"])

    def test_real_metrics_slot_key_proves_a_window(self):
        window = q.FourDecoderWindow()
        first = [{"slot": slot, "state": "decoding", "generated": 10 + slot,
                  "prompt_tokens": 100 + slot} for slot in range(4)]
        second = [{"slot": slot, "state": "decoding", "generated": 50 + slot,
                   "prompt_tokens": 100 + slot} for slot in range(4)]
        window.observe(10.0, first)
        window.observe(11.5, second)
        report = window.report()
        self.assertTrue(report["valid_rate"])
        self.assertEqual(report["token_delta"], 160)
        self.assertEqual(report["per_slot_token_deltas"], {0: 40, 1: 40, 2: 40, 3: 40})
        self.assertEqual(report["last_prompt_tokens"], {0: 100, 1: 101, 2: 102, 3: 103})

    def test_stalled_slot_cannot_count_as_four_decoders(self):
        window = q.FourDecoderWindow()
        window.observe(10.0, self.slots(10))
        window.observe(11.5, [
            {"id": 0, "state": "decoding", "generated": 10},
            {"id": 1, "state": "decoding", "generated": 50},
            {"id": 2, "state": "decoding", "generated": 50},
            {"id": 3, "state": "decoding", "generated": 50},
        ])
        report = window.report()
        self.assertFalse(report["valid_rate"])
        self.assertEqual(report["unavailable_reason"], "a_slot_made_no_progress")
        self.assertEqual(report["per_slot_token_deltas"], {0: 0, 1: 39, 2: 38, 3: 37})
        self.assertIsNone(report["tokens_per_second"])

    def test_three_slots_cannot_prove_four_decoders(self):
        window = q.FourDecoderWindow()
        window.observe(1.0, self.slots(10, ids=range(3)))
        window.observe(2.5, self.slots(50, ids=range(3)))
        report = window.report()
        self.assertFalse(report["valid_rate"])
        self.assertEqual(report["unavailable_reason"], "no_four_decoded_slot_snapshot")

    def test_regression_and_changed_ids_invalidate(self):
        for counters, reason in (
                ([{"id": 0, "state": "decoding", "generated": 10},
                  {"id": 1, "state": "decoding", "generated": 30},
                  {"id": 2, "state": "decoding", "generated": 30},
                  {"id": 3, "state": "decoding", "generated": 30}], "generated_counter_regressed"),
                (self.slots(30, ids=range(1, 5)), "slot_ids_changed")):
            with self.subTest(reason=reason):
                window = q.FourDecoderWindow()
                window.observe(1.0, self.slots(1))
                window.observe(3.0, self.slots(21))
                window.observe(4.0, counters)
                window.observe(10.0, self.slots(200))
                report = window.report()
                self.assertFalse(report["valid_rate"])
                self.assertEqual(report["unavailable_reason"], reason)
                self.assertEqual(report["last_timestamp"], 3.0)

    def test_minimum_span_and_delta_boundaries(self):
        for span, increment, reason in ((0.99, 8, "window_span_below_1_second"),
                                        (1.0, 7, "observed_token_delta_below_32"),
                                        (1.0, 8, None)):
            with self.subTest(span=span, increment=increment):
                window = q.FourDecoderWindow()
                window.observe(0.0, self.slots(1))
                window.observe(span, self.slots(1 + increment))
                report = window.report()
                self.assertEqual(report["valid_rate"], reason is None)
                self.assertEqual(report["unavailable_reason"], reason)


class EngineGateTests(unittest.TestCase):
    def snapshot(self):
        return {
            "models": {"id": "qwen4-35b-a3b-balanced", "context": 262144},
            "status": {"concurrency": {"serving": 4}},
            "slots": [{"id": slot, "n_ctx": 262144} for slot in range(4)],
            "metrics": {"parallel": 4},
            "engine": {"engine": "strata-q4-lite-serve-0",
                       "version": "strata-q4-lite-serve-0",
                       "batch_slots": 4, "max_context": 262144,
                       "vram_experts": 5961, "host_experts": 4279},
        }

    def expected(self):
        return {"engine_version": "strata-q4-lite-serve-0", "kv": None, "batch_slots": 4,
                "context": 262144, "experts": 10240}

    def test_expected_runtime_engine_facts_all_gate(self):
        gates = q._server_gates(self.snapshot(), require_four=True,
                                expected=self.expected())
        self.assertTrue(gates["server_context_at_least_target"])
        self.assertTrue(gates["slots_advertise_at_least_target"])
        self.assertNotIn("engine_kv_matches", gates)
        self.assertTrue(all(gates.values()), gates)

    def test_explicit_kv_and_legacy_experts_gate_when_configured(self):
        snapshot = self.snapshot()
        snapshot["engine"] = {"engine": "0.1.74", "version": "0.1.74", "kv": "q4_0",
                              "batch_slots": 4, "context": 262144, "experts": 10240,
                              "expert_slots": 7054}
        expected = {"engine_version": "0.1.74", "kv": "q4_0", "batch_slots": 4,
                    "context": 262144, "experts": 10240}
        gates = q._server_gates(snapshot, require_four=True, expected=expected)
        self.assertTrue(gates["engine_kv_matches"])
        self.assertTrue(all(gates.values()), gates)
        snapshot["engine"]["kv"] = "fp16"
        failed = q._server_gates(snapshot, require_four=True, expected=expected)
        self.assertFalse(failed["engine_kv_matches"])
        self.assertFalse(all(failed.values()), failed)

    def test_wrong_engine_version_experts_context_or_batch_fails(self):
        for key, value in (("version", "0.1.74"), ("max_context", 131072),
                           ("batch_slots", 2), ("vram_experts", 0)):
            with self.subTest(key=key):
                snapshot = self.snapshot()
                snapshot["engine"][key] = value
                gates = q._server_gates(snapshot, require_four=True,
                                        expected=self.expected())
                self.assertFalse(all(gates.values()), gates)


class ReuseEvidenceTests(unittest.TestCase):
    @staticmethod
    def results(cached=96, prompt=100):
        return [{"usage": {"prompt_tokens": prompt, "cached_tokens": cached}}
                for _ in range(4)]

    def test_near_full_reuse_requires_passing_requests_and_bounded_cached_tokens(self):
        passed = [{"passed": True} for _ in range(4)]
        reuse = q.prompt_reuse_evidence(self.results(), passed)
        self.assertTrue(reuse["all_four_near_full_prompt_reuse"])
        self.assertFalse(reuse["cold"])
        for cached in (0, 101):
            with self.subTest(cached=cached):
                self.assertFalse(q.prompt_reuse_evidence(
                    self.results(cached=cached), passed)["all_four_near_full_prompt_reuse"])
        one_failed = [{"passed": True}, {"passed": True}, {"passed": False}, {"passed": True}]
        self.assertFalse(q.prompt_reuse_evidence(
            self.results(), one_failed)["all_four_near_full_prompt_reuse"])

    def test_cold_is_measured_from_zero_cached_tokens_not_round_order(self):
        passed = [{"passed": True} for _ in range(4)]
        self.assertTrue(q.prompt_reuse_evidence(self.results(cached=0), passed)["cold"])
        self.assertFalse(q.prompt_reuse_evidence(self.results(cached=1), passed)["cold"])


class SlotPromptMappingTests(unittest.TestCase):
    EXPECTED = [129616, 129616, 129619, 129621]

    def test_exact_mapping(self):
        mapping = q.normalize_slot_prompt_tokens(
            {0: 129616, 1: 129616, 2: 129619, 3: 129621}, self.EXPECTED)
        self.assertTrue(mapping["matched"])
        self.assertEqual(mapping["bootstrap_adjustments"], [])
        self.assertEqual(mapping["mapping_mode"], "exact")

    def test_one_bgen_first_sample_bootstrap_is_normalized_exactly(self):
        # E06 raw warm mapping: slot 2 reports prepared 129616 plus one
        # promoted solo-leg token. This is the observed E06 case, not a global
        # engine guarantee; the gate still accepts only a single +1.
        mapping = q.normalize_slot_prompt_tokens(
            {0: 129621, 1: 129619, 2: 129617, 3: 129616}, self.EXPECTED)
        self.assertTrue(mapping["matched"])
        self.assertEqual(mapping["mapping_mode"], "single_bgen_first_sample_bootstrap")
        self.assertEqual(mapping["normalized"], {0: 129621, 1: 129619, 2: 129616, 3: 129616})
        self.assertEqual(mapping["bootstrap_adjustments"][0]["tokens"], 1)
        self.assertIn("list(ids) + out", mapping["bootstrap_adjustments"][0]["source"])

    def test_two_bootstraps_or_two_token_extra_is_rejected(self):
        cases = (
            {0: 129617, 1: 129617, 2: 129619, 3: 129621},
            {0: 129618, 1: 129616, 2: 129619, 3: 129621},
            {0: 129616, 1: 129615, 2: 129619, 3: 129621},
        )
        expected = [129616, 129616, 129619, 129621]
        for observed in cases:
            with self.subTest(observed=observed):
                mapping = q.normalize_slot_prompt_tokens(observed, expected)
                self.assertFalse(mapping["matched"])

    def test_missing_or_noninteger_counts_reject(self):
        for observed in ({}, {0: 129616, 1: 129616, 2: 129619},
                         {0: "129616", 1: 129616, 2: 129619, 3: 129621}):
            with self.subTest(observed=observed):
                self.assertFalse(q.normalize_slot_prompt_tokens(
                    observed, self.EXPECTED)["matched"])


class SoakGateTests(unittest.TestCase):
    @staticmethod
    def snapshot():
        return {
            "models": {"id": "qwen4-35b-a3b-balanced", "context": 262144},
            "status": {"concurrency": {"serving": 4}},
            "slots": [{"id": slot, "n_ctx": 262144} for slot in range(4)],
            "metrics": {"parallel": 4},
            "engine": {"version": "strata-q4-lite-serve-0", "batch_slots": 4,
                       "max_context": 262144, "vram_experts": 5961,
                       "host_experts": 4279},
        }

    @staticmethod
    def fixture():
        return {"documents": {"soak": [
            {"rendered_prompt_sha256": "doc-%d" % index, "prompt_tokens": 100 + index}
            for index in range(4)]}}

    @staticmethod
    def round_(index, cold):
        return {
            "round_index": index, "cold": cold, "requests_passed": True,
            "batch_wall_seconds": 1.0,
            "requests": [{"validation": {"prompt_token_count_matches": True,
                                         "exact_needles_match": True,
                                         "truncated": False}} for _ in range(4)],
            "all_four_near_full_prompt_reuse": True,
            "four_decoders_observed": True,
            "slots_match_soak_documents": True,
        }

    def args(self, *extra):
        return q.arguments(["soak", "--base-url", "http://127.0.0.1:18081/v1", *extra])

    def test_default_soak_requires_six_complete_warm_rounds_and_warm_proof(self):
        rounds = [self.round_(0, True)] + [self.round_(index, False) for index in range(1, 7)]
        with mock.patch.object(q, "_server_snapshot", return_value=self.snapshot()), \
                mock.patch.object(q, "_concurrent_round", side_effect=rounds):
            report = q.run_soak(None, self.args(), self.fixture(), "model")
        self.assertTrue(report["soak_complete"])
        self.assertTrue(report["gates"]["warm_rounds_completed_equals_target"])
        self.assertTrue(report["gates"]["all_warm_rounds_near_full_prompt_reuse"])
        self.assertTrue(report["gates"]["all_warm_rounds_slots_match_soak_documents"])

    def test_partially_cached_round_zero_is_transitional_not_warm(self):
        rounds = [dict(self.round_(0, False), cached_values=[0, 0, 96, 96])]
        rounds += [self.round_(index, False) for index in range(1, 7)]
        with mock.patch.object(q, "_server_snapshot", return_value=self.snapshot()), \
                mock.patch.object(q, "_concurrent_round", side_effect=rounds):
            report = q.run_soak(None, self.args(), self.fixture(), "model")
        self.assertTrue(report["soak_complete"])
        self.assertEqual(report["observations"]["warm_rounds_completed"], 6)
        self.assertTrue(report["observations"]["transitional_round"])
        self.assertEqual(report["observations"]["transitional_cached_values"],
                         [0, 0, 96, 96])

    def test_any_later_warm_round_without_full_reuse_fails_the_soak(self):
        rounds = [dict(self.round_(0, False), cached_values=[0, 0, 96, 96])]
        rounds += [self.round_(index, False) for index in range(1, 7)]
        rounds[3]["all_four_near_full_prompt_reuse"] = False
        rounds[3]["cold"] = True
        with mock.patch.object(q, "_server_snapshot", return_value=self.snapshot()), \
                mock.patch.object(q, "_concurrent_round", side_effect=rounds):
            report = q.run_soak(None, self.args(), self.fixture(), "model")
        self.assertFalse(report["soak_complete"])
        self.assertFalse(report["gates"]["all_warm_rounds_near_full_prompt_reuse"])

    def test_screen_can_be_short_but_never_completes_soak(self):
        with mock.patch.object(q, "_server_snapshot", return_value=self.snapshot()), \
                mock.patch.object(q, "_concurrent_round", return_value=self.round_(0, True)):
            report = q.run_soak(None, self.args("--screen", "--warm-rounds", "0"),
                                self.fixture(), "model")
        self.assertFalse(report["soak_complete"])
        self.assertFalse(report["observations"]["warm_required"])
        self.assertEqual(report["observations"]["warm_rounds_completed"], 0)


class SmokeAndToolTests(unittest.TestCase):
    def test_calculator_call_requires_exact_one_and_19_plus_23(self):
        message = {"tool_calls": [{
            "id": "call-1", "type": "function",
            "function": {"name": "calculator", "arguments": '{"a":19,"b":23}'}}]}
        call, value = q.calculator_call(message)
        self.assertEqual(call["id"], "call-1")
        self.assertEqual(value, 42)
        for arguments in ('{"a":19,"b":24}', '{"a":true,"b":23}', '{"a":19}', 'not json'):
            with self.subTest(arguments=arguments):
                with self.assertRaises(q.QualificationError):
                    q.calculator_call({"tool_calls": [{
                        "id": "call-1", "type": "function",
                        "function": {"name": "calculator", "arguments": arguments}}]})
        with self.assertRaises(q.QualificationError):
            q.calculator_call({"tool_calls": []})

    def test_tool_roundtrip_must_return_the_tool_supplied_code(self):
        message = {"content": '{"result":42,"code":"abc123"}'}
        self.assertEqual(q.tool_roundtrip_gate(message, "abc123")["result"], 42)
        for wrong in ('{"result":42,"code":"other"}',
                      '{"result":41,"code":"abc123"}',
                      '{"code":"abc123"}'):
            with self.subTest(wrong=wrong):
                with self.assertRaises(q.QualificationError):
                    q.tool_roundtrip_gate({"content": wrong}, "abc123")
        with self.assertRaises(q.QualificationError):
            q.tool_roundtrip_gate({"content": '{"result":42,"code":"abc123"}',
                                   "tool_calls": [{"id": "again"}]}, "abc123")

    def test_low_effort_requires_nonempty_separated_reasoning(self):
        content = '{"result":42}'
        present = q.reasoning_smoke_gate("low", "brief reasoning", content)
        self.assertTrue(present["applied"])
        self.assertTrue(present["reasoning_present"])
        self.assertTrue(present["passed"])
        missing = q.reasoning_smoke_gate("low", "  ", content)
        self.assertFalse(missing["reasoning_present"])
        self.assertFalse(missing["passed"])
        off = q.reasoning_smoke_gate("off", None, content)
        self.assertFalse(off["applied"])
        self.assertFalse(off["reasoning_present"])
        self.assertTrue(off["passed"])
        leaked = q.reasoning_smoke_gate("low", "reasoning",
                                        '<think>reasoning</think>{"result":42}')
        self.assertFalse(leaked["separated"])
        self.assertFalse(leaked["passed"])

    def test_thinking_kwargs_use_supported_qwen4_flags_not_minimal(self):
        self.assertEqual(q.request_kwargs_for("low"), {"reasoning_effort": "low"})
        self.assertEqual(q.request_kwargs_for("off"),
                         {"chat_template_kwargs": {"enable_thinking": False}})
        with self.assertRaises(q.QualificationError):
            q.request_kwargs_for("minimal")

    def test_chat_payload_carries_stream_usage_and_actual_flags(self):
        payload = q._chat_payload("m", [{"role": "user", "content": "x"}], 8, "off", True)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", payload)
        payload = q._chat_payload("m", [], 8, "low", False)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("stream_options", payload)


class URLAndRedactionTests(unittest.TestCase):
    def test_base_url_contract(self):
        self.assertEqual(q.validate_base_url("http://127.0.0.1:18080/v1"),
                         "http://127.0.0.1:18080/v1")
        self.assertEqual(q.validate_base_url("http://[::1]:8080/v1"), "http://[::1]:8080/v1")
        self.assertEqual(q.validate_base_url("https://llm.example.com/v1"),
                         "https://llm.example.com/v1")
        for value in ("http://example.com/v1", "file:///tmp/key", "http://a:b@host/v1",
                      "http://localhost/v1?key=secret", "http://localhost/v1#fragment",
                      "http://localhost/v1\n"):
            with self.subTest(value=value), self.assertRaises(q.QualificationError):
                q.validate_base_url(value)

    def test_api_key_is_environment_only_and_single_line(self):
        self.assertIsNone(q.load_api_key({}))
        self.assertIsNone(q.load_api_key({"API_KEY": ""}))
        self.assertEqual(q.load_api_key({"API_KEY": "secret"}), "secret")
        with self.assertRaises(q.QualificationError) as caught:
            q.load_api_key({"API_KEY": "secret\nsecond"})
        self.assertNotIn("secret", str(caught.exception))

    def test_http_errors_do_not_leak_key_url_or_server_body(self):
        client = q.Client("http://127.0.0.1:18080/v1", "SECRET", 1)
        failure = error.HTTPError("http://127.0.0.1:18080/v1/models?SECRET", 401,
                                  "SECRET", {}, io.BytesIO(b"SECRET"))
        opener = mock.Mock()
        opener.open.side_effect = failure
        with mock.patch.object(q.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(q.QualificationError, r"status 401") as caught:
                client.get_json(client.models_url)
        self.assertNotIn("SECRET", str(caught.exception))

    def test_network_errors_are_sanitized(self):
        client = q.Client("http://127.0.0.1:18080/v1", "SECRET", 1)
        opener = mock.Mock()
        opener.open.side_effect = error.URLError("SECRET")
        with mock.patch.object(q.request, "build_opener", return_value=opener):
            with self.assertRaises(q.QualificationError) as caught:
                client.status()
        self.assertNotIn("SECRET", str(caught.exception))

    def test_redirect_handler_refuses_and_never_forwards_auth(self):
        self.assertIsNone(q._NoRedirect().redirect_request(
            request.Request("http://source.example/v1/models"), None, 302, "Found", {},
            "https://other.example/v1/models"))
        original = request.Request("http://source.example/v1/models")
        original.add_unredirected_header("Authorization", "Bearer SECRET")
        self.assertEqual(original.get_header("Authorization"), "Bearer SECRET")

    def test_results_have_no_api_key_fields(self):
        client = q.Client("http://127.0.0.1:18080/v1", "SECRET", 1)
        self.assertNotIn("SECRET", repr(client))
        self.assertNotIn("SECRET", json.dumps({"base_url": client.base_url,
                                               "api": client.api}))
        self.assertEqual(q.safe_base_url("http://user:pass@host:1234/v1?token=SECRET"),
                         "http://host:1234/v1")
        self.assertIsNone(q.safe_base_url("not-a-url"))


class StreamTests(unittest.TestCase):
    @staticmethod
    def response(lines):
        return io.BytesIO(b"".join(lines))

    def test_stream_separates_reasoning_content_and_collects_usage(self):
        lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think "},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":"[\\"A\\"]"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n',
            b"data: [DONE]\n",
        ]
        clock = iter((10.0, 11.0, 12.0, 13.0))
        result = q._consume_stream(self.response(lines), 9.0, clock=lambda: next(clock))
        self.assertEqual(result["reasoning_content"], "think ")
        self.assertEqual(result["content"], '["A"]')
        self.assertEqual(result["usage"]["prompt_tokens"], 7)
        self.assertEqual(result["finish_reason"], "stop")

    def test_stream_without_done_usage_or_finish_is_rejected(self):
        cases = (
            [b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}]}\n'],
            [b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n', b"data: [DONE]\n"],
            [b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}],'
             b'"usage":{"prompt_tokens":1,"completion_tokens":1}}\n', b"data: [DONE]\n"],
        )
        for lines in cases:
            with self.subTest(lines=lines):
                with self.assertRaises(q.QualificationError):
                    q._consume_stream(self.response(lines), 0.0, clock=lambda: 1.0)

    def test_sse_error_and_invalid_json_are_sanitized(self):
        for lines in ([b'data: {"error":{"message":"SECRET"}}\n', b"data: [DONE]\n"],
                      [b"data: not-json\n", b"data: [DONE]\n"]):
            with self.subTest(lines=lines):
                with self.assertRaises(q.QualificationError) as caught:
                    q._consume_stream(self.response(lines), 0.0, clock=lambda: 1.0)
                self.assertNotIn("SECRET", str(caught.exception))


class ReportTests(unittest.TestCase):
    def test_screen_pass_is_not_a_qualification_claim(self):
        report = q.base_report("half", q.arguments(["half"]))
        report["gates"] = {"budget_ok": True, "exact_needles_match": True}
        q.finish_report(report)
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "screen-pass")
        self.assertFalse(report["qualification_claim"])
        self.assertIn("not a model qualification", report["status_scope"])
        self.assertIn("missing_qualification_gates", report)

    def test_failed_gate_marks_failure(self):
        report = q.base_report("soak", q.arguments(["soak"]))
        report["gates"] = {"four_decoders_observed": False, "all_needles_exact": True}
        q.finish_report(report)
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["failed_gates"], ["four_decoders_observed"])



class EvidenceTests(unittest.TestCase):
    def test_write_json_never_overwrites_and_preserves_earlier_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "half.json"
            q.write_json(path, {"phase": "half", "status": "fail", "passed": False})
            original = path.read_bytes()
            with self.assertRaises(q.QualificationError) as caught:
                q.write_json(path, {"phase": "half", "status": "screen-pass", "passed": True})
            self.assertIn("preserve", str(caught.exception))
            self.assertEqual(path.read_bytes(), original)

    def test_run_label_makes_explicit_unique_evidence_paths(self):
        first = q.arguments(["half", "--run-label", "run-1"])
        second = q.arguments(["half", "--run-label", "run-2"])
        self.assertEqual(Path(first.output).name, "half-run-1.json")
        self.assertEqual(Path(second.output).name, "half-run-2.json")
        self.assertNotEqual(first.output, second.output)
        default = q.arguments(["half"])
        self.assertIsNone(default.run_label)
        self.assertTrue(Path(default.output).name.startswith("half-"))
        self.assertTrue(Path(default.output).name.endswith(".json"))

    def test_network_phase_requires_an_explicit_base_url(self):
        args = q.arguments(["smoke"])
        self.assertIsNone(args.base_url)
        with self.assertRaises(q.QualificationError) as caught:
            q.run(args)
        self.assertIn("--base-url", str(caught.exception))
        parsed = q.arguments(["smoke", "--base-url", "http://127.0.0.1:18081/v1"])
        self.assertEqual(parsed.base_url, "http://127.0.0.1:18081/v1")

    def test_soak_requires_six_warm_rounds_unless_screen(self):
        self.assertEqual(q.arguments(["soak"]).warm_rounds, 6)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            q.arguments(["soak", "--warm-rounds", "1"])
        screen = q.arguments(["soak", "--screen", "--warm-rounds", "0"])
        self.assertTrue(screen.screen)
        self.assertEqual(screen.warm_rounds, 0)

    def test_full_prompt_must_not_alias_soak_zero(self):
        alias = {"documents": {"full": {"rendered_prompt_sha256": "same"},
                               "soak": [{"rendered_prompt_sha256": "same"},
                                        {"rendered_prompt_sha256": "other"},
                                        {"rendered_prompt_sha256": "third"},
                                        {"rendered_prompt_sha256": "fourth"}]}}
        with self.assertRaises(q.QualificationError):
            q.validate_full_is_distinct(alias)
        alias_soak_2 = {"documents": {"full": {"rendered_prompt_sha256": "third"},
                                      "soak": [{"rendered_prompt_sha256": "one"},
                                               {"rendered_prompt_sha256": "two"},
                                               {"rendered_prompt_sha256": "third"},
                                               {"rendered_prompt_sha256": "four"}]}}
        with self.assertRaises(q.QualificationError):
            q.validate_full_is_distinct(alias_soak_2)
        distinct = {"documents": {"full": {"rendered_prompt_sha256": "full"},
                                  "soak": [{"rendered_prompt_sha256": "soak"}]}}
        q.validate_full_is_distinct(distinct)

    def test_fixture_source_hashes_must_match_the_current_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ("chat_template.jinja", "vocab.json", "tokenizer.json")
            for name in names:
                (root / name).write_text(name + "\n", encoding="utf-8")
            fixture = {
                "template": {"sha256": q.sha256_file(root / "chat_template.jinja")},
                "tokenizer": {"files_sha256": {
                    name: q.sha256_file(root / name) for name in names}},
            }
            q.verify_fixture_sources(fixture, root)
            (root / "vocab.json").write_text("changed\n", encoding="utf-8")
            with self.assertRaises(q.QualificationError):
                q.verify_fixture_sources(fixture, root)

    def test_run_label_rejects_unsafe_characters(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            q.arguments(["half", "--run-label", "bad label"])


class TokenizerAndFractionTests(unittest.TestCase):
    def test_load_pack_tokenizer_accepts_qwen4_and_qwen35(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tok_dir = root / "tokenizer"
            tools_dir = root / "tools"
            tok_dir.mkdir()
            tools_dir.mkdir()
            (tools_dir / "strata_tokenizer.py").write_text(
                "class Tokenizer:\n"
                "    def __init__(self, tokens, merges, token_types, pre, special_ids, normalizer=None):\n"
                "        self.pre = pre\n"
                "        self.tokens = tokens\n",
                encoding="utf-8",
            )
            (tok_dir / "vocab.json").write_text('{"a": 0, "b": 1}', encoding="utf-8")
            (tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            (tok_dir / "token_type.json").write_text("[1, 1]", encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("Reasoning effort is set to off.\n", encoding="utf-8")

            for pre in ("qwen4", "qwen35"):
                with self.subTest(pre=pre):
                    (tok_dir / "tokenizer.json").write_text(
                        json.dumps({"pre": pre, "vocab_size": 2}), encoding="utf-8")
                    tok, info = q.load_pack_tokenizer(tok_dir, tools_dir)
                    self.assertEqual(tok.pre, pre)
                    self.assertEqual(info["pre"], pre)

            (tok_dir / "tokenizer.json").write_text(
                json.dumps({"pre": "llama", "vocab_size": 2}), encoding="utf-8")
            with self.assertRaises(q.QualificationError):
                q.load_pack_tokenizer(tok_dir, tools_dir)

    def test_soak_fraction_argument_validation_and_prepare_fixture(self):
        self.assertEqual(q.arguments(["prepare"]).soak_fraction, 1.0)
        self.assertEqual(q.arguments(["prepare", "--soak-fraction", "0.25"]).soak_fraction, 0.25)
        for bad in ("0", "-0.1", "1.1", "nan", "inf"):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                q.arguments(["prepare", "--soak-fraction", bad])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_path = root / "fixture.json"
            output_path = root / "prepare.json"
            args = q.arguments([
                "prepare",
                "--context-per-slot", "16384",
                "--soak-fraction", "0.25",
                "--reply-tokens", "128",
                "--margin", "64",
                "--fixture", str(fixture_path),
                "--output", str(output_path),
            ])
            fake_tok = FakeTokenizer()
            fake_tok_info = {
                "directory": str(root),
                "pre": "qwen35",
                "vocab_size": 2,
                "ignore_merges": False,
                "files_sha256": {},
            }
            fake_tpl = mock.Mock()
            fake_tpl.render.side_effect = lambda messages, options: render(messages, options)
            with mock.patch.object(q, "load_pack_tokenizer", return_value=(fake_tok, fake_tok_info)), \
                    mock.patch.object(q, "load_chat_template", return_value=(fake_tpl, "tpl")):
                report = q.prepare_fixture(args)
            self.assertTrue(report["passed"])
            written = q.read_fixture(fixture_path)
            self.assertEqual(written["soak_fraction"], 0.25)
            for doc in written["documents"]["soak"]:
                self.assertEqual(doc["fraction"], 0.25)
                self.assertEqual(doc["window_tokens"], 4096)


class _FakeHTTPResponse:
    def __init__(self, status, payload):
        self.status = status
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self, limit=-1):
        return self._raw[:limit] if limit >= 0 else self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeDSHClient:
    def __init__(self, context=262144, model_card_override=None,
                 near_full_status=400, oversized_status=200,
                 over_window_status=400, messages_status=200):
        self.context = context
        self.model_card_override = model_card_override or {}
        self.near_full_status = near_full_status
        self.oversized_status = oversized_status
        self.over_window_status = over_window_status
        self.messages_status = messages_status
        self.chat_url = "http://127.0.0.1:18081/v1/chat/completions"
        self.messages_url = "http://127.0.0.1:18081/v1/messages"
        self.count_tokens_url = "http://127.0.0.1:18081/v1/messages/count_tokens"

    @staticmethod
    def _count(content):
        return max(1, len(content) // 4 + 8)

    def model_info(self, requested=None):
        info = {
            "id": "qwen4-35b-a3b-balanced",
            "max_model_len": self.context,
            "context_length": self.context,
            "limit": {"context": self.context, "output": self.context - 8},
        }
        info.update(self.model_card_override)
        return info

    def post_status(self, url, payload, timeout=None):
        if url == self.count_tokens_url:
            content = payload["messages"][0]["content"]
            return 200, {"input_tokens": self._count(content)}
        if url == self.chat_url:
            content = payload["messages"][0]["content"]
            tokens = self._count(content)
            max_tokens = payload["max_tokens"]
            if max_tokens == 300000:
                if self.oversized_status != 200:
                    return self.oversized_status, {"error": {"message": "bad max_tokens"}}
                return 200, {"choices": [{"finish_reason": "stop",
                                          "message": {"content": "OK"}}]}
            if self.context - 400 <= tokens <= self.context - 150:
                if self.near_full_status == 400:
                    return 400, {"error": {"message": "prompt exceeds fit_floor"}}
                return 200, {"choices": [{"finish_reason": "stop",
                                          "message": {"content": "truncated"}}]}
            if tokens > self.context:
                if self.over_window_status == 400:
                    return 400, {"error": {"message": "prompt exceeds context"}}
                return 200, {"choices": [{"finish_reason": "stop",
                                          "message": {"content": "unexpected"}}]}
            return 500, {"error": {"message": "unexpected prompt size"}}
        if url == self.messages_url:
            if self.messages_status != 200:
                return self.messages_status, {"error": {"message": "messages failed"}}
            return 200, {"id": "msg_1", "type": "message",
                         "content": [{"type": "text", "text": "OK"}]}
        raise AssertionError("unexpected url: " + url)


class DshBudgetTests(unittest.TestCase):
    def test_post_status_returns_200_and_400_without_leaking_secrets(self):
        client = q.Client("http://127.0.0.1:18080/v1", "SECRET", 1)
        opener_ok = mock.Mock()
        opener_ok.open.return_value = _FakeHTTPResponse(200, {"ok": True})
        with mock.patch.object(q.request, "build_opener", return_value=opener_ok):
            status, body = client.post_status(client.chat_url, {"x": 1})
        self.assertEqual(status, 200)
        self.assertEqual(body, {"ok": True})

        failure = error.HTTPError(
            "http://127.0.0.1:18080/v1/chat/completions", 400,
            "Bad Request", {}, io.BytesIO(b'{"error":{"message":"too long"}}'))
        opener_err = mock.Mock()
        opener_err.open.side_effect = failure
        with mock.patch.object(q.request, "build_opener", return_value=opener_err):
            status, body = client.post_status(client.chat_url, {"x": 1})
        self.assertEqual(status, 400)
        self.assertEqual(body, {"error": {"message": "too long"}})

        opener_net = mock.Mock()
        opener_net.open.side_effect = error.URLError("SECRET")
        with mock.patch.object(q.request, "build_opener", return_value=opener_net):
            with self.assertRaises(q.QualificationError) as caught:
                client.post_status(client.chat_url, {"x": 1})
        self.assertNotIn("SECRET", str(caught.exception))

    def test_run_dsh_budget_passes_when_contract_holds(self):
        args = q.arguments(["dsh", "--base-url", "http://127.0.0.1:18081/v1"])
        client = _FakeDSHClient()
        result = q.run_dsh_budget(client, args, "qwen4-35b-a3b-balanced")
        self.assertTrue(all(result["gates"].values()), result["gates"])
        self.assertEqual(set(result["gates"]), {
            "model_card_advertises_target_context",
            "oversized_max_tokens_shortened",
            "near_full_prompt_rejected_400",
            "over_window_prompt_rejected_400",
            "anthropic_count_and_messages_ok",
        })

    def test_run_dsh_budget_fails_cleanly_on_contract_violations(self):
        args = q.arguments(["dsh", "--base-url", "http://127.0.0.1:18081/v1"])

        near_full_200 = q.run_dsh_budget(
            _FakeDSHClient(near_full_status=200), args, "qwen4-35b-a3b-balanced")
        self.assertFalse(near_full_200["gates"]["near_full_prompt_rejected_400"])
        self.assertTrue(near_full_200["gates"]["oversized_max_tokens_shortened"])

        oversized_400 = q.run_dsh_budget(
            _FakeDSHClient(oversized_status=400), args, "qwen4-35b-a3b-balanced")
        self.assertFalse(oversized_400["gates"]["oversized_max_tokens_shortened"])
        self.assertTrue(oversized_400["gates"]["near_full_prompt_rejected_400"])

        bad_card = q.run_dsh_budget(
            _FakeDSHClient(model_card_override={"max_model_len": 131072}),
            args, "qwen4-35b-a3b-balanced")
        self.assertFalse(bad_card["gates"]["model_card_advertises_target_context"])

        over_200 = q.run_dsh_budget(
            _FakeDSHClient(over_window_status=200), args, "qwen4-35b-a3b-balanced")
        self.assertFalse(over_200["gates"]["over_window_prompt_rejected_400"])

        msg_500 = q.run_dsh_budget(
            _FakeDSHClient(messages_status=500), args, "qwen4-35b-a3b-balanced")
        self.assertFalse(msg_500["gates"]["anthropic_count_and_messages_ok"])

    def test_dsh_phase_does_not_require_fixture_in_run(self):
        args = q.arguments(["dsh", "--base-url", "http://127.0.0.1:18081/v1"])
        fake_client = _FakeDSHClient()
        fake_client.model_id = lambda requested=None: "qwen4-35b-a3b-balanced"
        with mock.patch.dict(q.os.environ, {"API_KEY": "test-key"}, clear=False), \
                mock.patch.object(q, "Client", return_value=fake_client):
            report = q.run(args)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["phase"], "dsh")

if __name__ == "__main__":
    unittest.main()
