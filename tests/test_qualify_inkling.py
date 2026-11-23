"""Unit tests: no real endpoints, GPU work, or third-party dependencies."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from urllib import error


SPEC = importlib.util.spec_from_file_location(
    "qualify_inkling", Path(__file__).resolve().parents[1] / "scripts" / "qualify-inkling.py")
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)


class FakeClient:
    """One Unicode character per token, plus optional BOS: deliberately not BPE."""
    timeout = 1

    def __init__(self):
        self.calls = []

    def apply_template(self, text):
        return "<user>" + text + "</user><assistant>"

    def count(self, text):
        return len(text) + 1

    def call(self, path, payload=None, timeout=None):
        self.calls.append((path, payload))
        if path == "/tokenize":
            return {"tokens": [0] * (len(payload["content"]) + bool(payload["add_special"]))}
        if path == "/completion":
            return {"content": "generated text", "timings": {"predicted_n": 10, "predicted_ms": 100, "prompt_n": 2000, "prompt_ms": 5000}}
        raise AssertionError(path)


class HttpTests(unittest.TestCase):
    def test_request_headers_body_and_model_count(self):
        response = io.StringIO('{"tokens":[1,2,3]}')
        with mock.patch.object(q.request, "urlopen", return_value=response) as opened:
            client = q.Client("http://localhost:18080/v1/", "SECRET", 13)
            self.assertEqual(client.count("abc"), 3)
        req = opened.call_args.args[0]
        self.assertEqual(req.full_url, "http://localhost:18080/tokenize")
        self.assertEqual(req.get_header("Authorization"), "Bearer SECRET")
        self.assertEqual(req.get_header("User-agent"), "inkling-qualification/1.0")
        self.assertEqual(json.loads(req.data), {"content": "abc", "add_special": True})
        self.assertEqual(opened.call_args.kwargs["timeout"], 13)

    def test_authorization_is_not_forwarded_on_redirect(self):
        for destination in ("https://other.example/v1/models", "https://source.example/v1/models/"):
            with self.subTest(destination=destination):
                with mock.patch.object(q.request, "urlopen", return_value=io.StringIO('{}')) as opened:
                    q.Client("https://source.example", "SECRET", 1).call("/v1/models")
                original = opened.call_args.args[0]
                self.assertEqual(original.get_header("Authorization"), "Bearer SECRET")
                redirected = q.request.HTTPRedirectHandler().redirect_request(
                    original, None, 302, "Found", {}, destination)
                self.assertIsNone(redirected.get_header("Authorization"))
                self.assertNotIn("SECRET", repr(redirected.header_items()))

    def test_http_errors_do_not_expose_server_body_or_url(self):
        exc = error.HTTPError("http://SECRET", 401, "SECRET", {}, None)
        with mock.patch.object(q.request, "urlopen", side_effect=exc):
            with self.assertRaisesRegex(q.QualificationError, r"status 401") as caught:
                q.Client("http://localhost", "SECRET", 1).call("/slots")
        self.assertNotIn("SECRET", str(caught.exception))

    def test_network_and_json_errors_are_sanitized(self):
        for exc in (error.URLError("SECRET"), ValueError("SECRET")):
            with self.subTest(exc=type(exc)), mock.patch.object(q.request, "urlopen", side_effect=exc):
                with self.assertRaises(q.QualificationError) as caught:
                    q.Client("http://localhost", "SECRET", 1).call("/slots")
                self.assertNotIn("SECRET", str(caught.exception))

    def test_credentials_in_url_rejected(self):
        for url in ("file:///tmp/key", "http://a:b@host", "http://host?key=secret"):
            with self.subTest(url=url), self.assertRaises(q.QualificationError):
                q.Client(url, "secret", 1)

    def test_template_endpoint_wraps_document_and_requests_lowest_thinking_effort(self):
        client = q.Client("http://localhost", "secret", 1)
        with mock.patch.object(client, "call", return_value={"prompt": "<user>archive</user>"}) as call:
            self.assertEqual(client.apply_template("archive"), "<user>archive</user>")
        path, body = call.call_args.args
        self.assertEqual(path, "/apply-template")
        self.assertEqual(body["messages"], [{"role": "user", "content": "archive"}])
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "minimal"})
        self.assertEqual(body["reasoning_effort"], "minimal")

    def test_template_failure_never_silently_falls_back_to_raw(self):
        client = q.Client("http://localhost", "secret", 1)
        for result in ({"prompt": "document lost"}, {"prompt": None}, {}):
            with self.subTest(result=result), mock.patch.object(client, "call", return_value=result):
                with self.assertRaises(q.QualificationError):
                    client.apply_template("archive")
        with mock.patch.object(client, "call", side_effect=q.QualificationError("HTTP request failed")):
            with self.assertRaises(q.QualificationError):
                client.apply_template("archive")

    def test_bad_tokenize_shape_rejected(self):
        client = q.Client("http://localhost", "secret", 1)
        with mock.patch.object(client, "call", return_value={"tokens": 5}):
            with self.assertRaises(q.QualificationError):
                client.count("abc")


class DocumentTests(unittest.TestCase):
    def test_real_count_search_reserve_reproducibility_and_unique_prefix(self):
        client = FakeClient()
        first = q.make_document(client, 12000, 0.5, 256, 0, True)
        repeated = q.make_document(client, 12000, 0.5, 256, 0, True)
        other = q.make_document(client, 12000, 0.5, 256, 1, True)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first[0].splitlines()[0], other[0].splitlines()[0])
        self.assertEqual(len(set(first[1])), 3)
        rendered = client.apply_template(first[0])
        self.assertLessEqual(client.count(rendered) + 256 + 1024, 6000)
        self.assertEqual(first[2]["prompt_tokens_measured"], client.count(rendered))
        self.assertTrue(first[0].startswith("Unique qualification prefix:"))
        native, _, native_metadata = q.make_document(client, 12000, 0.5, 256, 0, False)
        self.assertTrue(native.startswith("<user>"))
        self.assertTrue(native.endswith("</user><assistant>"))
        self.assertEqual(native_metadata["prompt_tokens_measured"], client.count(native))
        self.assertEqual(first[2]["prompt_format"], "server_chat_template")
        for needle, position, desired in zip(first[1], first[2]["needle_token_fractions"], (0.1, 0.5, 0.9)):
            self.assertEqual(first[0].count(needle), 1)
            self.assertAlmostEqual(position, desired, delta=0.08)

    def test_archive_records_remain_whole_and_needles_are_isolated(self):
        client = FakeClient()
        # Include the live failure's sample/budget plus a cheap seeded property
        # sweep, through both raw-chat and rendered-native document interfaces.
        cases = [(100000, 3072, 1, 1024)] + [(seed, 12000, 0.5, 256) for seed in range(32)]
        for sample, context, fraction, output in cases:
            for retrieval in (True, False):
                with self.subTest(sample=sample, retrieval=retrieval):
                    document, needles, metadata = q.make_document(
                        client, context, fraction, output, sample, retrieval)
                    archive = document.split("<archive>\n", 1)[1].split("\n</archive>", 1)[0]
                    lines = archive.splitlines()
                    records = [line for line in lines if line and not line.startswith("EXACT NEEDLE:")
                               and line != "END NEEDLE"]
                    self.assertTrue(records)
                    for index, line in enumerate(records):
                        self.assertRegex(line, r"\Arecord-%08d-[0-9a-f]{16}: ordinary archive entry\.\Z" % index)
                    marker_indexes = [i for i, line in enumerate(lines) if line.startswith("EXACT NEEDLE:")]
                    self.assertEqual(len(marker_indexes), 3)
                    for index, needle in zip(marker_indexes, needles):
                        self.assertEqual(lines[index], 'EXACT NEEDLE: "' + needle + '"')
                        self.assertEqual(lines[index + 1], "END NEEDLE")
                        if index:
                            self.assertRegex(lines[index - 1], r"\Arecord-[0-9]{8}-[0-9a-f]{16}: ordinary archive entry\.\Z")
                        if index + 2 < len(lines) and lines[index + 2]:
                            self.assertRegex(lines[index + 2], r"\Arecord-[0-9]{8}-[0-9a-f]{16}: ordinary archive entry\.\Z")
                    rendered = client.apply_template(document) if retrieval else document
                    self.assertEqual(metadata["prompt_tokens_measured"], client.count(rendered))
                    self.assertLessEqual(client.count(rendered) + output + 1024, int(context * fraction))

    def test_fixture_generator_version_is_reported(self):
        _, _, metadata = q.make_document(FakeClient(), 12000, 0.5, 256, 0, True)
        self.assertEqual(metadata["fixture_generator_version"], 2)

    def test_context_too_small(self):
        with self.assertRaises(q.QualificationError):
            q.make_document(FakeClient(), 2048, 0.5, 256, 0, True)

    def test_fit_prefix_is_measured_and_within_budget(self):
        text, count = q.fit_prefix(FakeClient(), "abcdefghijk", 5)
        self.assertEqual((text, count), ("abcd", 5))

    def test_exact_parsed_needles_not_substring_search(self):
        needles = ["a", "b", "c"]
        self.assertTrue(q.validate_needles('```json\n["a", "b", "c"]\n```', needles))
        for answer in ('["c","b","a"]', '["a","b","c","d"]', '{"values":["a","b","c"]}', '["a!","b","c"]'):
            self.assertFalse(q.validate_needles(answer, needles))
        with self.assertRaises(q.QualificationError):
            q.validate_needles("The needles are a b c", needles)


class MetricsTests(unittest.TestCase):
    def test_decode_uses_generation_timing_not_walltime(self):
        metrics = q.decode_metrics({"timings": {"predicted_n": 20, "predicted_ms": 500, "prompt_ms": 10000}}, 12)
        self.assertEqual(metrics["decode_tokens_per_second"], 40)
        self.assertEqual(metrics["prefill_seconds"], 10)
        self.assertEqual(metrics["request_wall_seconds"], 12)

    def test_no_decode_rate_without_decode_timing(self):
        metrics = q.decode_metrics({"usage": {"completion_tokens": 20}}, 100)
        self.assertEqual(metrics["output_tokens"], 20)
        self.assertIsNone(metrics["decode_tokens_per_second"])

    def test_missing_counts_retokenize_without_bos(self):
        client = FakeClient()
        metrics = q.decode_metrics({"content": "xyz"}, 10, client)
        self.assertEqual(metrics["output_tokens"], 3)
        self.assertEqual(metrics["output_token_source"], "retokenized_output")
        self.assertFalse(client.calls[0][1]["add_special"])
        self.assertIsNone(metrics["decode_tokens_per_second"])

    def test_invalid_numeric_metrics_not_accepted(self):
        metrics = q.decode_metrics({"timings": {"predicted_n": True, "predicted_ms": float("nan")}}, 1)
        self.assertIsNone(metrics["output_tokens"])
        self.assertIsNone(metrics["decode_seconds"])

    def test_raw_completion_settings(self):
        client = FakeClient()
        response, start, end = q.completion(client, "unique raw prompt", 42)
        path, payload = client.calls[0]
        self.assertEqual(path, "/completion")
        self.assertEqual(payload, {"prompt": "unique raw prompt", "n_predict": 42, "temperature": 0,
                                   "stream": False, "cache_prompt": False, "truncate": False})
        self.assertGreaterEqual(end, start)
        self.assertIn("content", response)

    def test_generation_sanity_empty_and_degenerate_text(self):
        self.assertFalse(q.generation_sanity(" \n\t")["passed"])
        repeated = q.generation_sanity("alpha beta gamma delta epsilon zeta " * 10)
        self.assertFalse(repeated["passed"])
        self.assertTrue(repeated["excessive_repeated_six_word_shingles"])
        self.assertGreater(repeated["repeated_six_word_shingle_fraction"], 0.5)
        self.assertTrue(q.generation_sanity("Archival reliability benefits from independent validation and careful indexing.")["passed"])
        self.assertTrue(q.generation_sanity("Short but nonempty.")["passed"])

    def test_median_requires_six_valid_sane_rate_samples(self):
        samples = [{"passed": True, "decode_tokens_per_second": value} for value in (10, 20, 30, 40, 50)]
        summary = q.summarize_decode(samples)
        self.assertTrue(summary["insufficient_samples"])
        self.assertIsNone(summary["median_decode_tokens_per_second"])
        samples.append({"passed": True, "decode_tokens_per_second": 60})
        summary = q.summarize_decode(samples)
        self.assertFalse(summary["insufficient_samples"])
        self.assertEqual(summary["median_decode_tokens_per_second"], 35)
        samples[-1]["passed"] = False
        self.assertTrue(q.summarize_decode(samples)["insufficient_samples"])
        samples[-1] = {"passed": True, "decode_tokens_per_second": None}
        self.assertEqual(q.summarize_decode(samples)["valid_rate_samples"], 5)

    def test_decode_rejects_empty_or_repeating_text_despite_reported_tokens(self):
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "decode", "--samples", "1"])
        for text in ("", "alpha beta gamma delta epsilon zeta " * 10):
            with self.subTest(text=text), mock.patch.object(q, "make_document", return_value=("prompt", [], {})), mock.patch.object(q, "completion", return_value=({"content": text, "timings": {"predicted_n": 256, "predicted_ms": 100}}, 1, 2)):
                result = q.long_samples(FakeClient(), args)
                self.assertFalse(result["passed"])
                self.assertFalse(result["samples"][0]["generation_sanity"]["passed"])
                self.assertTrue(result["decode_summary"]["insufficient_samples"])

    def test_truncated_completion_fails(self):
        client = FakeClient()
        with mock.patch.object(client, "call", return_value={"content": "ok", "truncated": True}):
            with self.assertRaises(q.QualificationError):
                q.completion(client, "p", 10)


class SmokeTests(unittest.TestCase):
    @staticmethod
    def responses(arguments='{"a":19,"b":23}', final='{"result":42}'):
        return [
            {"data": [{"id": "model"}]},
            {"choices": [{"message": {"role": "assistant", "content": '{"status":"ok"}'}}]},
            {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "id": "call-1", "function": {"name": "calculator", "arguments": arguments}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": final}}]},
        ]

    def test_chat_tool_call_and_result_roundtrip(self):
        client = FakeClient()
        with mock.patch.object(client, "call", side_effect=self.responses()) as call:
            self.assertTrue(q.smoke(client, 256)["passed"])
        for invocation in call.call_args_list[1:]:
            body = invocation.args[1]
            self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "minimal"})
            self.assertEqual(body["reasoning_effort"], "minimal")
        self.assertEqual(call.call_args_list[-2].args[1]["tool_choice"], "required")
        payload = call.call_args_list[-1].args[1]
        self.assertEqual(payload["tool_choice"], "none")
        self.assertEqual(payload["messages"][-1], {"role": "tool", "tool_call_id": "call-1", "content": '{"result": 42}'})
        self.assertEqual(payload["messages"][-2]["tool_calls"][0]["id"], "call-1")

    def test_wrong_tool_arguments_and_result_rejected(self):
        for args, final in (('{"a":19,"b":24}', '{"result":42}'), ('{"a":true,"b":23}', '{"result":42}'), ('{"a":19,"b":23}', '{"result":41}')):
            with self.subTest(args=args, final=final):
                with mock.patch.object(FakeClient, "call", side_effect=self.responses(args, final)):
                    with self.assertRaises(q.QualificationError):
                        q.smoke(FakeClient(), 256)


class RetrievalTests(unittest.TestCase):
    def run_retrieval(self, final, reasoning, prompt_tokens=1234, server_counts=True):
        client = FakeClient()
        needles = ["exact-a", "exact-b", "exact-c"]
        response = {"choices": [{"message": {"role": "assistant", "content": final,
                                               "reasoning_content": reasoning}}]}
        if server_counts:
            response.update(usage={"completion_tokens": 77, "prompt_tokens": prompt_tokens},
                            timings={"predicted_n": 77, "predicted_ms": 1000})
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "retrieval", "--samples", "1"])
        with mock.patch.object(q, "make_document", return_value=("raw user archive", needles, {"prompt_tokens_measured": 1234})), mock.patch.object(client, "call", side_effect=[{"data": [{"id": "model"}]}, response]) as calls, mock.patch.object(q, "completion", side_effect=AssertionError("retrieval must not use native raw parsing")):
            result = q.long_samples(client, args)
        path, body = calls.call_args.args
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["messages"], [{"role": "user", "content": "raw user archive"}])
        self.assertEqual(body["chat_template_kwargs"], q.THINKING_KWARGS)
        self.assertFalse(body["cache_prompt"])
        self.assertFalse(body["truncate"])
        self.assertFalse(body["stream"])
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(calls.call_count, 2)
        return result

    def test_reasoning_and_final_answer_are_separated(self):
        result = self.run_retrieval('["exact-a","exact-b","exact-c"]', "Let me think through the document first.")
        self.assertTrue(result["passed"])
        sample = result["samples"][0]
        self.assertTrue(sample["reasoning_present"])
        self.assertEqual(sample["validation_text_scope"], "assistant_final_content_only")
        self.assertEqual(sample["output_tokens"], 77)
        self.assertEqual(sample["decode_tokens_per_second"], 77)
        self.assertIn("including_reasoning", sample["output_token_scope"])
        self.assertTrue(sample["prompt_token_count_matches"])
        self.assertNotIn("Let me think", json.dumps(result))

    def test_correct_reasoning_cannot_rescue_incorrect_final_answer(self):
        result = self.run_retrieval('["wrong"]', '["exact-a","exact-b","exact-c"]')
        self.assertFalse(result["passed"])
        self.assertFalse(result["samples"][0]["exact_needles_match"])

    def test_prompt_truncation_or_template_count_mismatch_cannot_pass(self):
        result = self.run_retrieval('["exact-a","exact-b","exact-c"]', "thinking", prompt_tokens=1200)
        self.assertFalse(result["passed"])
        self.assertTrue(result["samples"][0]["exact_needles_match"])
        self.assertFalse(result["samples"][0]["prompt_token_count_matches"])

    def test_missing_server_counts_cannot_pass_or_retokenize_final_as_reasoning(self):
        result = self.run_retrieval('["exact-a","exact-b","exact-c"]', "thinking", server_counts=False)
        self.assertFalse(result["passed"])
        self.assertTrue(result["samples"][0]["exact_needles_match"])
        self.assertIsNone(result["samples"][0]["prompt_token_count_matches"])
        self.assertIsNone(result["samples"][0]["output_tokens"])
        self.assertIsNone(result["samples"][0]["decode_tokens_per_second"])


class FourDecodeWindowTests(unittest.TestCase):
    @staticmethod
    def counters(value, ids=range(4)):
        return {slot: value + slot for slot in ids}

    def test_exact_counter_delta_and_time_rate(self):
        window = q.FourDecodeWindow()
        window.observe(10, self.counters(5))
        window.observe(10.5, self.counters(9))
        window.observe(12, self.counters(25))
        report = window.report()
        self.assertTrue(report["valid_rate"])
        self.assertEqual(report["tokens_per_second"], 40)
        self.assertEqual(report["token_delta"], 80)
        self.assertEqual(report["span_seconds"], 2)
        self.assertEqual(report["snapshots"], 3)
        self.assertEqual(report["first_timestamp"], 10)
        self.assertEqual(report["last_timestamp"], 12)
        self.assertEqual(report["first_counters"], self.counters(5))
        self.assertEqual(report["last_counters"], self.counters(25))
        self.assertEqual(report["counter_source"], "slots[].next_token.n_decoded")
        self.assertIn("reasoning_and_special_tokens", report["token_scope"])
        self.assertTrue(report["prefill_excluded"])
        self.assertTrue(report["tail_excluded"])

    def test_late_start_excludes_prefill_and_first_sample_tokens(self):
        window = q.FourDecodeWindow()
        window.observe(1, {})
        window.observe(20, {0: 900, 1: 10, 2: 5})
        window.observe(30, {0: 1000, 1: 100, 2: 50, 3: 1})
        window.observe(32, {0: 1010, 1: 110, 2: 60, 3: 11})
        report = window.report()
        self.assertEqual(report["first_timestamp"], 30)
        self.assertEqual(report["snapshots"], 2)
        self.assertEqual(report["token_delta"], 40)
        self.assertEqual(report["tokens_per_second"], 20)

    def test_first_drop_freezes_last_full_snapshot_and_never_joins_windows(self):
        window = q.FourDecodeWindow()
        window.observe(1, self.counters(1))
        window.observe(3, self.counters(11))
        window.observe(4, {0: 99, 1: 99, 2: 99})
        frozen = window.report()
        window.observe(10, self.counters(100))
        window.observe(20, self.counters(1000))
        self.assertEqual(window.report(), frozen)
        self.assertTrue(frozen["window_ended"])
        self.assertTrue(frozen["valid_rate"])
        self.assertEqual(frozen["last_timestamp"], 3)
        self.assertEqual(frozen["token_delta"], 40)

    def test_short_first_window_cannot_be_replaced_with_longer_later_window(self):
        window = q.FourDecodeWindow()
        window.observe(1, self.counters(1))
        window.observe(1.5, self.counters(11))
        window.observe(2, {})
        window.observe(3, self.counters(100))
        window.observe(5, self.counters(200))
        self.assertFalse(window.report()["valid_rate"])
        self.assertEqual(window.report()["snapshots"], 2)
        self.assertEqual(window.report()["last_timestamp"], 1.5)

    def test_regression_and_changed_ids_invalidate_even_previously_valid_rate(self):
        for counters, reason in (({0: 10, 1: 30, 2: 30, 3: 30}, "decoded_counter_regressed"),
                                 (self.counters(30, range(1, 5)), "slot_ids_changed")):
            with self.subTest(reason=reason):
                window = q.FourDecodeWindow()
                window.observe(1, self.counters(1))
                window.observe(3, self.counters(21))
                window.observe(4, counters)
                window.observe(10, self.counters(200))
                report = window.report()
                self.assertFalse(report["valid_rate"])
                self.assertIsNone(report["tokens_per_second"])
                self.assertEqual(report["unavailable_reason"], reason)
                self.assertEqual(report["last_timestamp"], 3)
                self.assertEqual(report["snapshots"], 2)

    def test_processing_counter_reset_to_zero_invalidates_window(self):
        window = q.FourDecodeWindow()
        window.observe(1, self.counters(10))
        window.observe(3, self.counters(30))
        slots = [{"id": slot, "is_processing": True, "next_token": {"n_decoded": 0 if slot == 0 else 40}}
                 for slot in range(4)]
        window.observe(4, q.decoded_slot_counters(slots))
        report = window.report()
        self.assertFalse(report["valid_rate"])
        self.assertEqual(report["unavailable_reason"], "decoded_counter_regressed")
        self.assertEqual(report["last_timestamp"], 3)

    def test_nonmonotonic_and_invalid_time_rejected(self):
        for timestamp in (0.5, 1, True, float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp):
                window = q.FourDecodeWindow()
                window.observe(1, self.counters(1))
                window.observe(timestamp, self.counters(100))
                report = window.report()
                self.assertFalse(report["valid_rate"])
                self.assertEqual(report["unavailable_reason"], "nonmonotonic_snapshot_time")
                self.assertIsNone(report["tokens_per_second"])

    def test_minimum_span_and_token_delta_boundaries(self):
        for span, increment, reason in ((0.99, 8, "window_span_below_1_second"),
                                        (1, 7, "observed_token_delta_below_32"),
                                        (10, 0, "observed_token_delta_below_32"),
                                        (1, 8, None)):
            with self.subTest(span=span, increment=increment):
                window = q.FourDecodeWindow()
                window.observe(0, self.counters(1))
                window.observe(span, self.counters(1 + increment))
                report = window.report()
                self.assertEqual(report["unavailable_reason"], reason)
                self.assertEqual(report["valid_rate"], reason is None)
                self.assertEqual(report["tokens_per_second"], 32 if reason is None else None)
        self.assertEqual(q.FourDecodeWindow().report()["unavailable_reason"],
                         "no_four_decoded_slot_snapshot")

    def test_counter_extraction_dict_list_and_distinct_processing_ids(self):
        slots = [{"id": slot, "is_processing": True,
                  "next_token": {"n_decoded": slot + 1} if slot % 2 else [{"n_decoded": slot + 1}]}
                 for slot in range(4)]
        self.assertEqual(q.decoded_slot_counters({"slots": slots}), self.counters(1))
        self.assertEqual(q.decoded_slot_counters(slots + [slots[0]]), {})
        self.assertEqual(q.decoded_slot_counters([{k: v for k, v in slot.items() if k != "id"}
                                                for slot in slots]), {})
        slots[0]["is_processing"] = False
        self.assertEqual(len(q.decoded_slot_counters(slots)), 3)

    def test_malformed_counters_not_eligible(self):
        for value in (True, False, -1, 0, 1.0, "1", None):
            with self.subTest(value=value):
                slots = [{"id": slot, "is_processing": True, "next_token": {"n_decoded": 1}}
                         for slot in range(4)]
                slots[0]["next_token"] = {"n_decoded": value}
                counters = q.decoded_slot_counters(slots)
                self.assertEqual(len(counters), 4 if type(value) is int and value == 0 else 3)
                window = q.FourDecodeWindow()
                window.observe(0, counters)
                window.observe(2, counters)
                self.assertFalse(window.report()["valid_rate"])
                self.assertIsNone(window.report()["first_timestamp"])
                direct = self.counters(1)
                direct[0] = value
                window.observe(3, direct)
                self.assertIsNone(window.report()["first_timestamp"])
        for tokens in ([], None, [{"n_decoded": 1}, {"n_decoded": 2}],
                       [{"n_decoded": 1}, {"n_decoded": True}]):
            with self.subTest(tokens=tokens):
                self.assertEqual(q.decoded_slot_counters([
                    {"id": 0, "is_processing": True, "next_token": tokens}]), {})

    def test_summary_requires_six_pass_round_valid_rates(self):
        rounds = [{"passed": True, "four_decode_window": {"valid_rate": True, "tokens_per_second": rate}}
                  for rate in (10, 20, 30, 40, 50)]
        summary = q.summarize_four_decode_windows(rounds)
        self.assertEqual(summary["valid_rate_rounds"], 5)
        self.assertTrue(summary["insufficient_samples"])
        self.assertIsNone(summary["median_tokens_per_second"])
        self.assertIn("6_PASS", summary["unavailable_reason"])
        rounds.append({"passed": True, "four_decode_window": {"valid_rate": True, "tokens_per_second": 60}})
        summary = q.summarize_four_decode_windows(rounds)
        self.assertEqual(summary["median_tokens_per_second"], 35)
        self.assertIsNone(summary["unavailable_reason"])
        for patch in ({"passed": False}, {"four_decode_window": {"valid_rate": False, "tokens_per_second": 60}},
                      {"four_decode_window": {"valid_rate": True, "tokens_per_second": None}}):
            with self.subTest(patch=patch):
                altered = rounds[:-1] + [dict(rounds[-1], **patch)]
                self.assertEqual(q.summarize_four_decode_windows(altered)["valid_rate_rounds"], 5)


class ConcurrentTests(unittest.TestCase):
    def args(self):
        return q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent", "--samples", "1"])

    def run_round(self, observed, text="ok", decoded=1, slots=None):
        client = FakeClient()
        active = threading.Barrier(4)
        slots_seen = threading.Event()
        slots_ready = threading.Event()
        prompts = []

        def call(path, payload=None, timeout=None):
            if path == "/slots":
                if slots_ready.is_set():
                    slots_seen.set()
                if observed is None:
                    raise q.QualificationError("slots endpoint unavailable")
                if slots is not None:
                    return slots
                return [{"id": slot, "is_processing": True, "next_token": [{"n_decoded": decoded, "n_remain": 128, "has_next_token": True}]}
                        for slot in range(observed)]
            raise AssertionError(path)

        def complete(client, prompt, output_tokens):
            prompts.append(prompt)
            active.wait(timeout=2)
            slots_ready.set()
            self.assertTrue(slots_seen.wait(2))
            # Synthetic timestamps prove request overlap only, not slot overlap.
            return {"content": text, "timings": {"predicted_n": 10, "predicted_ms": 100}}, 10, 12

        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", side_effect=lambda c, context, fraction, output, sample, retrieval: (str(sample), [], {"sample": sample})), mock.patch.object(q, "completion", side_effect=complete):
            result = q.concurrent_round(client, self.args(), 0)
        self.assertEqual(len(set(prompts)), 4)
        self.assertEqual(result["four_request_wall_overlap_seconds"], 2)
        self.assertEqual(result["aggregate_output_tokens_per_wall_second"], 20)
        return result

    def test_four_slots_observed_pass(self):
        result = self.run_round(4)
        self.assertTrue(result["passed"])
        self.assertTrue(result["actual_four_slot_decoding_observed"])
        self.assertEqual(result["slots"]["max_decoding"], 4)
        # Distinct valid IDs prove decoder identity; constant counters leave
        # the rate unknown without becoming a new qualification gate.
        self.assertFalse(result["four_decode_window"]["valid_rate"])
        self.assertIsNone(result["four_decode_window"]["tokens_per_second"])

    def test_invalid_slot_identity_cannot_prove_four_processing_or_decoding(self):
        for ids in ((0, 0, 0, 0), (0, 1, 2, None), (0, 1, 2, True),
                    (0, 1, 2, -1), (0, 1, 2, 3.0), (0, 1, 2, "3")):
            with self.subTest(ids=ids):
                slots = [{"is_processing": True, "next_token": {"n_decoded": 1},
                          **({"id": slot} if slot is not None else {})} for slot in ids]
                result = self.run_round(4, slots=slots)
                self.assertFalse(result["passed"])
                self.assertFalse(result["actual_four_slot_processing_observed"])
                self.assertFalse(result["actual_four_slot_decoding_observed"])
                self.assertEqual(result["slots"]["max_processing"], 0)
                self.assertEqual(result["slots"]["max_decoding"], 0)

    def test_ambiguous_or_noninteger_counters_cannot_prove_four_decoders(self):
        for tokens in ({"n_decoded": 1.5}, {"n_decoded": 1.0}, {"n_decoded": True},
                       {"n_decoded": "1"}, {"n_decoded": -1}, {}, [],
                       [{"n_decoded": 1}, {"n_decoded": 2}],
                       [{"n_decoded": 1}, {"n_decoded": True}]):
            with self.subTest(tokens=tokens):
                slots = [{"id": slot, "is_processing": True,
                          "next_token": tokens if slot == 0 else {"n_decoded": 1}}
                         for slot in range(4)]
                result = self.run_round(4, slots=slots)
                self.assertFalse(result["passed"])
                self.assertTrue(result["actual_four_slot_processing_observed"])
                self.assertFalse(result["actual_four_slot_decoding_observed"])
                self.assertEqual(result["slots"]["max_decoding"], 3)

    def test_monitor_records_counter_window_without_changing_quality_gate(self):
        client = FakeClient()
        ready, release = threading.Event(), threading.Event()
        barrier = threading.Barrier(4)
        polls = 0

        def call(path, payload=None, timeout=None):
            nonlocal polls
            self.assertEqual(path, "/slots")
            if not ready.is_set():
                return []
            polls += 1
            if polls >= 3:
                release.set()
            return [{"id": slot, "is_processing": True,
                     "next_token": {"n_decoded": 1 + (polls - 1) * 8}}
                    for slot in range(4)]

        def complete(*args):
            barrier.wait(timeout=2)
            ready.set()
            self.assertTrue(release.wait(2))
            return {"content": "Sane output.", "timings": {"predicted_n": 100, "predicted_ms": 1000}}, 1, 10

        clock = iter(range(100, 1000))
        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", return_value=("prompt", [], {})), mock.patch.object(q, "completion", side_effect=complete), mock.patch.object(q.time, "monotonic", side_effect=lambda: next(clock)):
            result = q.concurrent_round(client, self.args(), 0)
        self.assertTrue(result["passed"])
        self.assertTrue(result["actual_four_slot_decoding_observed"])
        window = result["four_decode_window"]
        self.assertTrue(window["valid_rate"])
        self.assertEqual(window["snapshots"], 3)
        self.assertEqual(window["token_delta"], 64)
        self.assertEqual(window["span_seconds"], 2)
        self.assertEqual(window["tokens_per_second"], 32)
        self.assertNotEqual(window["tokens_per_second"], result["aggregate_output_tokens_per_wall_second"])

    def test_four_admitted_prefills_do_not_prove_four_decoding(self):
        result = self.run_round(4, decoded=0)
        self.assertFalse(result["passed"])
        self.assertTrue(result["actual_four_slot_processing_observed"])
        self.assertFalse(result["actual_four_slot_decoding_observed"])
        self.assertEqual(result["slots"]["max_processing"], 4)
        self.assertEqual(result["slots"]["max_decoding"], 0)

    def test_overlapping_requests_do_not_prove_four_slots(self):
        result = self.run_round(1)
        self.assertFalse(result["passed"])
        self.assertFalse(result["actual_four_slot_processing_observed"])

    def test_four_slots_with_empty_or_repeated_output_cannot_pass(self):
        for text in (" ", "alpha beta gamma delta epsilon zeta " * 10):
            with self.subTest(text=text):
                result = self.run_round(4, text)
                self.assertFalse(result["passed"])
                self.assertTrue(result["actual_four_slot_processing_observed"])
                self.assertTrue(all(not item["generation_sanity"]["passed"] for item in result["samples"]))

    def test_unavailable_slots_cannot_pass(self):
        result = self.run_round(None)
        self.assertFalse(result["passed"])
        self.assertFalse(result["slots"]["available"])

    def test_slots_shape(self):
        self.assertEqual(q.processing_slots({"slots": [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}]}), 1)
        with self.assertRaises(q.QualificationError):
            q.processing_slots({"error": "disabled"})
        self.assertEqual(q.decoding_slots([
            {"id": 0, "is_processing": True, "next_token": {"n_decoded": 2}},
            {"id": 1, "is_processing": True, "next_token": [{"n_decoded": 1}]},
            {"id": 2, "is_processing": True, "next_token": [{"n_decoded": 0}]},
            {"id": 3, "is_processing": False, "next_token": [{"n_decoded": 5}]},
            {"id": 4, "is_processing": True},
        ]), 2)


class WarmConcurrentTests(unittest.TestCase):
    def run_warm(self, cache_n=1999, observed=4, decoded=1, text="Sane varied archival analysis.",
                 prep_tokens=0, aggregate=False, prep_response=None):
        client = FakeClient()
        client.timeout = 2
        active = threading.Barrier(4)
        ready, seen = threading.Event(), threading.Event()
        calls = []
        lock = threading.Lock()

        def call(path, payload=None, timeout=None):
            if path == "/slots":
                if ready.is_set():
                    seen.set()
                return [{"id": slot, "is_processing": True, "next_token": {"n_decoded": decoded}}
                        for slot in range(observed)]
            self.assertEqual(path, "/completion")
            with lock:
                calls.append(dict(payload))
            if payload["n_predict"] == 0:
                self.assertFalse(ready.is_set())
                if prep_response is not None:
                    return prep_response
                return {"content": "", "timings": {"predicted_n": prep_tokens, "predicted_ms": 0,
                                                        "prompt_n": 2000, "prompt_ms": 5000}}
            active.wait(timeout=2)
            ready.set()
            self.assertTrue(seen.wait(2))
            timings = {"predicted_n": 10, "predicted_ms": 100, "prompt_n": 2000 if cache_n == 0 else 1}
            if cache_n is not None:
                timings["cache_n"] = cache_n
            # Retained cache can be full even when actual reuse was zero.
            return {"content": text, "tokens_cached": 2010, "timings": timings}

        def document(c, context, fraction, output, sample, retrieval):
            return ("<user>unique-%d</user><assistant>" % sample, [],
                    {"sample": sample, "prompt_tokens_measured": 2000})

        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent",
                            "--samples", "1", "--warm-concurrent", "--output-tokens", "42"])
        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", side_effect=document):
            result = q.run(client, args) if aggregate else q.concurrent_round(client, args, 0)
        return result, calls

    def test_sequential_zero_output_preparation_and_decode_slot_affinity(self):
        result, calls = self.run_warm()
        self.assertTrue(result["passed"])
        prep, decode = calls[:4], calls[4:]
        self.assertEqual([p["id_slot"] for p in prep], [0, 1, 2, 3])
        self.assertEqual([p["n_predict"] for p in prep], [0] * 4)
        self.assertEqual(len({p["prompt"] for p in prep}), 4)
        self.assertEqual(len(decode), 4)
        for payload in calls:
            self.assertTrue(payload["cache_prompt"])
            self.assertFalse(payload["truncate"])
            self.assertFalse(payload["stream"])
        for payload in decode:
            self.assertEqual(payload["prompt"], prep[payload["id_slot"]]["prompt"])
            self.assertEqual(payload["n_predict"], 42)
        self.assertEqual(result["preparation_total_output_tokens"], 0)
        self.assertEqual(result["total_output_tokens"], 40)
        self.assertEqual(result["warm_decode_wall_seconds"], result["batch_wall_seconds"])
        self.assertGreaterEqual(result["cold_preparation_wall_seconds"], 0)
        for sample in result["samples"]:
            self.assertEqual(sample["cache_tokens_reused"], 1999)
            self.assertEqual(sample["prompt_tokens_replayed"], 1)
            self.assertEqual(sample["decode_tokens_per_second"], 100)
            self.assertIn("including_reasoning", sample["output_token_scope"])
        self.assertTrue(all(p["output_tokens"] == 0 for p in result["preparation_samples"]))

    def test_full_and_64_token_replay_cache_pass(self):
        for cached in (2000, 1936):
            with self.subTest(cached=cached):
                result, _ = self.run_warm(cache_n=cached)
                self.assertTrue(result["passed"])

    def test_zero_low_absent_and_invalid_cache_fail_even_with_full_retained_cache(self):
        for cached in (0, 1935, None, True, float("nan"), 2001, -1, 1999.5):
            with self.subTest(cached=cached):
                result, _ = self.run_warm(cache_n=cached)
                self.assertFalse(result["passed"])
                self.assertTrue(result["actual_four_slot_decoding_observed"])
                self.assertTrue(all(not s["near_full_prompt_cache_reuse"] for s in result["samples"]))

    def test_warm_still_requires_four_actual_decoded_slots_and_sane_output(self):
        for kwargs in ({"observed": 1}, {"decoded": 0}, {"text": " "},
                       {"text": "alpha beta gamma delta epsilon zeta " * 10}):
            with self.subTest(kwargs=kwargs):
                result, _ = self.run_warm(**kwargs)
                self.assertFalse(result["passed"])

    def test_preparation_generating_tokens_is_rejected(self):
        with self.assertRaisesRegex(q.QualificationError, "zero output tokens"):
            self.run_warm(prep_tokens=1)

    @staticmethod
    def empty_sampled_preparation():
        return {"content": "", "tokens": [], "tokens_predicted": 1,
                "timings": {"predicted_n": 1, "predicted_ms": 1},
                "stop_type": "limit", "generation_settings": {"n_predict": 0}}

    def test_empty_one_token_bookkeeping_is_reported_not_zeroed(self):
        result, _ = self.run_warm(prep_response=self.empty_sampled_preparation(), aggregate=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["preparation_total_output_tokens"], 4)
        self.assertEqual(result["preparation_sampled_tokens"], 4)
        self.assertEqual(result["total_generated_tokens_including_preparation"], 44)
        self.assertEqual(result["total_output_tokens"], 40)
        for prep in result["rounds"][0]["preparation_samples"]:
            self.assertEqual(prep["output_tokens"], 1)
            self.assertEqual(prep["preparation_sampled_tokens"], 1)
            self.assertTrue(prep["empty_one_token_bookkeeping"])
            self.assertEqual(prep["preparation_emitted_text_tokens"], 0)
            self.assertIsNone(prep["decode_tokens_per_second"])
            self.assertIsNone(prep["decode_seconds"])

    def test_one_token_bookkeeping_exception_is_strict(self):
        invalid = ({"tokens": [123]}, {"tokens": None}, {"content": "x"},
                   {"stop_type": "eos"}, {"tokens_predicted": 2}, {"tokens_predicted": True},
                   {"generation_settings": {}}, {"generation_settings": {"n_predict": 1}},
                   {"generation_settings": {"n_predict": False}},
                   {"timings": {"predicted_n": 2}}, {"timings": {"predicted_n": True}})
        for patch in invalid:
            with self.subTest(patch=patch), self.assertRaises(q.QualificationError):
                response = dict(self.empty_sampled_preparation(), **patch)
                self.run_warm(prep_response=response)

    def test_overall_warm_counts_and_separate_walls(self):
        result, _ = self.run_warm(aggregate=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["total_output_tokens"], 40)
        self.assertEqual(result["preparation_total_output_tokens"], 0)
        self.assertFalse(result["aggregate_rate_includes_prefill"])
        self.assertTrue(result["aggregate_rate_includes_prompt_replay"])
        self.assertEqual(result["warm_decode_wall_seconds"], result["rounds"][0]["batch_wall_seconds"])
        self.assertEqual(result["cold_preparation_wall_seconds"], result["rounds"][0]["cold_preparation_wall_seconds"])
        self.assertEqual(result["aggregate_output_tokens_per_wall_second"], 40 / result["warm_decode_wall_seconds"])

    def test_default_concurrent_remains_cold_without_preparation_or_affinity(self):
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent", "--samples", "1"])
        self.assertFalse(args.warm_concurrent)
        client = FakeClient()
        rendezvous = threading.Barrier(4)

        def call(path, payload=None, timeout=None):
            if path == "/slots":
                return []
            self.assertEqual(path, "/completion")
            self.assertFalse(payload["cache_prompt"])
            self.assertNotIn("id_slot", payload)
            self.assertEqual(payload["n_predict"], args.output_tokens)
            client.calls.append((path, payload))
            rendezvous.wait(timeout=2)
            return {"content": "ok", "timings": {"predicted_n": 10, "predicted_ms": 100}}

        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", side_effect=lambda *a: (str(a[-2]), [], {})):
            result = q.concurrent_round(client, args, 0)
        self.assertEqual(len(client.calls), 4)
        self.assertNotIn("cold_preparation_wall_seconds", result)
        self.assertTrue(all("cache_tokens_reused" not in s for s in result["samples"]))
        self.assertTrue(all(s["server_decode_interval_may_include_other_slot_prefill"] for s in result["samples"]))


class WarmRetrievalTests(unittest.TestCase):
    def run_retrieval(self, wrong_slot=None, prompt_count_delta=0, cache=True, server_counts=True, preparation_count_delta=0):
        client = FakeClient()
        client.timeout = 2
        rendezvous = threading.Barrier(4)
        ready, seen = threading.Event(), threading.Event()
        calls, documents = [], {}
        needles = ["exact-a", "exact-b", "exact-c"]

        def document(c, context, fraction, output, sample, retrieval):
            self.assertTrue(retrieval)
            raw = "Unique user archive %d with needles" % sample
            count = client.count(client.apply_template(raw))
            documents[sample - 100000] = (raw, count)
            return raw, needles, {"sample": sample, "prompt_tokens_measured": count + preparation_count_delta}

        def call(path, payload=None, timeout=None):
            if path == "/v1/models":
                return {"data": [{"id": "model"}]}
            if path == "/slots":
                if ready.is_set():
                    seen.set()
                return [{"id": slot, "is_processing": True, "next_token": {"n_decoded": 1}}
                        for slot in range(4)]
            calls.append((path, payload))
            slot = payload["id_slot"]
            raw, count = documents[slot]
            if path == "/completion":
                self.assertEqual(payload["n_predict"], 0)
                self.assertEqual(payload["prompt"], client.apply_template(raw))
                return {"content": "", "timings": {"predicted_n": 0}}
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(payload["messages"], [{"role": "user", "content": raw}])
            self.assertEqual(payload["chat_template_kwargs"], q.THINKING_KWARGS)
            self.assertEqual(payload["reasoning_effort"], "minimal")
            self.assertEqual(payload["max_tokens"], 256)
            rendezvous.wait(timeout=2)
            ready.set()
            self.assertTrue(seen.wait(2))
            response = {"choices": [{"message": {"content": '["wrong"]' if slot == wrong_slot else json.dumps(needles),
                                                  "reasoning_content": json.dumps(needles)}}],
                        "timings": {"cache_n": count - 1 if cache else 0, "predicted_ms": 1000}}
            if server_counts:
                response["timings"]["predicted_n"] = 77
                response["usage"] = {"completion_tokens": 77, "prompt_tokens": count + prompt_count_delta}
            return response

        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent",
                            "--samples", "1", "--warm-concurrent", "--warm-retrieval"])
        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", side_effect=document):
            result = q.run(client, args)
        return result, calls

    def test_four_exact_answers_and_rendered_preparation_slot_affinity(self):
        result, calls = self.run_retrieval()
        self.assertTrue(result["passed"])
        self.assertTrue(result["warm_retrieval"])
        self.assertEqual([p["id_slot"] for path, p in calls[:4]], [0, 1, 2, 3])
        self.assertTrue(all(path == "/completion" for path, p in calls[:4]))
        self.assertTrue(all(path == "/v1/chat/completions" for path, p in calls[4:]))
        for path, payload in calls:
            self.assertTrue(payload["cache_prompt"])
            self.assertFalse(payload["truncate"])
        self.assertEqual(result["total_output_tokens"], 308)
        for sample in result["rounds"][0]["samples"]:
            self.assertTrue(sample["exact_needles_match"])
            self.assertTrue(sample["prompt_token_count_matches"])
            self.assertTrue(sample["reasoning_present"])
            self.assertEqual(sample["validation_text_scope"], "assistant_final_content_only")
            self.assertEqual(sample["output_tokens"], 77)
            self.assertIn("including_reasoning", sample["output_token_scope"])

    def test_preparation_rendered_count_must_match_measured_document(self):
        with self.assertRaisesRegex(q.QualificationError, "preparation template count mismatch"):
            self.run_retrieval(preparation_count_delta=1)

    def test_correct_reasoning_cannot_rescue_one_wrong_stream(self):
        result, _ = self.run_retrieval(wrong_slot=2)
        self.assertFalse(result["passed"])
        samples = result["rounds"][0]["samples"]
        self.assertFalse(samples[2]["exact_needles_match"])
        self.assertTrue(all(s["exact_needles_match"] for i, s in enumerate(samples) if i != 2))

    def test_cache_and_measured_prompt_count_and_server_counts_are_required(self):
        for kwargs in ({"cache": False}, {"prompt_count_delta": -1}, {"server_counts": False}):
            with self.subTest(kwargs=kwargs):
                result, _ = self.run_retrieval(**kwargs)
                self.assertFalse(result["passed"])
                self.assertTrue(all(s["exact_needles_match"] for s in result["rounds"][0]["samples"]))
                if kwargs.get("server_counts") is False:
                    self.assertIsNone(result["total_output_tokens"])


class ReusePreparationTests(unittest.TestCase):
    def run_panel(self, retrieval=False, reuse=True, late_failure=None):
        client = FakeClient()
        client.timeout = 2
        barrier = threading.Barrier(4)
        ready = [threading.Event(), threading.Event()]
        seen = [threading.Event(), threading.Event()]
        calls, prepared, generated_samples = [], {}, []
        lock = threading.Lock()
        decode_count = 0
        current_round = 0
        needles = ["needle-a", "needle-b", "needle-c"]

        def document(c, context, fraction, output, sample, is_retrieval):
            self.assertEqual(is_retrieval, retrieval)
            generated_samples.append(sample)
            raw = "unique archive %d" % sample
            rendered = client.apply_template(raw)
            return (raw if retrieval else rendered), needles, {
                "sample": sample, "prompt_tokens_measured": client.count(rendered)}

        def call(path, payload=None, timeout=None):
            nonlocal decode_count, current_round
            if path == "/v1/models":
                return {"data": [{"id": "model"}]}
            if path == "/slots":
                for index in range(2):
                    if ready[index].is_set():
                        seen[index].set()
                decoded = 0 if current_round == 1 and late_failure == "slots" else 1
                return [{"id": slot, "is_processing": True, "next_token": {"n_decoded": decoded}}
                        for slot in range(4)]
            with lock:
                calls.append((path, dict(payload)))
            slot = payload["id_slot"]
            self.assertTrue(payload["cache_prompt"])
            self.assertFalse(payload["truncate"])
            if path == "/completion" and payload["n_predict"] == 0:
                prepared[slot] = payload["prompt"]
                return WarmConcurrentTests.empty_sampled_preparation()
            with lock:
                index = decode_count // 4
                decode_count += 1
                current_round = index
            prompt = client.apply_template(payload["messages"][0]["content"]) if retrieval else payload["prompt"]
            self.assertEqual(prompt, prepared[slot])
            count = client.count(prompt)
            barrier.wait(timeout=2)
            ready[index].set()
            self.assertTrue(seen[index].wait(2))
            failure = late_failure if index == 1 else None
            content = json.dumps(needles) if retrieval else "Sane varied archival reliability discussion."
            if failure == "sanity":
                content = " "
            if failure == "needles":
                content = '["wrong"]'
            response = {"timings": {"predicted_n": 10, "predicted_ms": 100,
                                     "cache_n": 0 if failure == "cache" else count - 1}}
            if retrieval:
                response["choices"] = [{"message": {"content": content, "reasoning_content": json.dumps(needles)}}]
                response["usage"] = {"completion_tokens": 10, "prompt_tokens": count - (failure == "count")}
            else:
                response["content"] = content
            return response

        flags = ["--key-file", "unused", "--output", "unused", "--mode", "concurrent",
                 "--warm-concurrent", "--samples", "2"]
        if reuse:
            flags.append("--reuse-preparation")
        if retrieval:
            flags.append("--warm-retrieval")
        with mock.patch.object(client, "call", side_effect=call), mock.patch.object(q, "make_document", side_effect=document):
            result = q.run(client, q.arguments(flags))
        return result, calls, generated_samples

    def test_two_rounds_prepare_once_and_reuse_identical_pinned_histories(self):
        for retrieval in (False, True):
            with self.subTest(retrieval=retrieval):
                result, calls, samples = self.run_panel(retrieval=retrieval)
                self.assertTrue(result["passed"])
                self.assertTrue(result["reuse_preparation"])
                self.assertEqual(samples, [100000, 100001, 100002, 100003])
                self.assertEqual(len(calls), 12)
                prep, first, second = calls[:4], calls[4:8], calls[8:]
                self.assertEqual([p["id_slot"] for path, p in prep], [0, 1, 2, 3])
                for batch in (first, second):
                    self.assertEqual(sorted(p["id_slot"] for path, p in batch), [0, 1, 2, 3])
                self.assertEqual(sorted(first, key=lambda x: x[1]["id_slot"]),
                                 sorted(second, key=lambda x: x[1]["id_slot"]))
                rounds = result["rounds"]
                self.assertEqual([r["preparation_skipped"] for r in rounds], [False, True])
                self.assertEqual([r["preparation_reused"] for r in rounds], [False, True])
                self.assertEqual([r["preparation_total_output_tokens"] for r in rounds], [4, 0])
                self.assertEqual(rounds[1]["preparation_samples"], [])
                self.assertEqual(rounds[1]["cold_preparation_wall_seconds"], 0)
                self.assertEqual(result["cold_preparation_wall_seconds"], rounds[0]["cold_preparation_wall_seconds"])
                self.assertEqual(result["warm_decode_wall_seconds"], sum(r["warm_decode_wall_seconds"] for r in rounds))
                self.assertEqual(result["preparation_sampled_tokens"], 4)
                self.assertEqual(result["total_output_tokens"], 80)
                self.assertEqual(result["total_generated_tokens_including_preparation"], 84)
                self.assertIsNot(rounds[0]["samples"][0], rounds[1]["samples"][0])
                if retrieval:
                    self.assertTrue(all(s["exact_needles_match"] for r in rounds for s in r["samples"]))

    def test_later_round_gates_still_fail_without_hidden_repreparation(self):
        for failure in ("cache", "needles", "count", "slots", "sanity"):
            with self.subTest(failure=failure):
                result, calls, samples = self.run_panel(retrieval=True, late_failure=failure)
                self.assertFalse(result["passed"])
                self.assertTrue(result["rounds"][0]["passed"])
                self.assertFalse(result["rounds"][1]["passed"])
                self.assertEqual(len(calls), 12)
                self.assertEqual(len(samples), 4)
                self.assertEqual(result["preparation_sampled_tokens"], 4)
                if failure == "cache":
                    self.assertTrue(all(not s["near_full_prompt_cache_reuse"] for s in result["rounds"][1]["samples"]))
                    self.assertTrue(all(s["near_full_prompt_cache_reuse"] for s in result["rounds"][0]["samples"]))

    def test_default_warm_rounds_still_prepare_new_documents_each_round(self):
        result, calls, samples = self.run_panel(reuse=False)
        self.assertTrue(result["passed"])
        self.assertFalse(result["reuse_preparation"])
        self.assertEqual(len(samples), 8)
        self.assertEqual(len(calls), 16)
        self.assertEqual([r["preparation_skipped"] for r in result["rounds"]], [False, False])
        self.assertEqual(result["preparation_sampled_tokens"], 8)
        self.assertEqual(result["total_generated_tokens_including_preparation"], 88)


class CliTests(unittest.TestCase):
    def test_defaults_and_bounds(self):
        args = q.arguments(["--key-file", "unused", "--output", "unused"])
        self.assertEqual((args.context, args.fraction, args.output_tokens, args.samples, args.timeout), (262144, 0.5, 256, 6, 3600))
        for flag, value in (("--timeout", "21601"), ("--timeout", "nan"), ("--timeout", "inf"), ("--timeout", "0"), ("--fraction", "nan"), ("--fraction", "0"), ("--samples", "0"), ("--output-tokens", "0")):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                q.arguments(["--key-file", "unused", "--output", "unused", flag, value])

    def test_long_prefill_timeout_limit_and_help(self):
        for seconds in (3601, 14400, 21600):
            args = q.arguments(["--key-file", "unused", "--output", "unused", "--timeout", str(seconds)])
            self.assertEqual(args.timeout, seconds)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit):
            q.arguments(["--help"])
        self.assertIn("21600", output.getvalue())
        self.assertIn("--ctx-checkpoints 1", output.getvalue())

    def test_warm_flag_only_allowed_with_concurrent(self):
        for mode in ("smoke", "decode", "retrieval"):
            with self.subTest(mode=mode), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                q.arguments(["--key-file", "unused", "--output", "unused", "--mode", mode, "--warm-concurrent"])

    def test_warm_retrieval_flag_requires_warm_concurrent_mode(self):
        for flags in ([], ["--mode", "concurrent"], ["--mode", "retrieval"],
                      ["--mode", "decode", "--warm-concurrent"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                q.arguments(["--key-file", "unused", "--output", "unused", "--warm-retrieval"] + flags)

    def test_reuse_preparation_requires_warm_concurrent(self):
        for flags in ([], ["--mode", "concurrent"], ["--mode", "retrieval"],
                      ["--mode", "decode", "--warm-concurrent"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                q.arguments(["--key-file", "unused", "--output", "unused", "--reuse-preparation"] + flags)
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent",
                            "--warm-concurrent", "--reuse-preparation"])
        self.assertTrue(args.reuse_preparation)

    def test_saved_metrics_and_stdout_contain_no_key_or_key_path(self):
        with tempfile.TemporaryDirectory() as directory:
            secret_path = Path(directory) / "private-key-file"
            secret_path.write_text("TOP_SECRET\n", encoding="utf-8")
            output = Path(directory) / "metrics"
            stdout = io.StringIO()
            with mock.patch.object(q, "run", return_value={"passed": True}), contextlib.redirect_stdout(stdout):
                status = q.main(["--key-file", str(secret_path), "--output", str(output)])
            self.assertEqual(status, 0)
            content = (output / "metrics.json").read_text() + stdout.getvalue()
            self.assertNotIn("TOP_SECRET", content)
            self.assertNotIn(str(secret_path), content)
            report = json.loads((output / "metrics.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["fixture_generator_version"], 2)

    def test_read_failure_still_saves_sanitized_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics"
            with contextlib.redirect_stdout(io.StringIO()):
                code = q.main(["--key-file", str(Path(directory) / "PRIVATE"), "--output", str(output)])
            self.assertEqual(code, 1)
            result = (output / "metrics.json").read_text()
            self.assertNotIn("PRIVATE", result)
            self.assertEqual(json.loads(result)["error"], "unable to read API key")

    def test_unexpected_exception_is_sanitized(self):
        with tempfile.TemporaryDirectory() as directory:
            secret = Path(directory) / "secret"
            secret.write_text("KEY")
            with mock.patch.object(q, "run", side_effect=RuntimeError("KEY " + str(secret))), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(q.main(["--key-file", str(secret), "--output", directory]), 1)
            report = (Path(directory) / "metrics.json").read_text()
            self.assertNotIn("KEY", report)
            self.assertNotIn(str(secret), report)


class AggregateRateTests(unittest.TestCase):
    def test_run_exposes_window_median_without_failing_short_sample_gate(self):
        for count in (5, 6):
            with self.subTest(count=count):
                args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent", "--samples", str(count)])
                rounds = [{"passed": True, "batch_wall_seconds": 10, "total_output_tokens": 100,
                           "aggregate_output_tokens_per_wall_second": 10, "samples": [],
                           "four_decode_window": {"valid_rate": True, "tokens_per_second": rate}}
                          for rate in range(10, 10 + count)]
                with mock.patch.object(q, "concurrent_round", side_effect=rounds):
                    result = q.run(FakeClient(), args)
                self.assertTrue(result["passed"])
                summary = result["four_decode_window_summary"]
                self.assertEqual(summary["valid_rate_rounds"], count)
                self.assertEqual(summary["insufficient_samples"], count < 6)
                self.assertEqual(summary["median_tokens_per_second"], 12.5 if count == 6 else None)

    def test_round_median_is_not_weighted_overall_rate(self):
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent", "--samples", "6"])
        rounds = [{"passed": True, "batch_wall_seconds": wall, "total_output_tokens": 100,
                   "aggregate_output_tokens_per_wall_second": 100 / wall, "samples": []}
                  for wall in range(1, 7)]
        with mock.patch.object(q, "concurrent_round", side_effect=rounds):
            result = q.run(FakeClient(), args)
        self.assertAlmostEqual(result["aggregate_output_tokens_per_wall_second"], 600 / 21)
        summary = result["aggregate_round_rate_summary"]
        self.assertFalse(summary["insufficient_samples"])
        self.assertAlmostEqual(summary["median_aggregate_output_tokens_per_wall_second"], (25 + 100 / 3) / 2)

    def test_failed_round_stops_early_with_safe_progress(self):
        args = q.arguments(["--key-file", "PRIVATE", "--output", "unused", "--mode", "concurrent", "--samples", "6", "--progress"])
        item = {"passed": False, "batch_wall_seconds": 1, "total_output_tokens": 100,
                "aggregate_output_tokens_per_wall_second": 100, "samples": []}
        output = io.StringIO()
        with mock.patch.object(q, "concurrent_round", return_value=item) as called, contextlib.redirect_stdout(output):
            result = q.run(FakeClient(), args)
        self.assertEqual(called.call_count, 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["rounds_completed"], 1)
        self.assertEqual(result["rounds_requested"], 6)
        self.assertTrue(result["stopped_on_failed_round"])
        self.assertIn("Round 1/6: FAIL", output.getvalue())
        self.assertNotIn("PRIVATE", output.getvalue())

    def test_five_rounds_do_not_publish_a_qualified_median(self):
        args = q.arguments(["--key-file", "unused", "--output", "unused", "--mode", "concurrent", "--samples", "5"])
        item = {"passed": True, "batch_wall_seconds": 1, "total_output_tokens": 100,
                "aggregate_output_tokens_per_wall_second": 100, "samples": []}
        with mock.patch.object(q, "concurrent_round", return_value=item):
            result = q.run(FakeClient(), args)
        self.assertTrue(result["aggregate_round_rate_summary"]["insufficient_samples"])
        self.assertIsNone(result["aggregate_round_rate_summary"]["median_aggregate_output_tokens_per_wall_second"])


if __name__ == "__main__":
    unittest.main()
