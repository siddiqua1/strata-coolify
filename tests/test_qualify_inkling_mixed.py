"""Offline contract tests for the mixed Strata qualification; no model or network."""
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib import error

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "qualify_inkling_mixed", ROOT / "scripts" / "qualify-inkling-mixed.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

KEY = "sentinel-mixed-api-key-never-persisted"


def sse(value, event=None):
    # Real SSE is one line per read; the event name is optional and redundant
    # because the JSON carries its own type.
    return ("data: " + json.dumps(value, separators=(",", ":")) + "\n\n").encode()


class FakeResponse:
    def __init__(self, lines):
        self.lines = list(lines)
        self.closed = False

    def readline(self, limit=-1):
        line = self.lines.pop(0) if self.lines else b""
        return line[:limit] if limit is not None and limit >= 0 else line

    def close(self):
        self.closed = True


def anthropic_lines(text='{"answers":["A"],"explanation":"ok"}', *, usage=True,
                    terminator=True, thinking="", malformed=False):
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 99}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ]
    if thinking:
        events.append({"type": "content_block_delta", "index": 0,
                       "delta": {"type": "thinking_delta", "thinking": thinking}})
    events.extend([
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"output_tokens": 3}},
    ])
    if not usage:
        events[0] = {"type": "message_start", "message": {}}
        events[-1].pop("usage")
    lines = [sse(event) for event in events]
    if malformed:
        lines.insert(2, b'data: {"type": broken}\n\n')
    if terminator:
        lines.append(sse({"type": "message_stop"}, event="message_stop"))
    return lines


def openai_lines(text='{"marker":"M","answer":42,"explanation":"ok"}', *, usage=True,
                 done=True):
    events = [
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
    ]
    if not usage:
        events[1].pop("usage")
    lines = [sse(event) for event in events]
    if done:
        lines.append(b"data: [DONE]\n\n")
    return lines


class CalibrationClient:
    def __init__(self, divisor=8):
        self.calls = []
        self.divisor = divisor

    def call(self, path, payload=None, **kwargs):
        self.calls.append((path, payload))
        text = payload["messages"][0]["content"]
        return {"input_tokens": max(1, len(text) // self.divisor)}


class StreamTests(unittest.TestCase):
    def test_sse_usage_is_server_usage_not_event_count(self):
        text = "a" * 20
        record = m.parse_anthropic_stream(FakeResponse(anthropic_lines(text)))
        self.assertEqual(record["usage"], {"input_tokens": 99, "output_tokens": 3})
        self.assertEqual(record["text"], text)
        self.assertGreater(record["sse_event_count"], record["usage"]["output_tokens"])

    def test_malformed_missing_terminator_and_missing_usage_fail(self):
        anth_cases = [
            (anthropic_lines(malformed=True), "valid JSON"),
            (anthropic_lines(terminator=False), "message_stop"),
            (anthropic_lines(usage=False), "usage"),
        ]
        for lines, expected in anth_cases:
            with self.subTest(expected=expected), \
                    self.assertRaisesRegex(m.QualificationError, expected):
                m.parse_anthropic_stream(FakeResponse(lines))
        open_cases = [
            (openai_lines(done=False), "DONE"),
            (openai_lines(usage=False), "usage"),
        ]
        for lines, expected in open_cases:
            with self.subTest(expected=expected), \
                    self.assertRaisesRegex(m.QualificationError, expected):
                m.parse_openai_stream(FakeResponse(lines))

    def test_thinking_needles_are_not_final_answer(self):
        needles = ["NEEDLE_A", "NEEDLE_B", "NEEDLE_C"]
        text = '{"answers":[],"explanation":"%s"}' % ("word " * 120).strip()
        record = m.parse_anthropic_stream(
            FakeResponse(anthropic_lines(text, thinking="NEEDLE_A NEEDLE_B NEEDLE_C")))
        self.assertIn("NEEDLE_A", record["thinking_text"])
        self.assertNotIn("NEEDLE_A", record["text"])
        self.assertFalse(m.validate_long_answer(record["text"], needles)["passed"])
        good = json.dumps({"answers": needles, "explanation": "word " * 120})
        self.assertTrue(m.validate_long_answer(good, needles)["passed"])

    def test_openai_final_text_excludes_reasoning_and_uses_usage(self):
        lines = openai_lines()
        lines.insert(0, sse({"choices": [{"delta": {"reasoning_content": "NEEDLE_A"},
                                          "finish_reason": None}]}))
        record = m.parse_openai_stream(FakeResponse(lines))
        self.assertEqual(record["text"], '{"marker":"M","answer":42,"explanation":"ok"}')
        self.assertEqual(record["usage"]["output_tokens"], 2)
        self.assertEqual(record["usage"]["input_tokens"], 10)
        self.assertEqual(record["finish_reason"], "stop")


class CalibrationTests(unittest.TestCase):
    def test_adaptive_count_calibration_hits_bounded_target(self):
        client = CalibrationClient()
        target = 4096
        prompt = m.calibrate_archive(client, "inkling-2-mini", target, m.Deadline(30))
        metadata = prompt["metadata"]
        self.assertLessEqual(metadata["prompt_count_tokens"], target)
        self.assertLessEqual(target - metadata["prompt_count_tokens"], 64)
        self.assertTrue(metadata["within_64_tokens_under_target"])
        self.assertEqual(metadata["prompt_count_tokens"], len(prompt["content"]) // 8)
        self.assertTrue(all(path == "/v1/messages/count_tokens" for path, _ in client.calls))
        self.assertGreater(len(client.calls), 2)
        self.assertEqual(len(prompt["needles"]), 3)
        self.assertNotIn(prompt["content"], json.dumps(metadata))
        for needle in prompt["needles"]:
            self.assertIn(needle, prompt["content"])
            self.assertNotIn(needle, json.dumps(metadata))
        fractions = [item["body_character_fraction"] for item in metadata["needle_positions"]]
        self.assertEqual(len(fractions), 3)
        self.assertEqual(fractions, sorted(fractions))
        self.assertAlmostEqual(fractions[0], 0.1, delta=0.08)
        self.assertAlmostEqual(fractions[1], 0.5, delta=0.08)
        self.assertAlmostEqual(fractions[2], 0.9, delta=0.08)
        self.assertIn("prefix", metadata["needle_positions"][0]["token_fraction_method"])

    def test_character_trimming_lands_within_tolerance(self):
        client = CalibrationClient(divisor=1)
        target = 4096
        prompt = m.calibrate_archive(client, "inkling-2-mini", target, m.Deadline(30))
        metadata = prompt["metadata"]
        self.assertIsNotNone(metadata["trim_characters"])
        self.assertLessEqual(metadata["prompt_count_tokens"], target)
        self.assertLessEqual(target - metadata["prompt_count_tokens"], 64)
        self.assertEqual(metadata["prompt_count_tokens"], len(prompt["content"]))


class PolicyTests(unittest.TestCase):
    def test_runtime_loaded_and_mismatch_fail(self):
        self.assertEqual(len(m.EXPECTED_RUNTIME), 13)
        self.assertTrue(m.check_runtime(dict(m.EXPECTED_RUNTIME))["passed"])
        for key, bad in (("native_patch", "other"), ("loaded", False),
                         ("slot_limits", [262144, 32768, 32768, 0]), ("strict_device", False)):
            payload = dict(m.EXPECTED_RUNTIME)
            payload[key] = bad
            with self.subTest(key=key):
                result = m.check_runtime(payload)
                self.assertFalse(result["passed"])
                self.assertTrue(result["errors"])
        extra = dict(m.EXPECTED_RUNTIME)
        extra["slots_progress"] = [1, 2, 3]
        self.assertFalse(m.check_runtime(extra)["passed"])

    def test_metrics_prefill_evidence_uses_prompt_read_not_slots_count(self):
        rows = {0: {"id": 0, "state": "reading", "raw_state": "reading", "prompt_read": 500,
                    "n_prompt_tokens": 1000},
                1: {"id": 1, "state": "decoding", "raw_state": "decoding", "prompt_read": 100,
                    "n_prompt_tokens": 100}}
        evidence = m.summarize_prefill_evidence(
            [(2.0, rows)], (0.0, 10.0), [(1.0, 5.0)] * 3, 1000, round_start=0.0)
        self.assertTrue(evidence["available"])
        self.assertTrue(evidence["observed"])
        self.assertEqual(evidence["short_indices"], [0, 1, 2])
        self.assertEqual(evidence["observed_snapshots"][0]["prompt_read"], 500)
        self.assertFalse(evidence["n_prompt_tokens_used_as_prefill_progress"])
        ended = dict(rows)
        ended[0] = dict(rows[0], prompt_read=1000)
        self.assertFalse(m.summarize_prefill_evidence(
            [(2.0, ended)], (0.0, 10.0), [(1.0, 5.0)] * 3, 1000)["observed"])
        self.assertEqual(m.metrics_slots({"slots_view": list(rows.values())})[0]["prompt_read"],
                         500)
        actual = {"live": {"slots": [
            {"slot": 0, "state": "reading", "prompt_tokens": 1000, "prompt_read": 500},
            {"slot": 1, "state": "decoding", "prompt_tokens": 100, "prompt_read": None},
        ]}}
        parsed = m.metrics_slots(actual)
        self.assertEqual(parsed[0]["prompt_read"], 500)
        self.assertEqual(parsed[0]["n_prompt_tokens"], 1000)
        self.assertIsNone(parsed[1]["prompt_read"])

    def test_props_and_slot_caps_are_checked(self):
        props = {"default_generation_settings": {"n_ctx": 262144},
                 "total_slots": 4, "model_alias": "inkling-2-mini"}
        self.assertTrue(m.check_props(props)["passed"])
        self.assertFalse(m.check_props(dict(props, total_slots=3))["passed"])
        slots = [{"id": i, "n_ctx": n, "is_processing": False}
                 for i, n in enumerate((262144, 32768, 32768, 32768))]
        checked = m.check_slots(slots)
        self.assertTrue(checked["passed"])
        self.assertEqual([slot["role"] for slot in checked["slots"]],
                         ["long", "short", "short", "short"])
        bad = [dict(slot) for slot in slots]
        bad[2]["is_processing"] = 0
        self.assertFalse(m.check_slots(bad)["passed"])

    def test_long_affinity_is_separate_from_slot_observation(self):
        self.assertEqual(m.eligible_slots(32768), (0, 1, 2, 3))
        self.assertEqual(m.eligible_slots(32769), (0,))
        slots = [{"id": i, "n_ctx": n, "is_processing": True}
                 for i, n in enumerate((262144, 32768, 32768, 32768))]
        summary = m.summarize_slot_observations(
            [(1.0, [0, 1, 2, 3]), (2.0, [0, 1, 2, 3])],
            (0.0, 5.0), [(0.5, 4.0), (0.6, 4.2), (0.7, 4.5)])
        self.assertEqual(summary["processing_slot_ids"], [0, 1, 2, 3])
        self.assertFalse(summary["extra_long_live_probe"]["claim_supported"])
        self.assertIn("slot identity", summary["extra_long_live_probe"]["reason"])

    def test_overlap_scopes_report_request_and_semantic_windows(self):
        report = m.overlap_report(
            (0.0, 10.0), [(1.0, 8.0), (1.2, 8.5), (1.1, 8.2)],
            (6.0, 9.0), [(2.0, 6.5), (2.1, 6.8), (2.2, 7.0)])
        self.assertTrue(report["all_shorts_within_long_request"])
        self.assertGreater(report["request_intersection_seconds"], 0)
        self.assertGreater(report["semantic_delta_intersection_seconds"], 0)
        self.assertFalse(report["four_active_decoders_proved"])
        self.assertIsNone(report["active_window_tokens_per_second"])
        self.assertIn("no real per-token counters", report["active_window_unavailable_reason"])
        disjoint = m.overlap_report((0.0, 10.0), [(1.0, 8.0)] * 3,
                                   (8.5, 9.5), [(2.0, 3.0)] * 3)
        self.assertEqual(disjoint["semantic_delta_intersection_seconds"], 0)
        self.assertFalse(disjoint["all_four_semantic_delta_intervals_overlap"])


class SmokeClient:
    def __init__(self):
        self.calls = []

    def call(self, path, payload=None, *, auth=None, timeout=None):
        self.calls.append(path)
        if path == "/v1/models":
            if auth is False or isinstance(auth, str):
                raise m.HttpStatusError(401)
            return {"data": [{"id": "inkling-2-mini"}]}
        if path == "/runtime":
            return dict(m.EXPECTED_RUNTIME)
        if path == "/props":
            return {"default_generation_settings": {"n_ctx": 262144},
                    "total_slots": 4, "model_alias": "inkling-2-mini"}
        if path == "/slots":
            return [{"id": i, "n_ctx": n, "is_processing": False}
                    for i, n in enumerate((262144, 32768, 32768, 32768))]
        if path == "/v1/chat/completions":
            if payload.get("max_tokens", 0) > 262144:
                raise m.HttpStatusError(400)
            if "tools" not in payload:
                return {"choices": [{"message": {"content": '{"status":"ok"}'}}]}
            if payload.get("tool_choice") == "required":
                return {"choices": [{"message": {"tool_calls": [{
                    "type": "function", "id": "call-1",
                    "function": {"name": "calculator", "arguments": '{"a":19,"b":23}'}}]}}]}
            return {"choices": [{"message": {"content": '{"result":42}'}}]}
        raise AssertionError(path)

    def status_for(self, path, payload=None, *, auth=None, timeout=None):
        return 400 if payload.get("max_tokens", 0) > 262144 else 200


class SmokeTests(unittest.TestCase):
    def test_simple_context_smoke_runs_q_smoke_and_security_gates(self):
        args = m.arguments(["--mode", "smoke", "--output", "/tmp/unused-mixed.json"])
        result = m.run_smoke(SmokeClient(), args)
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["gates"]["calculator_tool_roundtrip"])
        self.assertTrue(result["gates"]["overcontext_rejected_status_400"])
        self.assertTrue(result["gates"]["models_unauthenticated_401"])
        self.assertNotIn("content", json.dumps(result))
        self.assertNotIn("status", json.dumps(result.get("q_smoke", {})))


class DeadlineClient:
    timeout = 1

    def __init__(self):
        self.aborted = threading.Event()
        self.clock = time.monotonic
        self.calls = []

    def abort(self):
        self.aborted.set()

    def call(self, path, payload=None, **kwargs):
        self.calls.append(path)
        if path == "/slots":
            return [{"id": i, "n_ctx": n, "is_processing": i == 0}
                    for i, n in enumerate((262144, 32768, 32768, 32768))]
        raise AssertionError(path)

    def collect_anthropic(self, payload, max_tokens):
        self.aborted.wait(5)
        raise m.QualificationError("aborted by test deadline")

    def collect_openai(self, payload, max_tokens):
        self.aborted.wait(5)
        raise m.QualificationError("aborted by test deadline")


class RoundClient:
    """One real-shaped long and three short streams for the overlap integration test."""
    timeout = 2

    def __init__(self, needles):
        self.needles = needles
        self.clock = time.monotonic
        self.aborted = threading.Event()
        self.short_payloads = []
        self.long_payloads = []

    def abort(self):
        self.aborted.set()

    def call(self, path, payload=None, **kwargs):
        if path == "/runtime":
            return dict(m.EXPECTED_RUNTIME)
        if path == "/props":
            return {"default_generation_settings": {"n_ctx": 262144},
                    "total_slots": 4, "model_alias": "inkling-2-mini"}
        if path == "/slots":
            return [{"id": i, "n_ctx": n, "is_processing": True}
                    for i, n in enumerate((262144, 32768, 32768, 32768))]
        if path == "/metrics":
            return {"live": {"slots": [
                {"slot": 0, "state": "reading", "prompt_read": 500, "prompt_tokens": 1000},
                {"slot": 1, "state": "decoding", "prompt_read": None, "prompt_tokens": 100},
                {"slot": 2, "state": "decoding", "prompt_read": None, "prompt_tokens": 100},
                {"slot": 3, "state": "decoding", "prompt_read": None, "prompt_tokens": 100},
            ]}}
        raise AssertionError(path)

    def _semantic(self, start, duration):
        return start + duration * 0.2, start + duration * 0.8

    def collect_anthropic(self, payload, max_tokens):
        self.long_payloads.append(payload)
        started = self.clock()
        time.sleep(0.8)
        ended = self.clock()
        first, last = self._semantic(started, ended - started)
        return {
            "text": json.dumps({"answers": self.needles,
                                "explanation": "word " * 120}),
            "thinking_text": "", "usage": {"input_tokens": 1000, "output_tokens": 10},
            "stop_reason": "end_turn", "finish_reason": None,
            "started_at": started, "ended_at": ended,
            "first_semantic_at": first, "last_semantic_at": last,
            "first_text_at": first, "last_text_at": last,
            "sse_event_count": 2, "stream_bytes": 100,
        }

    def collect_openai(self, payload, max_tokens):
        self.short_payloads.append(payload)
        prompt = payload["messages"][0]["content"]
        import re
        marker = re.search(r'"marker":"([^"]+)"', prompt).group(1)
        a, b = (int(value) for value in re.search(r"sum of (\d+) and (\d+)", prompt).groups())
        started = self.clock()
        time.sleep(0.5)
        ended = self.clock()
        first, last = self._semantic(started, ended - started)
        return {
            "text": json.dumps({"marker": marker, "answer": a + b,
                                "explanation": "word " * 120}),
            "thinking_text": "", "usage": {"input_tokens": 50, "output_tokens": 5},
            "stop_reason": None, "finish_reason": "stop",
            "started_at": started, "ended_at": ended,
            "first_semantic_at": first, "last_semantic_at": last,
            "first_text_at": first, "last_text_at": last,
            "sse_event_count": 2, "stream_bytes": 100,
        }


class DeadlineTests(unittest.TestCase):
    def test_public_mixed_loop_short_payloads_request_none_thinking(self):
        needles = ["A", "B", "C"]
        args = m.arguments(["--mode", "mixed", "--warm-rounds", "0",
                            "--output", "/tmp/unused-mixed.json"])
        client = RoundClient(needles)
        calibration = {
            "within_64_tokens_under_target": True,
            "prompt_count_tokens": 1000,
            "prompt_sha256": "prompt-sha",
            "needle_positions": [],
        }
        managed = {"content": "document", "needles": needles, "metadata": calibration}
        report = m.base_report(args)
        with mock.patch.object(m, "calibrate_archive", return_value=managed):
            status = m.run_mixed(client, args, report, m.Deadline(10))
        self.assertEqual(status, "passed", report)
        self.assertTrue(report["mixed"]["full_mixed_capacity_proved"])
        self.assertEqual(len(client.short_payloads), 3)
        for payload in client.short_payloads:
            self.assertEqual(payload["reasoning_effort"], "none")
            self.assertEqual(payload["chat_template_kwargs"],
                             {"reasoning_effort": "none"})
        self.assertEqual(report["mixed"]["short_request"]["reasoning_effort"], "none")
        self.assertEqual(report["mixed"]["short_request"]["chat_template_kwargs"],
                         {"reasoning_effort": "none"})
        for short in report["mixed"]["rounds"][0]["shorts"]:
            self.assertEqual(short["requested_reasoning_effort"], "none")
            self.assertEqual(short["requested_chat_template_kwargs"],
                             {"reasoning_effort": "none"})
        self.assertTrue(all(payload["thinking"] == {"type": "disabled"}
                            for payload in client.long_payloads))

    def test_full_round_reports_request_overlap_not_four_decoders(self):
        needles = ["A", "B", "C"]
        args = m.arguments(["--mode", "mixed", "--output", "/tmp/unused-mixed.json"])
        managed = {"content": "document", "needles": needles, "metadata": {}}
        report = m.run_round(RoundClient(needles), args, managed, 1000, True, 0,
                             m.Deadline(10))
        self.assertEqual(report["status"], "passed", report)
        self.assertTrue(report["gates"]["all_shorts_within_long_active_request"])
        self.assertTrue(report["gates"]["short_slots_1_2_3_processing_observed"])
        self.assertTrue(report["prefill_decode_evidence"]["observed"])
        self.assertTrue(report["cold_prefill_overlap_proved"])
        self.assertFalse(report["four_active_decoders_proved"])
        self.assertIsNone(report["active_window_tokens_per_second"])

    def test_deadline_returns_partial_round_without_joining_forever(self):
        args = m.arguments(["--mode", "mixed", "--output", "/tmp/unused-mixed.json",
                            "--deadline-seconds", "1"])
        managed = {"content": "document", "needles": ["A", "B", "C"], "metadata": {}}
        started = time.monotonic()
        report = m.run_round(DeadlineClient(), args, managed, 100, True, 0,
                             m.Deadline(0.4))
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(report["status"], "inconclusive")
        self.assertTrue(report["deadline_exceeded"])
        self.assertTrue(report["partial"])
        self.assertFalse(report["long"]["completed"])
        self.assertFalse(report["passed"])


class SecurityTests(unittest.TestCase):
    def test_strict_base_url(self):
        self.assertEqual(m.validate_base_url("http://127.0.0.1:18080"),
                         "http://127.0.0.1:18080")
        for value in ("http://192.168.1.2:18080", "http://a:b@127.0.0.1",
                      "http://127.0.0.1:18080?x=1", "http://127.0.0.1:18080/v1"):
            with self.subTest(value=value), self.assertRaises(m.QualificationError):
                m.validate_base_url(value)
        self.assertEqual(m.validate_base_url("https://source.example"), "https://source.example")

    def test_auth_headers_are_unredirected_and_errors_are_redacted(self):
        opened = []

        class Opener:
            def open(self, req, timeout):
                opened.append((req, timeout))
                return io.BytesIO(b'{"ok":true}')

        with mock.patch.object(m.request, "build_opener", return_value=Opener()):
            m.HttpClient("http://127.0.0.1:18080", KEY, 13).call("/v1/models")
        req, timeout = opened[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer " + KEY)
        self.assertEqual(req.get_header("X-api-key"), KEY)
        self.assertEqual(timeout, 13)
        self.assertIsNotNone(req.get_header("Authorization"))

    def test_http_status_and_network_errors_do_not_leak_secret(self):
        class Opener:
            def __init__(self, outcome):
                self.outcome = outcome

            def open(self, req, timeout):
                raise self.outcome

        for outcome in (error.HTTPError("http://SECRET", 302, "SECRET", {}, None),
                        error.URLError("SECRET"), OSError("SECRET")):
            with self.subTest(outcome=type(outcome).__name__):
                with mock.patch.object(m.request, "build_opener",
                                       return_value=Opener(outcome)):
                    with self.assertRaises(m.QualificationError) as caught:
                        m.HttpClient("http://127.0.0.1:18080", KEY, 1).call("/v1/models")
                self.assertNotIn("SECRET", str(caught.exception))
                self.assertNotIn(KEY, str(caught.exception))

    def test_api_key_environment_only_and_no_keyfile_cli(self):
        self.assertEqual(m.load_api_key({"API_KEY": KEY}), KEY)
        self.assertIsNone(m.load_api_key({}))
        with self.assertRaises(SystemExit):
            m.arguments(["--key-file", "secret.txt", "--output", "out.json"])

    def test_main_saves_a_redacted_smoke_report(self):
        class MainClient:
            def __init__(self, base_url, key, timeout):
                self.base_url = base_url

            def set_deadline(self, deadline):
                pass

            def abort(self):
                pass

        directory = Path(tempfile.mkdtemp())
        output = directory / "report.json"
        with mock.patch.dict(os.environ, {"API_KEY": KEY}), \
                mock.patch.object(m, "HttpClient", MainClient), \
                mock.patch.object(m, "run_smoke", return_value={"passed": True,
                                                                "status": "passed",
                                                                "gates": {}}):
            self.assertEqual(m.main(["--output", str(output), "--mode", "smoke"]), 0)
        text = output.read_text(encoding="utf-8")
        self.assertNotIn(KEY, text)
        report = json.loads(text)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["passed"])
        self.assertFalse(report["full_mixed_capacity_proved"])

    def test_output_is_never_overwritten(self):
        directory = Path(tempfile.mkdtemp())
        output = directory / "report.json"
        output.write_text("keep", encoding="utf-8")
        self.assertEqual(m.main(["--output", str(output), "--mode", "smoke"]), 1)
        self.assertEqual(output.read_text(encoding="utf-8"), "keep")
        self.assertFalse(m.write_report(output, {"passed": True}))
        self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_report_redaction_and_safe_settings(self):
        args = m.arguments(["--output", "/tmp/unused-mixed.json"])
        report = m.base_report(args)
        self.assertNotIn("api_key", json.dumps(report).lower())
        redacted = m.redact_report({"content": KEY, "messages": [KEY],
                                    "api_key": KEY, "ok": {"prompt": KEY, "value": 1}})
        self.assertNotIn(KEY, json.dumps(redacted))
        self.assertEqual(redacted["ok"], {"value": 1})

    def test_cli_examples_for_64k_and_final_runtime_cap(self):
        initial = m.arguments(["--mode", "mixed", "--long-context", "65536",
                               "--output", "/tmp/unused-mixed.json"])
        final = m.arguments(["--mode", "mixed", "--output", "/tmp/unused-mixed.json"])
        self.assertEqual(initial.long_context, 65536)
        self.assertEqual(final.long_context, 262144)
        self.assertEqual(final.warm_rounds, 2)
        policy = m.base_report(final)["sample_policy"]
        self.assertEqual(policy["cold_long_rounds"], 1)
        self.assertEqual(policy["warm_cached_long_rounds"], 2)
        self.assertEqual(policy["total_long_requests"], 3)
        self.assertEqual(policy["total_short_requests"], 9)
        self.assertFalse(policy["extra_live_second_long_probe"])


if __name__ == "__main__":
    unittest.main()


class RuntimeSplitTests(unittest.TestCase):
    def tearDown(self):
        m.configure_split(*m.DEFAULT_SPLIT)
        m.COLD_READ_POLICY = "overlap"

    def test_cold_read_policy_defaults_to_overlap_and_accepts_exclusive(self):
        m.arguments(["--output", "/tmp/never-written.json"])
        self.assertEqual(m.COLD_READ_POLICY, "overlap")
        m.arguments(["--output", "/tmp/never-written.json", "--cold-read-policy", "exclusive"])
        self.assertEqual(m.COLD_READ_POLICY, "exclusive")
        with mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                m.arguments(["--output", "/tmp/never-written.json", "--cold-read-policy", "parallel"])

    def test_default_split_is_the_live_one_long_256k_shape(self):
        args = m.arguments(["--output", "/tmp/never-written.json"])
        self.assertEqual((args.long_context, args.short_context), (262144, 32768))
        self.assertEqual(m.EXPECTED_RUNTIME["slot_limits"], [262144, 32768, 32768, 32768])

    def test_agent_split_sets_runtime_slots_and_defaults(self):
        args = m.arguments(["--output", "/tmp/never-written.json", "--runtime-split", "163840,65536"])
        self.assertEqual((args.long_context, args.short_context), (163840, 65536))
        self.assertEqual(m.EXPECTED_RUNTIME["max_context"], 163840)
        self.assertEqual(m.EXPECTED_RUNTIME["slot_limits"], [163840, 65536, 65536, 65536])
        self.assertEqual(m.eligible_slots(65536), (0, 1, 2, 3))
        self.assertEqual(m.eligible_slots(65537), (0,))
        payload = dict(m.EXPECTED_RUNTIME)
        self.assertTrue(m.check_runtime(payload)["passed"])
        payload["slot_limits"] = [262144, 32768, 32768, 32768]
        self.assertFalse(m.check_runtime(payload)["passed"])

    def test_invalid_splits_are_refused(self):
        for split in ("163840", "163840,65535", "262144,65536", "65536,98304", "x,y", "90112,90112,1"):
            with self.subTest(split=split):
                with mock.patch("sys.stderr", new=io.StringIO()):
                    with self.assertRaises(SystemExit):
                        m.arguments(["--output", "/tmp/never-written.json", "--runtime-split", split])
        self.assertEqual(m.EXPECTED_RUNTIME["slot_limits"], [262144, 32768, 32768, 32768])

    def test_long_context_cannot_exceed_the_configured_split(self):
        with mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                m.arguments(["--output", "/tmp/never-written.json", "--runtime-split", "163840,65536",
                             "--long-context", "262144"])
