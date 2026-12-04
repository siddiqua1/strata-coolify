"""Focused contract tests for the short Inkling screen; no live network or GPU."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
from urllib import error


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "benchmark_inkling", ROOT / "scripts" / "benchmark-inkling.py")
b = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(b)
FIXTURES = b.build_fixtures()
SHORT = FIXTURES["short"]
MEDIUM = FIXTURES["medium"]
SENTINEL = "sentinel-benchmark-api-key-never-persisted"


def sse(value):
    return b"data: " + json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n\n"


def stream_lines(usage=None, timings=None, with_usage=True, with_done=True):
    if usage is None:
        usage = {"prompt_tokens": 1000, "completion_tokens": 7, "total_tokens": 1007}
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "checking the notes"}}]},
        {"choices": [{"index": 0, "delta": {"content": "final answer text"}}]},
        {"choices": [], "usage": usage if with_usage else None},
    ]
    if timings is not None:
        events[-1]["timings"] = timings
    lines = [sse(event) for event in events]
    if with_done:
        lines.append(b"data: [DONE]\n\n")
    return lines


class FakeResponse:
    def __init__(self, lines):
        self.lines = list(lines)
        self.closed = False
        self.read_limits = []

    def readline(self, limit=-1):
        self.read_limits.append(limit)
        line = self.lines.pop(0) if self.lines else b""
        return line[:limit] if limit is not None and limit >= 0 else line

    def close(self):
        self.closed = True


class FakeHttp:
    timeout = 300

    def __init__(self, response=None, factory=None):
        self.response = response
        self.factory = factory
        self.payloads = []
        self.lock = threading.Lock()

    def open(self, payload):
        with self.lock:
            self.payloads.append(payload)
        return self.factory(payload) if self.factory else self.response


class Clock:
    def __init__(self, *values):
        self.values = list(values)
        self.index = 0

    def __call__(self):
        if self.index >= len(self.values):
            raise AssertionError("benchmark clock exhausted")
        value = self.values[self.index]
        self.index += 1
        return value


def measure(lines=None, usage=None, timings=None, ticks=(100.0, 100.1, 100.3, 100.7, 101.0, 101.2),
            reasoning_effort=None):
    response = FakeResponse(stream_lines(usage=usage, timings=timings) if lines is None else lines)
    http = FakeHttp(response)
    options = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
    record, timing = b.measure_request(
        http, "inkling-2-mini", SHORT, 64, 123, clock=Clock(*ticks), **options)
    return record, timing, http, response


class FixtureTests(unittest.TestCase):
    def test_fixtures_are_frozen_english_records_and_hashes_match(self):
        rebuilt = b.build_fixtures()
        self.assertEqual(rebuilt, FIXTURES)
        self.assertEqual(b.fixture_bytes(rebuilt), b.fixture_bytes(FIXTURES))
        for entry in (SHORT, MEDIUM, *rebuilt["concurrent"]):
            self.assertEqual(hashlib.sha256(entry["content"].encode("utf-8")).hexdigest(),
                             entry["sha256"])
            self.assertEqual(entry["characters"], len(entry["content"]))
            self.assertGreater(entry["words"], 100)
            self.assertRegex(entry["content"], r"\bRecord 1:")
            self.assertRegex(entry["content"].casefold(), "technical explanation|engineering notes")
            self.assertIsNone(re.search(r"\b[0-9a-f]{16,}\b", entry["content"]))
        self.assertGreater(SHORT["approx_tokens_estimate"], 850)
        self.assertLess(SHORT["approx_tokens_estimate"], 1150)
        self.assertGreater(MEDIUM["approx_tokens_estimate"], 7000)
        self.assertLess(MEDIUM["approx_tokens_estimate"], 8600)
        self.assertLess(SHORT["characters"], MEDIUM["characters"])
        self.assertEqual(len(rebuilt["concurrent"]), 4)
        contents = [entry["content"] for entry in rebuilt["concurrent"]]
        self.assertEqual(len(set(contents)), 4)
        self.assertEqual(len({entry["content"].splitlines()[0] for entry in rebuilt["concurrent"]}), 4)
        self.assertEqual(len(set(rebuilt["concurrent"][0]["content"].splitlines()[:2])), 2)

    def test_prompt_file_roundtrip_is_byte_identical_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            fixtures = b.build_fixtures()
            b.write_prompt_file(path, fixtures)
            raw = path.read_bytes()
            self.assertEqual(raw, b.fixture_bytes(fixtures))
            loaded, raw_hash = b.read_prompt_file(path)
            self.assertEqual(raw_hash, hashlib.sha256(raw).hexdigest())
            self.assertEqual(loaded, fixtures)
            with self.assertRaises(b.BenchmarkError):
                b.write_prompt_file(path, fixtures)
            self.assertEqual(path.read_bytes(), raw)

    def test_prompt_file_tampering_and_bad_shapes_are_rejected(self):
        document = json.loads(b.fixture_bytes(b.build_fixtures()))
        cases = []
        wrong_content = json.loads(json.dumps(document))
        wrong_content["fixtures"]["short"]["content"] += " tampered"
        cases.append(wrong_content)
        wrong_hash = json.loads(json.dumps(document))
        wrong_hash["fixtures"]["short"]["sha256"] = "0" * 64
        cases.append(wrong_hash)
        wrong_length = json.loads(json.dumps(document))
        wrong_length["fixtures"]["concurrent"].pop()
        cases.append(wrong_length)
        wrong_version = json.loads(json.dumps(document))
        wrong_version["fixture_version"] = 999
        cases.append(wrong_version)
        with tempfile.TemporaryDirectory() as directory:
            for index, case in enumerate(cases):
                with self.subTest(case=index):
                    path = Path(directory) / ("bad-%d.json" % index)
                    path.write_text(json.dumps(case), encoding="utf-8")
                    with self.assertRaises(b.BenchmarkError) as caught:
                        b.read_prompt_file(path)
                    self.assertNotIn("tampered", str(caught.exception))

    def test_write_prompts_is_offline_and_does_not_touch_api_key_or_network(self):
        class NoApiKeyEnv(dict):
            def get(self, key, default=None):
                if key == "API_KEY":
                    raise AssertionError("fixture mode read API_KEY")
                return super().get(key, default)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            with mock.patch.object(b.os, "environ", NoApiKeyEnv()), \
                    mock.patch.object(b, "Client", side_effect=AssertionError("network client")), \
                    mock.patch.object(b.request, "build_opener", side_effect=AssertionError("network opener")):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(b.main(["--write-prompts", str(path)]), 0)
            self.assertNotIn(SENTINEL.encode(), path.read_bytes())
            original = path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(b.main(["--write-prompts", str(path)]), 1)
            self.assertEqual(path.read_bytes(), original)


class UrlAndClientTests(unittest.TestCase):
    def test_url_validation(self):
        for url in ("http://127.0.0.1:18080/v1", "http://localhost:18080/v1/",
                    "http://[::1]:18080/v1", "https://bench.example/v1"):
            with self.subTest(url=url):
                self.assertTrue(b.validate_base_url(url).startswith(url.split("/v1")[0]))
        secret = "user:secret@example.invalid"
        for url in ("http://192.168.1.5/v1", "http://example.invalid/v1",
                    "http://127.0.0.1:18080/v1?key=secret",
                    "http://127.0.0.1:18080/v1#secret", "ftp://127.0.0.1/v1",
                    "http://" + secret + "/v1", "https://user@bench.example/v1",
                    "http://127.0.0.1:not-a-port/v1", "not-a-url",
                    "http://127.0.0.1/v1\nInjected: yes"):
            with self.subTest(url=url):
                with self.assertRaises(b.BenchmarkError) as caught:
                    b.validate_base_url(url)
                self.assertNotIn("secret", str(caught.exception).lower())

    def test_api_key_is_optional_but_control_characters_are_refused(self):
        self.assertIsNone(b.load_api_key({}))
        self.assertIsNone(b.load_api_key({"API_KEY": ""}))
        self.assertEqual(b.load_api_key({"API_KEY": " token "}), " token ")
        for value in (123, None, "line\nbreak", "tab\tkey", "del\x7fkey"):
            with self.subTest(value=value):
                with self.assertRaises(b.BenchmarkError) as caught:
                    b.load_api_key({"API_KEY": value})
                self.assertNotIn("secret", str(caught.exception).lower())

    def test_request_shape_headers_timeout_and_no_credential_forwarding(self):
        opener = mock.Mock()
        opener.open.return_value = object()
        with mock.patch.object(b.request, "build_opener", return_value=opener) as build:
            client = b.Client("http://127.0.0.1:18080/v1/", "SECRET", 12)
            self.assertEqual(client.open({"messages": []}), opener.open.return_value)
        req = opener.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:18080/v1/chat/completions")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer SECRET")
        self.assertIn("Authorization", req.unredirected_hdrs)
        self.assertNotIn("Authorization", req.headers)
        self.assertEqual(json.loads(req.data), {"messages": []})
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 12)
        handlers = build.call_args.args
        self.assertTrue(any(isinstance(handler, b._NoRedirect) for handler in handlers))
        self.assertTrue(any(isinstance(handler, b.request.ProxyHandler) for handler in handlers))
        self.assertIsNone(b._NoRedirect().redirect_request(
            req, None, 302, "Found", {}, "https://other.example/v1/chat/completions"))

    def test_missing_api_key_sends_no_authorization_header(self):
        opener = mock.Mock()
        opener.open.return_value = object()
        with mock.patch.object(b.request, "build_opener", return_value=opener):
            b.Client("http://127.0.0.1:18080/v1", None, 1).open({})
        req = opener.open.call_args.args[0]
        self.assertIsNone(req.get_header("Authorization"))

    def test_client_public_constructor_exposes_and_validates_reasoning_effort(self):
        base_url = "http://127.0.0.1:18080/v1"
        self.assertEqual(b.Client(base_url, None, 1).reasoning_effort, "minimal")
        for effort in ("none", "minimal", "low", "medium", "high"):
            with self.subTest(effort=effort):
                self.assertEqual(b.Client(base_url, None, 1, reasoning_effort=effort).reasoning_effort,
                                 effort)
        for effort in ("", "disabled", "extreme", None):
            with self.subTest(effort=effort):
                with self.assertRaises(b.BenchmarkError) as caught:
                    b.Client(base_url, None, 1, reasoning_effort=effort)
                self.assertNotIn("SECRET", str(caught.exception))

    def test_http_and_network_errors_are_generic(self):
        cases = [error.HTTPError("http://SECRET", 401, "SECRET body", {}, None),
                 error.URLError("SECRET"), OSError("SECRET"), ValueError("SECRET")]
        for exc in cases:
            with self.subTest(exc=type(exc)):
                opener = mock.Mock()
                opener.open.side_effect = exc
                with mock.patch.object(b.request, "build_opener", return_value=opener):
                    with self.assertRaises(b.BenchmarkError) as caught:
                        b.Client("http://127.0.0.1:18080/v1", "SECRET", 1).open({})
                self.assertNotIn("SECRET", str(caught.exception))
                self.assertNotIn("body", str(caught.exception).lower())
                if isinstance(exc, error.HTTPError):
                    self.assertIn("401", str(caught.exception))


class StreamTests(unittest.TestCase):
    def test_usage_not_frames_and_payload_contract(self):
        record, timing, http, response = measure()
        self.assertEqual(timing, (100.0, 100.3, 100.7, 101.2))
        self.assertTrue(response.closed)
        payload = http.payloads[0]
        self.assertEqual(payload["model"], "inkling-2-mini")
        self.assertEqual(payload["messages"], [{"role": "user", "content": SHORT["content"]}])
        self.assertEqual(payload["max_tokens"], 64)
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["seed"], 123)
        self.assertIs(payload["stream"], True)
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertIs(payload["cache_prompt"], False)
        self.assertEqual(payload["reasoning_effort"], "minimal")
        self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "minimal"})
        self.assertEqual(record["usage"], {"prompt_tokens": 1000, "completion_tokens": 7,
                                           "total_tokens": 1007})
        self.assertAlmostEqual(record["time_to_first_semantic_seconds"], 0.3)
        self.assertAlmostEqual(record["last_semantic_seconds"], 0.7)
        self.assertAlmostEqual(record["semantic_window_seconds"], 0.4)
        self.assertAlmostEqual(record["request_wall_seconds"], 1.2)
        self.assertAlmostEqual(record["estimated_decode_tps"], 17.5)
        self.assertEqual(record["decode_tps_source"], "semantic_event_window_estimate")
        self.assertIsNone(record["server_decode_tps"])
        self.assertEqual(record["fixture"], "short")
        self.assertEqual(record["fixture_sha256"], SHORT["sha256"])
        self.assertNotIn("content", record)
        self.assertNotIn(SHORT["content"], json.dumps(record))

    def test_explicit_reasoning_effort_reaches_both_payload_fields(self):
        for effort in ("none", "minimal", "low", "medium", "high"):
            with self.subTest(effort=effort):
                _, _, http, _ = measure(reasoning_effort=effort)
                payload = http.payloads[0]
                self.assertEqual(payload["reasoning_effort"], effort)
                self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": effort})

    def test_measure_request_uses_the_client_public_reasoning_effort(self):
        http = FakeHttp(FakeResponse(stream_lines()))
        http.reasoning_effort = "none"
        b.measure_request(http, "inkling-2-mini", SHORT, 64, 123,
                          clock=Clock(100.0, 100.1, 100.3, 100.7, 101.0, 101.2))
        payload = http.payloads[0]
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "none"})

    def test_default_measure_request_keeps_minimal_payload_effort(self):
        _, _, http, _ = measure()
        payload = http.payloads[0]
        self.assertEqual(payload["reasoning_effort"], "minimal")
        self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "minimal"})

    def test_reasoning_first_delta_and_exact_server_timing_counts(self):
        usage = {"prompt_tokens": 500, "completion_tokens": 9, "total_tokens": 509,
                 "completion_tokens_details": {"reasoning_tokens": 4}}
        record, timing, _, _ = measure(
            usage=usage, timings={"prompt_ms": 250, "predicted_ms": 300,
                                  "prompt_n": 500, "predicted_n": 9})
        self.assertEqual(timing[1], 100.3)
        self.assertAlmostEqual(record["time_to_first_semantic_seconds"], 0.3)
        self.assertEqual(record["server_prompt_ms"], 250)
        self.assertEqual(record["server_predicted_ms"], 300)
        self.assertEqual(record["server_prefill_tokens"], 500)
        self.assertEqual(record["server_predicted_tokens"], 9)
        self.assertAlmostEqual(record["server_prefill_tps"], 2000.0)
        self.assertAlmostEqual(record["server_decode_tps"], 30.0)
        self.assertEqual(record["server_prefill_tps_source"], "timings.prompt_n")
        self.assertEqual(record["server_decode_tps_source"], "timings.predicted_n")
        self.assertEqual(record["decode_tps_source"], "server_timings_predicted_n")
        self.assertIsNone(record["usage_prefill_tps"])
        self.assertIsNone(record["usage_decode_tps"])
        self.assertIsNone(record["estimated_decode_tps"])
        self.assertEqual(record["usage"]["reasoning_tokens"], 4)
        self.assertIn("reasoning", record["completion_token_scope"])

    def test_server_rates_use_timing_counts_not_usage_tokens(self):
        usage = {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050}
        record, _, _, _ = measure(
            usage=usage, timings={"prompt_ms": 500, "predicted_ms": 200,
                                  "prompt_n": 100, "predicted_n": 7})
        self.assertEqual(record["server_prefill_tokens"], 100)
        self.assertEqual(record["server_predicted_tokens"], 7)
        self.assertAlmostEqual(record["server_prefill_tps"], 200.0)
        self.assertAlmostEqual(record["server_decode_tps"], 35.0)
        self.assertEqual(record["decode_tps_source"], "server_timings_predicted_n")

    def test_missing_timing_counts_are_labelled_usage_fallbacks_not_exact(self):
        usage = {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050}
        record, _, _, _ = measure(
            usage=usage, timings={"prompt_ms": 500, "predicted_ms": 200})
        self.assertIsNone(record["server_prefill_tokens"])
        self.assertIsNone(record["server_predicted_tokens"])
        self.assertIsNone(record["server_prefill_tps"])
        self.assertIsNone(record["server_decode_tps"])
        self.assertIsNone(record["server_prefill_tps_source"])
        self.assertIsNone(record["server_decode_tps_source"])
        self.assertAlmostEqual(record["usage_prefill_tps"], 2000.0)
        self.assertAlmostEqual(record["usage_decode_tps"], 250.0)
        self.assertEqual(record["usage_prefill_tps_source"], "usage.prompt_tokens")
        self.assertEqual(record["usage_decode_tps_source"],
                         "usage.completion_tokens_with_server_predicted_ms")
        self.assertEqual(record["decode_tps_source"],
                         "usage_completion_tokens_with_server_predicted_ms")
        self.assertIsNone(record["estimated_decode_tps"])

    def test_oversized_event_read_is_bounded_and_refused(self):
        response = FakeResponse([b"data: " + b"x" * (b.MAX_EVENT_BYTES + 10) + b"\n"])
        with self.assertRaises(b.BenchmarkError) as caught:
            b.measure_request(FakeHttp(response), "inkling-2-mini", SHORT, 64, 123,
                              clock=lambda: 100.0)
        self.assertTrue(response.closed)
        self.assertIn("size limit", str(caught.exception))
        self.assertEqual(response.read_limits, [b.MAX_EVENT_BYTES + 1])

    def test_incomplete_stream_missing_usage_and_bad_json_are_refused(self):
        cases = [
            (stream_lines(with_done=False), "DONE"),
            (stream_lines(with_usage=False), "usage"),
            (stream_lines(usage={"prompt_tokens": 10}), "usage"),
            (stream_lines(usage={"prompt_tokens": 10, "completion_tokens": True}), "usage"),
            ([sse({"choices": [{"delta": {"content": "SECRET"}}]}), b"data: {broken SECRET\n\n"],
             "JSON"),
            ([b'{"error":"SECRET"}\n'], "DONE"),
        ]
        for lines, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic, lines=lines[:1]):
                response = FakeResponse(lines)
                with self.assertRaises(b.BenchmarkError) as caught:
                    b.measure_request(FakeHttp(response), "inkling-2-mini", SHORT,
                                      64, 123, clock=lambda: 100.0)
                self.assertTrue(response.closed)
                self.assertIn(diagnostic, str(caught.exception))
                self.assertNotIn("SECRET", str(caught.exception))
                self.assertNotIn(SHORT["content"], str(caught.exception))

    def test_parallel_metrics_use_explicit_request_wall_label_and_overlap(self):
        records = [{"usage": {"completion_tokens": tokens}} for tokens in (10, 20, 30, 40)]
        timings = [(10.0, 10.5, 11.5, 12.0), (10.1, 10.6, 12.0, 12.5),
                   (10.2, 10.7, 11.8, 12.2), (10.05, 10.55, 12.2, 13.0)]
        result = b.parallel_metrics(records, timings)
        self.assertEqual(result["requests"], 4)
        self.assertEqual(result["total_completion_tokens"], 100)
        self.assertAlmostEqual(result["batch_wall_seconds"], 3.0)
        self.assertAlmostEqual(result["request_wall_aggregate_tps"], 100 / 3.0)
        self.assertIn("request_wall_aggregate_tps", result)
        self.assertIn("sum", result["request_wall_aggregate_tps_scope"].lower())
        self.assertIn("batch_wall", result["request_wall_aggregate_tps_scope"])
        self.assertAlmostEqual(result["overlap_seconds"], 0.8)
        self.assertIn("min", result["overlap_definition"].lower())
        self.assertIsNone(result["active_window_aggregate_tps"])
        self.assertIn("token counters", result["active_window_aggregate_tps_unavailable_reason"])

    def test_medians_report_their_sample_counts_and_rate_sources(self):
        first, _, _, _ = measure()
        second, _, _, _ = measure(
            usage={"prompt_tokens": 500, "completion_tokens": 9, "total_tokens": 509},
            timings={"prompt_ms": 250, "predicted_ms": 200,
                     "prompt_n": 500, "predicted_n": 9},
            ticks=(200.0, 200.1, 200.2, 200.6, 201.0, 201.2))
        summary = b.summarize([first, second])
        self.assertEqual(summary["sample_count"], 2)
        self.assertAlmostEqual(summary["median_server_decode_tps"], 45.0)
        self.assertEqual(summary["server_decode_sample_count"], 1)
        self.assertAlmostEqual(summary["median_estimated_decode_tps"], 17.5)
        self.assertEqual(summary["estimated_decode_sample_count"], 1)
        self.assertEqual(summary["median_prompt_tokens"], 750)
        self.assertEqual(summary["prompt_token_sample_count"], 2)
        self.assertEqual(summary["median_completion_tokens"], 8)
        self.assertEqual(summary["completion_token_sample_count"], 2)
        self.assertEqual(summary["time_to_first_semantic_sample_count"], 2)


class MainTests(unittest.TestCase):
    def test_successful_screen_is_labeled_and_persists_no_secret_or_response_text(self):
        fake = FakeHttp(factory=lambda payload: FakeResponse(stream_lines(
            timings={"prompt_ms": 100, "predicted_ms": 100, "prompt_n": 1000, "predicted_n": 7})))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "screen.json"
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake) as client:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(b.main(["--label", "unit-screen", "--output", str(output),
                                             "--samples", "1", "--output-tokens", "64"]), 0)
            report_text = output.read_text(encoding="utf-8")
            report = json.loads(report_text)
        self.assertNotIn(SENTINEL, report_text)
        self.assertNotIn("final answer text", report_text)
        self.assertNotIn("reasoning step", report_text)
        self.assertNotIn(SHORT["content"][:60], report_text)
        self.assertNotIn("Authorization", report_text)
        self.assertIs(report["screen_only"], True)
        self.assertIs(report["qualification"], False)
        self.assertEqual(report["short"]["summary"]["sample_count"], 1)
        self.assertEqual(report["short"]["samples"][0]["usage"]["completion_tokens"], 7)
        self.assertEqual(report["medium"]["summary"]["sample_count"], 1)
        self.assertEqual(report["concurrent"]["requests"], 4)
        self.assertIsNone(report["concurrent"]["active_window_aggregate_tps"])
        self.assertIn("request_wall_aggregate_tps", report["concurrent"])
        self.assertIn("overlap_seconds", report["concurrent"])
        self.assertEqual(report["fixtures"]["short"]["sha256"], SHORT["sha256"])
        self.assertEqual(report["fixtures"]["medium"]["sha256"], MEDIUM["sha256"])
        self.assertEqual(report["settings"]["cache_prompt"], False)
        self.assertEqual(report["settings"]["max_tokens"], 64)
        client.assert_called_once()
        self.assertEqual(client.call_args.args[:2], ("http://127.0.0.1:18080/v1", SENTINEL))
        payloads = fake.payloads
        self.assertEqual(len(payloads), 6)
        self.assertEqual(sorted(payload["seed"] for payload in payloads), [123, 123, 123, 124, 125, 126])
        concurrent_contents = {payload["messages"][0]["content"] for payload in payloads[-4:]}
        self.assertEqual(len(concurrent_contents), 4)
        self.assertNotIn(SHORT["content"], concurrent_contents)
        for payload in payloads:
            self.assertEqual(payload["temperature"], 0)
            self.assertIs(payload["cache_prompt"], False)
            self.assertIs(payload["stream"], True)
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            self.assertEqual(payload["reasoning_effort"], "minimal")
            self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "minimal"})

    def test_explicit_none_reaches_all_generation_payloads_and_report_metadata(self):
        fake = FakeHttp(factory=lambda payload: FakeResponse(stream_lines(
            timings={"prompt_ms": 100, "predicted_ms": 100, "prompt_n": 1000, "predicted_n": 7})))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "none.json"
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake) as client:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(b.main(["--label", "none-screen", "--output", str(output),
                                             "--reasoning-effort", "none"]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(fake.payloads), 7)
        for payload in fake.payloads:
            self.assertEqual(payload["reasoning_effort"], "none")
            self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "none"})
        for payload in fake.payloads[-4:]:
            self.assertEqual(payload["reasoning_effort"], "none")
            self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "none"})
        self.assertEqual(report["settings"]["reasoning_effort"], "none")
        self.assertEqual(report["settings"]["chat_template_kwargs"], {"reasoning_effort": "none"})
        self.assertEqual(report["requested_reasoning_effort"], "none")
        self.assertEqual(client.call_args.args[3], "none")

    def test_default_screen_keeps_minimal_effort_in_every_payload_and_report(self):
        fake = FakeHttp(factory=lambda payload: FakeResponse(stream_lines(
            timings={"prompt_ms": 100, "predicted_ms": 100, "prompt_n": 1000, "predicted_n": 7})))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "default-effort.json"
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(b.main(["--label", "default-effort", "--output", str(output),
                                             "--samples", "1"]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(fake.payloads), 6)
        for payload in fake.payloads:
            self.assertEqual(payload["reasoning_effort"], "minimal")
            self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "minimal"})
        self.assertEqual(report["settings"]["reasoning_effort"], "minimal")
        self.assertEqual(report["settings"]["chat_template_kwargs"], {"reasoning_effort": "minimal"})
        self.assertEqual(report["requested_reasoning_effort"], "minimal")

    def test_reasoning_effort_cli_defaults_to_minimal_and_refuses_unsupported_levels(self):
        args = b.arguments(["--label", "effort-default", "--output", "report.json"])
        self.assertEqual(args.reasoning_effort, "minimal")
        for effort in ("none", "minimal", "low", "medium", "high"):
            with self.subTest(effort=effort):
                args = b.arguments(["--label", "effort", "--output", "report.json",
                                    "--reasoning-effort", effort])
                self.assertEqual(args.reasoning_effort, effort)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid-effort.json"
            with mock.patch.object(b, "Client", side_effect=AssertionError("network")) as client, \
                    mock.patch.object(b, "load_api_key", side_effect=AssertionError("key read")), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    b.main(["--label", "invalid-effort", "--output", str(output),
                            "--reasoning-effort", "extreme"])
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(output.exists())
            self.assertNotIn("SECRET", stdout.getvalue())
            client.assert_not_called()

    def test_default_screen_runs_two_short_one_medium_and_one_four_way_round(self):
        fake = FakeHttp(factory=lambda payload: FakeResponse(stream_lines(
            timings={"prompt_ms": 100, "predicted_ms": 100, "prompt_n": 1000, "predicted_n": 7})))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "default.json"
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(b.main(["--label", "default-screen", "--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(fake.payloads), 7)
        self.assertEqual(report["short"]["samples_requested"], 2)
        self.assertEqual(report["short"]["summary"]["sample_count"], 2)
        self.assertEqual(report["medium"]["summary"]["sample_count"], 1)
        self.assertEqual(report["concurrent"]["rounds"], 1)
        self.assertEqual(sorted(payload["seed"] for payload in fake.payloads),
                         [123, 123, 123, 124, 124, 125, 126])
        concurrent_contents = {payload["messages"][0]["content"] for payload in fake.payloads[-4:]}
        self.assertEqual(len(concurrent_contents), 4)

    def test_failed_medium_or_concurrent_preserves_completed_phases(self):
        for fail_at, medium_expected in ((2, False), (3, True)):
            with self.subTest(fail_at=fail_at):
                calls = 0
                lock = threading.Lock()

                def factory(payload):
                    nonlocal calls
                    with lock:
                        calls += 1
                        current = calls
                    if current == fail_at:
                        raise RuntimeError("SECRET")
                    return FakeResponse(stream_lines(
                        timings={"prompt_ms": 100, "predicted_ms": 100,
                                 "prompt_n": 1000, "predicted_n": 7}))

                fake = FakeHttp(factory=factory)
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "partial.json"
                    with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                            mock.patch.object(b, "Client", return_value=fake), \
                            contextlib.redirect_stdout(io.StringIO()):
                        rc = b.main(["--label", "partial-screen", "--output", str(output),
                                     "--samples", "1"])
                    report_text = output.read_text(encoding="utf-8")
                    report = json.loads(report_text)
                self.assertEqual(rc, 1)
                self.assertEqual(report["short"]["summary"]["sample_count"], 1)
                self.assertEqual(report["short"]["samples"][0]["usage"]["completion_tokens"], 7)
                self.assertEqual(report["medium"] is not None, medium_expected)
                self.assertIsNone(report["concurrent"])
                self.assertIn("error", report)
                self.assertNotIn(SENTINEL, report_text)
                self.assertNotIn("SECRET", report_text)

    def test_prompt_file_is_the_byte_source_for_a_live_shaped_run(self):
        fake = FakeHttp(factory=lambda payload: FakeResponse(stream_lines(
            timings={"prompt_ms": 100, "predicted_ms": 100, "prompt_n": 1000, "predicted_n": 7})))
        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory) / "prompts.json"
            output = Path(directory) / "report.json"
            b.write_prompt_file(prompts)
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(b.main(["--label", "file-screen", "--output", str(output),
                                         "--samples", "1", "--prompt-file", str(prompts)]), 0)
            report_text = output.read_text(encoding="utf-8")
            report = json.loads(report_text)
            loaded, raw_hash = b.read_prompt_file(prompts)
        self.assertEqual(report["prompt_source"], {"source": "file", "file_sha256": raw_hash})
        self.assertEqual(report["fixtures"]["short"]["sha256"], loaded["short"]["sha256"])
        self.assertEqual(fake.payloads[0]["messages"][0]["content"], loaded["short"]["content"])
        self.assertEqual(len(fake.payloads), 6)
        self.assertNotIn(SENTINEL, report_text)

    def test_invalid_api_key_is_refused_before_network_and_not_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bad-key.json"
            with mock.patch.dict(os.environ, {"API_KEY": "bad\n" + SENTINEL}), \
                    mock.patch.object(b, "Client", side_effect=AssertionError("network")), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(b.main(["--label", "bad-key-screen", "--output", str(output)]), 1)
            report_text = output.read_text(encoding="utf-8")
        self.assertNotIn(SENTINEL, report_text)
        self.assertNotIn(SENTINEL, stdout.getvalue())
        self.assertIn("error", json.loads(report_text))

    def test_error_report_is_sanitized(self):
        fake = mock.Mock()
        fake.open.side_effect = RuntimeError("SECRET " + SENTINEL)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failed.json"
            with mock.patch.dict(os.environ, {"API_KEY": SENTINEL}), \
                    mock.patch.object(b, "Client", return_value=fake), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(b.main(["--label", "failed-screen", "--output", str(output)]), 1)
            report_text = output.read_text(encoding="utf-8")
            self.assertNotIn(SENTINEL, report_text)
            self.assertNotIn("SECRET", report_text)
            self.assertNotIn("Traceback", report_text)
            self.assertIn("error", json.loads(report_text))
            self.assertNotIn(SENTINEL, stdout.getvalue())

    def test_existing_output_is_refused_before_any_api_key_or_network_use(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "exists.json"
            output.write_text("original", encoding="utf-8")
            with mock.patch.object(b, "load_api_key", side_effect=AssertionError("key read")), \
                    mock.patch.object(b, "Client", side_effect=AssertionError("network")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(b.main(["--label", "unit-screen", "--output", str(output)]), 1)
            self.assertEqual(output.read_text(encoding="utf-8"), "original")

    def test_help_lists_the_supported_surface(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "benchmark-inkling.py"), "--help"],
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--base-url", "--model", "--label", "--output", "--samples",
                     "--output-tokens", "--timeout", "--prompt-file", "--write-prompts",
                     "--reasoning-effort"):
            self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main()
