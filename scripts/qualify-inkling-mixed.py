#!/usr/bin/env python3
"""Qualify one real Strata HTTP shared-pool long request plus three shorts.

This is a semantic qualification, not a throughput screen. It sends one
Anthropic long-context request and three concurrent OpenAI short requests per
round, validates answers from assistant final text only, and records actual
server usage and request/semantic overlap. The script never starts, stops, or
deploys a server and never reads a credential file.

The host helper window is about one hour including restoration. The default
45-minute deadline therefore returns an INCONCLUSIVE partial report instead of
waiting forever or claiming capacity from a cold request that never finished.
Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import threading
import time
from urllib import error, parse, request


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the existing hardened URL/key helpers and metrics/parsers unchanged.
b = _load_script("benchmark_inkling_for_mixed", "benchmark-inkling.py")
q = _load_script("qualify_inkling_for_mixed", "qualify-inkling.py")

SCHEMA_VERSION = 1
TOOL = "qualify-inkling-mixed"
ALIAS = "inkling-2-mini"
WRONG_KEY = "wrong-key-for-qualification-negative-check"
ARCHIVE_SEED = 20261124
FIXTURE_VERSION = 1
TARGET_TOLERANCE = 64
MIN_EXPLANATION_WORDS = 80
MAX_BODY_BYTES = 1 << 20
MAX_SSE_LINE_BYTES = 1 << 20
MAX_STREAM_BYTES = 16 << 20
MAX_ARCHIVE_RECORDS = 65536
SHORT_REQUEST_COUNT = 3
SHORT_REASONING_EFFORT = "none"
QUALIFICATION_SCOPE = (
    "one long 256K-class retrieval request plus three short structured-text "
    "requests, with actual request overlap; this is not a coding/SWE-parity "
    "or throughput qualification"
)
TOKEN_ACCOUNTING = (
    "server usage only (Anthropic message_start/message_delta and OpenAI "
    "stream usage); SSE events and frames are never counted as tokens"
)
EXPECTED_RUNTIME = {
    "schema_version": 1,
    "engine": "strata-inkling",
    "context_mode": "shared-paged",
    "max_context": 262144,
    "parallel": 4,
    "kv_token_budget": 360448,
    "short_context": 32768,
    "long_slot": 0,
    "slot_limits": [262144, 32768, 32768, 32768],
    "strict_device": True,
    "preallocated": True,
    "native_patch": "bounded-kv-v1",
    "loaded": True,
}
KV_TOKEN_BUDGET = 360448
DEFAULT_SPLIT = (262144, 32768)
# "overlap": short workers must make progress during the cold long read (the
# earlier policy).  "exclusive": the runtime gives a cold read the engine to
# itself, so no short delta may land inside the cold long read, and the shorts
# must finish within EXCLUSIVE_SHORT_DONE_S of the long request's first token.
COLD_READ_POLICIES = ("overlap", "exclusive")
COLD_READ_POLICY = "overlap"
EXCLUSIVE_SHORT_DONE_S = 120.0


def configure_split(max_context, short_context):
    """Point EXPECTED_RUNTIME at one split of the memory-qualified KV budget.

    The runtime accepts any 64-aligned one-long/three-short split of the 360448
    budget with short windows from 32768 up to the long window; the qualification
    must expect exactly the split the candidate recipe configures.
    """
    if (type(max_context) is not int or type(short_context) is not int
            or max_context % 64 or short_context % 64
            or not 32768 <= short_context <= max_context
            or max_context + 3 * short_context != KV_TOKEN_BUDGET):
        raise QualificationError("runtime split must be an aligned one-long/three-short split of 360448")
    EXPECTED_RUNTIME.update(max_context=max_context, short_context=short_context,
                            slot_limits=[max_context] + [short_context] * 3)
    return dict(EXPECTED_RUNTIME)


BAD_URL = "base URL must be HTTP(S), loopback for HTTP, and contain no userinfo, query, fragment, or API path"
COUNT_ENDPOINT = "/v1/messages/count_tokens"
LONG_ENDPOINT = "/v1/messages"
SHORT_ENDPOINT = "/v1/chat/completions"
FORBIDDEN_REPORT_KEYS = frozenset({
    "content", "messages", "prompt", "prompts", "text", "raw_text", "final_text",
    "reasoning", "reasoning_content", "thinking_text", "api_key", "authorization",
    "x-api-key", "needles", "answers", "answer", "document",
})


class QualificationError(Exception):
    """An intentionally credential-free diagnostic."""


class DeadlineExceeded(QualificationError):
    """The total wall-clock deadline expired."""


class HttpStatusError(QualificationError):
    """A bounded HTTP status without a server body or URL."""

    def __init__(self, status: int):
        super().__init__("HTTP request failed (status %d)" % status)
        self.status = status


class RequestTimeout(QualificationError):
    """A per-request network timeout, not a semantic failure."""


class Deadline:
    def __init__(self, seconds: float, clock=time.monotonic):
        self.seconds = float(seconds)
        self.clock = clock
        self.end = clock() + self.seconds

    def remaining(self) -> float:
        return self.end - self.clock()

    def check(self) -> None:
        if self.remaining() <= 0:
            raise DeadlineExceeded("total qualification deadline exceeded")

    def bounded(self, timeout: float) -> float:
        self.check()
        return max(0.001, min(float(timeout), self.remaining()))


def validate_base_url(value: str) -> str:
    """Loopback HTTP or HTTPS, no userinfo/query/fragment, no API path."""
    try:
        parsed = parse.urlsplit(value)
        base = b.validate_base_url(value)
    except (b.BenchmarkError, ValueError, TypeError):
        raise QualificationError(BAD_URL) from None
    if parsed.path not in ("", "/"):
        raise QualificationError(BAD_URL)
    return base


def load_api_key(environ=None):
    try:
        return b.load_api_key(os.environ if environ is None else environ)
    except b.BenchmarkError:
        raise QualificationError("API_KEY must be a single-line string") from None


def _remaining_or_raise(deadline: Deadline | None) -> float | None:
    if deadline is None:
        return None
    deadline.check()
    return deadline.remaining()


class HttpClient:
    """Bounded JSON/SSE client, with unredirected auth and proxies disabled."""

    def __init__(self, base_url, api_key, timeout, clock=time.monotonic):
        self.base_url = validate_base_url(base_url)
        self.api_key = api_key
        self.timeout = float(timeout)
        self.clock = clock
        self.deadline = None
        self.redirects_followed = 0
        self._active = set()
        self._lock = threading.Lock()
        self._aborted = threading.Event()

    def set_deadline(self, deadline: Deadline) -> None:
        self.deadline = deadline

    def abort(self) -> None:
        self._aborted.set()
        with self._lock:
            active = list(self._active)
        for response in active:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - abort must not raise
                pass

    def _check(self) -> None:
        if self._aborted.is_set():
            raise DeadlineExceeded("qualification aborted")
        if self.deadline is not None:
            self.deadline.check()

    def _timeout(self, timeout) -> float:
        value = self.timeout if timeout is None else float(timeout)
        if self.deadline is not None:
            value = min(value, self.deadline.remaining())
        if value <= 0:
            raise DeadlineExceeded("total qualification deadline exceeded")
        return value

    def _open(self, path, payload=None, *, method=None, auth=None, timeout=None,
              accept="application/json"):
        self._check()
        effective_timeout = self._timeout(timeout)
        body = None if payload is None else json.dumps(
            payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        req = request.Request(
            self.base_url + path, data=body,
            method=method or ("POST" if body is not None else "GET"),
            headers={"Content-Type": "application/json", "Accept": accept,
                     "User-Agent": "inkling-mixed-qualification/1.0"})
        if auth is False or auth == "":
            key = None
        elif auth is None or auth is True:
            key = self.api_key
        else:
            key = auth
        if key:
            # Unredirected headers are not copied to a redirect target. The
            # opener also refuses redirects, so this is defense in depth.
            req.add_unredirected_header("Authorization", "Bearer " + key)
            req.add_unredirected_header("x-api-key", key)
        opener = request.build_opener(request.ProxyHandler({}), b._NoRedirect())
        try:
            return opener.open(req, timeout=effective_timeout)
        except error.HTTPError as exc:
            status = exc.code
            try:
                exc.close()
            except Exception:  # noqa: BLE001
                pass
            raise HttpStatusError(status) from None
        except (socket.timeout, TimeoutError):
            if self.deadline is not None and self.deadline.remaining() <= 0:
                raise DeadlineExceeded("total qualification deadline exceeded") from None
            raise RequestTimeout("request timed out") from None
        except (error.URLError, OSError, ValueError):
            if self.deadline is not None and self.deadline.remaining() <= 0:
                raise DeadlineExceeded("total qualification deadline exceeded") from None
            if self._aborted.is_set():
                raise DeadlineExceeded("qualification aborted") from None
            raise QualificationError("HTTP request failed") from None

    def _register(self, response) -> None:
        with self._lock:
            self._active.add(response)

    def _unregister(self, response) -> None:
        with self._lock:
            self._active.discard(response)
        try:
            response.close()
        except Exception:  # noqa: BLE001
            pass

    def call(self, path, payload=None, *, method=None, auth=None, timeout=None):
        response = self._open(path, payload, method=method, auth=auth, timeout=timeout)
        self._register(response)
        try:
            try:
                raw = response.read(MAX_BODY_BYTES + 1)
            except (socket.timeout, TimeoutError):
                if self.deadline is not None and self.deadline.remaining() <= 0:
                    raise DeadlineExceeded("total qualification deadline exceeded") from None
                raise RequestTimeout("request timed out") from None
            except (OSError, ValueError):
                if self.deadline is not None and self.deadline.remaining() <= 0:
                    raise DeadlineExceeded("total qualification deadline exceeded") from None
                raise QualificationError("HTTP response read failed") from None
        finally:
            self._unregister(response)
        if len(raw) > MAX_BODY_BYTES:
            raise QualificationError("HTTP response exceeded the size limit")
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError):
            raise QualificationError("HTTP response is not valid JSON") from None

    def status_for(self, path, payload=None, *, method=None, auth=None, timeout=None) -> int:
        """Open a request, return its status, and close before reading a body."""
        try:
            response = self._open(path, payload, method=method, auth=auth, timeout=timeout)
        except HttpStatusError as exc:
            return exc.status
        try:
            status = response.getcode()
            return int(status) if isinstance(status, int) else 200
        finally:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass

    @contextlib.contextmanager
    def _stream(self, path, payload, timeout=None):
        response = self._open(path, payload, timeout=timeout,
                              accept="text/event-stream")
        self._register(response)
        try:
            yield response
        finally:
            self._unregister(response)

    def collect_anthropic(self, payload, max_tokens):
        started = self.clock()
        with self._stream(LONG_ENDPOINT, payload) as response:
            record = parse_anthropic_stream(response, start=started, clock=self.clock,
                                            max_tokens=max_tokens)
        record["started_at"] = started
        record["ended_at"] = self.clock()
        return record

    def collect_openai(self, payload, max_tokens):
        started = self.clock()
        with self._stream(SHORT_ENDPOINT, payload) as response:
            record = parse_openai_stream(response, start=started, clock=self.clock,
                                         max_tokens=max_tokens)
        record["started_at"] = started
        record["ended_at"] = self.clock()
        return record


# A conventional name for the bounded HTTP client; smoke compatibility uses call().
Client = HttpClient


def _read_sse_lines(response):
    total = 0
    while True:
        try:
            line = response.readline(MAX_SSE_LINE_BYTES + 1)
        except (socket.timeout, TimeoutError):
            raise RequestTimeout("stream read timed out") from None
        except (OSError, ValueError):
            raise QualificationError("stream read failed") from None
        if not line:
            return
        total += len(line)
        if total > MAX_STREAM_BYTES:
            raise QualificationError("stream exceeded the size limit")
        if len(line) > MAX_SSE_LINE_BYTES:
            raise QualificationError("SSE line exceeded the size limit")
        yield line


def _data_event(line):
    if not line.startswith(b"data:"):
        return None
    raw = line[5:].strip()
    if not raw:
        return None
    try:
        event = json.loads(raw)
    except (ValueError, UnicodeError):
        raise QualificationError("stream event is not valid JSON") from None
    if not isinstance(event, dict):
        raise QualificationError("stream event is not an object")
    return event


def parse_anthropic_stream(response, *, start=None, clock=time.monotonic, max_tokens=None):
    start = clock() if start is None else start
    parts, thinking = [], []
    usage = {"input_tokens": None, "output_tokens": None}
    first_any = first_text = last_any = last_text = None
    stop_reason = None
    terminated = False
    events = 0
    stream_bytes = 0
    for line in _read_sse_lines(response):
        stream_bytes += len(line)
        if not line.strip() or line.startswith(b":"):
            continue
        event = _data_event(line)
        if event is None:
            continue
        events += 1
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message")
            started_usage = message.get("usage") if isinstance(message, dict) else None
            value = started_usage.get("input_tokens") if isinstance(started_usage, dict) else None
            if type(value) is int and value >= 0:
                usage["input_tokens"] = value
        elif kind == "content_block_start":
            block = event.get("content_block")
            if isinstance(block, dict) and block.get("type") == "text":
                value = block.get("text")
                if isinstance(value, str) and value:
                    parts.append(value)
                    now = clock()
                    first_any = now if first_any is None else first_any
                    first_text = now if first_text is None else first_text
                    last_any = last_text = now
        elif kind == "content_block_delta":
            delta = event.get("delta")
            if not isinstance(delta, dict):
                continue
            now = clock()
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str) and delta["text"]:
                parts.append(delta["text"])
                first_any = now if first_any is None else first_any
                first_text = now if first_text is None else first_text
                last_any = last_text = now
            elif delta.get("type") == "thinking_delta" and isinstance(delta.get("thinking"), str) and delta["thinking"]:
                thinking.append(delta["thinking"])
                first_any = now if first_any is None else first_any
                last_any = now
        elif kind == "message_delta":
            delta = event.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                stop_reason = delta["stop_reason"]
            final_usage = event.get("usage")
            value = final_usage.get("output_tokens") if isinstance(final_usage, dict) else None
            if type(value) is int and value >= 0:
                usage["output_tokens"] = value
        elif kind == "message_stop":
            terminated = True
            break
        elif kind == "error":
            raise QualificationError("stream reported an error")
    if not terminated:
        raise QualificationError("stream ended before message_stop")
    if usage["input_tokens"] is None or usage["output_tokens"] is None:
        raise QualificationError("stream did not report complete server usage")
    if max_tokens is not None and usage["output_tokens"] > max_tokens:
        raise QualificationError("server usage exceeds the requested output limit")
    if not parts:
        raise QualificationError("stream produced no assistant final text")
    text = "".join(parts)
    return {
        "text": text,
        "thinking_text": "".join(thinking),
        "usage": usage,
        "stop_reason": stop_reason,
        "first_semantic_at": first_any,
        "first_text_at": first_text,
        "last_semantic_at": last_any,
        "last_text_at": last_text,
        "started_at": start,
        "ended_at": clock(),
        "sse_event_count": events,
        "stream_bytes": stream_bytes,
        "usage_source": "server_usage_only",
        "validation_text_scope": "assistant_final_text_only",
    }


def parse_openai_stream(response, *, start=None, clock=time.monotonic, max_tokens=None):
    start = clock() if start is None else start
    parts, thinking = [], []
    usage = {"input_tokens": None, "output_tokens": None}
    first_any = first_text = last_any = last_text = None
    finish_reason = None
    terminated = False
    events = 0
    stream_bytes = 0
    for line in _read_sse_lines(response):
        stream_bytes += len(line)
        if not line.strip() or line.startswith(b":"):
            continue
        if line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
            terminated = True
            break
        event = _data_event(line)
        if event is None:
            continue
        events += 1
        parsed = b._usage(event)
        if parsed is not None:
            usage = {"input_tokens": parsed["prompt_tokens"],
                     "output_tokens": parsed["completion_tokens"]}
        choices = event.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            now = clock()
            delta = choice.get("delta")
            if isinstance(delta, dict):
                value = delta.get("content")
                if isinstance(value, str) and value:
                    parts.append(value)
                    first_any = now if first_any is None else first_any
                    first_text = now if first_text is None else first_text
                    last_any = last_text = now
                for key in ("reasoning_content", "reasoning"):
                    value = delta.get(key)
                    if isinstance(value, str) and value:
                        thinking.append(value)
                        first_any = now if first_any is None else first_any
                        last_any = now
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
    if not terminated:
        raise QualificationError("stream ended before [DONE]")
    if usage["output_tokens"] is None:
        raise QualificationError("stream did not report complete server usage")
    if max_tokens is not None and usage["output_tokens"] > max_tokens:
        raise QualificationError("server usage exceeds the requested output limit")
    if not parts:
        raise QualificationError("stream produced no assistant final text")
    return {
        "text": "".join(parts),
        "thinking_text": "".join(thinking),
        "usage": usage,
        "finish_reason": finish_reason,
        "first_semantic_at": first_any,
        "first_text_at": first_text,
        "last_semantic_at": last_any,
        "last_text_at": last_text,
        "started_at": start,
        "ended_at": clock(),
        "sse_event_count": events,
        "stream_bytes": stream_bytes,
        "usage_source": "server_usage_only",
        "validation_text_scope": "assistant_final_text_only",
    }


def _words(value):
    return len(re.findall(r"\b[\w'-]+\b", value)) if isinstance(value, str) else 0


def validate_long_answer(text, needles):
    result = {"valid_json": False, "answers_exact": False, "explanation_words": 0,
              "minimum_explanation_words": MIN_EXPLANATION_WORDS,
              "text_scope": "assistant_final_text_only", "passed": False}
    try:
        parsed = q.parse_json_text(text)
    except q.QualificationError:
        return result
    result["valid_json"] = isinstance(parsed, dict)
    if not isinstance(parsed, dict):
        return result
    result["answers_exact"] = parsed.get("answers") == needles
    explanation = parsed.get("explanation")
    result["explanation_words"] = _words(explanation)
    result["passed"] = (result["answers_exact"]
                        and result["explanation_words"] >= MIN_EXPLANATION_WORDS)
    return result


def validate_short_answer(text, marker, answer):
    result = {"valid_json": False, "marker_exact": False, "answer_exact": False,
              "explanation_words": 0, "minimum_explanation_words": MIN_EXPLANATION_WORDS,
              "text_scope": "assistant_final_text_only", "passed": False}
    try:
        parsed = q.parse_json_text(text)
    except q.QualificationError:
        return result
    result["valid_json"] = isinstance(parsed, dict)
    if not isinstance(parsed, dict):
        return result
    result["marker_exact"] = parsed.get("marker") == marker
    result["answer_exact"] = type(parsed.get("answer")) is int and parsed["answer"] == answer
    result["explanation_words"] = _words(parsed.get("explanation"))
    result["passed"] = (result["marker_exact"] and result["answer_exact"]
                        and result["explanation_words"] >= MIN_EXPLANATION_WORDS)
    return result


class Archive:
    """Frozen deterministic English record archive; generated on demand."""

    def __init__(self, seed):
        self.seed = seed
        self.records = []

    def prefix(self, count):
        while len(self.records) < count:
            self.records.append(_archive_record(self.seed, len(self.records)))
        return "".join(self.records[:count])


TOPICS = (
    ("ingestion", "intake controller", "bundle verifier", "staging coordinator", "manifest", "checksum ledger"),
    ("indexing", "index builder", "segment planner", "merge worker", "inverted index", "posting list"),
    ("repair", "repair scheduler", "replica scanner", "recovery worker", "repair lease", "missing block"),
    ("retention", "audit logger", "retention clerk", "review board", "retention rule", "legal hold"),
    ("capacity", "cache manager", "capacity planner", "eviction worker", "working set", "memory budget"),
)


def _archive_record(seed, index):
    rng = random.Random(seed ^ (index * 0x9E3779B1))
    topic, actor, verifier, worker, obj, note = rng.choice(TOPICS)
    adjective = rng.choice(("careful", "bounded", "explicit", "conservative", "steady"))
    verb = rng.choice(("checks", "records", "preserves", "limits", "reviews", "compares"))
    return ("record %06d [%s]: The %s %s the %s while the %s %s the %s; "
            "the %s keeps a %s note about the %s and the %s for later audit.\n"
            % (index, topic, actor, verb, obj, verifier, rng.choice(
                ("verifies", "measures", "schedules", "drains")), note, worker,
               adjective, obj, note))


def _needles(seed):
    rng = random.Random(seed ^ 0xA11CE5)
    values = []
    for label in ("A", "B", "C"):
        values.append("INKLING-%s-%032x" % (label, rng.getrandbits(128)))
    if len(set(values)) != 3:
        raise QualificationError("needle generation was not distinct")
    return values


LONG_INSTRUCTION = (
    "The archive contains exactly three needle lines. Return ONLY one JSON object "
    'with the form {"answers":["<needle A>","<needle B>","<needle C>"],'
    '"explanation":"..."} . Copy the three EXACT needle values in document order '
    "into answers. The explanation must be at least 120 words (about 150 words) "
    "describing how the archive was read, indexed, and checked. Do not put the "
    "answers only in reasoning; the final JSON must contain them."
)


def _render_archive(archive, needles, record_count, trim=None):
    filler = archive.prefix(record_count)
    if trim is not None:
        trim = max(0, min(int(trim), len(filler)))
        if trim < len(filler):
            cut = filler.rfind(" ", 0, trim)
            filler = filler[:cut + 1] if cut >= 0 else filler[:trim]
    boundaries = []
    for fraction in (0.1, 0.5, 0.9):
        position = filler.rfind("\n", 0, int(len(filler) * fraction)) + 1
        boundaries.append(max(0, min(position, len(filler))))
    boundaries = sorted(boundaries)
    markers = ['EXACT NEEDLE %s: "%s"\n' % (label, value)
               for label, value in zip(("A", "B", "C"), needles)]
    pieces, last = [], 0
    for boundary, marker in zip(boundaries, markers):
        pieces.extend((filler[last:boundary], marker))
        last = boundary
    pieces.append(filler[last:])
    body = "".join(pieces)
    header = ("Frozen English record archive, deterministic seed %d. Read every record in order.\n"
              "<archive>\n" % archive.seed)
    footer = "\n</archive>\n" + LONG_INSTRUCTION + "\nAnswer:\n"
    content = header + body + footer
    positions = []
    for label, value in zip(("A", "B", "C"), needles):
        start = body.index(value)
        positions.append({
            "label": label,
            "body_character_start": start,
            "body_character_end": start + len(value),
            "body_character_fraction": round(start / len(body), 6) if body else 0.0,
            "document_character_start": len(header) + start,
        })
    return {"content": content, "body": body, "header": header, "footer": footer,
            "positions": positions, "needles": needles}


def count_long(client, model, content):
    result = client.call(COUNT_ENDPOINT, {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "thinking": {"type": "disabled"},
    })
    tokens = result.get("input_tokens") if isinstance(result, dict) else None
    if type(tokens) is not int or tokens < 0:
        raise QualificationError("count endpoint did not return integer input_tokens")
    return tokens


def calibrate_archive(client, model, target_tokens, deadline, seed=ARCHIVE_SEED):
    """Binary-search record count and trim by CPU count, within 64 under target."""
    if type(target_tokens) is not int or target_tokens < 1:
        raise QualificationError("prompt target must be a positive integer")
    deadline.check()
    archive = Archive(seed)
    needles = _needles(seed)
    calls = 0

    def measure(record_count, trim=None):
        nonlocal calls
        deadline.check()
        rendered = _render_archive(archive, needles, record_count, trim)
        tokens = count_long(client, model, rendered["content"])
        calls += 1
        return tokens, rendered

    zero_tokens, _ = measure(0)
    if zero_tokens > target_tokens:
        raise QualificationError("instructions alone exceed the prompt target")
    high = 256
    while True:
        high_tokens, _ = measure(high)
        if high_tokens > target_tokens:
            break
        if high >= MAX_ARCHIVE_RECORDS:
            raise QualificationError("archive cannot reach the prompt target")
        high *= 2
    low, best_n, best_tokens = 0, 0, zero_tokens
    while low <= high:
        mid = (low + high) // 2
        tokens, _ = measure(mid)
        if tokens <= target_tokens:
            best_n, best_tokens = mid, tokens
            low = mid + 1
        else:
            high = mid - 1
    best_trim = None
    if target_tokens - best_tokens > TARGET_TOLERANCE:
        # One more record overshoots; keep a measured prefix of it so the
        # final count lands within the 64-token undershoot tolerance.
        best_n += 1
        filler_length = len(archive.prefix(best_n))
        lo, hi, found = 0, filler_length, None
        while lo <= hi:
            mid = (lo + hi) // 2
            tokens, _ = measure(best_n, mid)
            if tokens <= target_tokens:
                found, best_trim = mid, mid
                lo = mid + 1
            else:
                hi = mid - 1
        if found is None:
            raise QualificationError("character trimming could not reach the prompt target")
    final_tokens, rendered = measure(best_n, best_trim)
    if final_tokens > target_tokens:
        raise QualificationError("final prompt count exceeds the prompt target")
    if target_tokens - final_tokens > TARGET_TOLERANCE:
        raise QualificationError("prompt calibration could not land within 64 tokens under target")
    positions = [dict(item) for item in rendered["positions"]]
    for item in positions:
        value_end = item["body_character_end"]
        prefix_content = rendered["header"] + rendered["body"][:value_end]
        prefix_tokens = count_long(client, model, prefix_content)
        calls += 1
        item["prefix_count_tokens"] = prefix_tokens
        item["token_fraction_estimate"] = round(prefix_tokens / final_tokens, 6) if final_tokens else None
        item["token_fraction_method"] = (
            "prefix count endpoint estimate on a truncated user message, divided by the "
            "full rendered input count; approximate, not an exact token-depth measurement")
    metadata = {
        "fixture_version": FIXTURE_VERSION,
        "archive_seed": seed,
        "record_count": best_n,
        "records_fully_included": best_n if best_trim is None else best_n - 1,
        "partial_last_record": best_trim is not None,
        "trim_characters": best_trim,
        "trimmed_suffix_characters": (
            len(archive.prefix(best_n)) - best_trim if best_trim is not None else 0),
        "body_characters": len(rendered["body"]),
        "document_characters": len(rendered["content"]),
        "prompt_target_tokens": target_tokens,
        "prompt_count_tokens": final_tokens,
        "tokens_under_target": target_tokens - final_tokens,
        "within_64_tokens_under_target": target_tokens - final_tokens <= TARGET_TOLERANCE,
        "calibration_calls": calls,
        "count_endpoint": COUNT_ENDPOINT,
        "count_method": "CPU-only rendered Anthropic count with the same messages and thinking as generation",
        "count_is_not_character_guess": True,
        "needle_positions": positions,
        "needle_values_sha256": [hashlib.sha256(value.encode()).hexdigest() for value in needles],
        "needle_values_persisted": False,
        "prompt_sha256": hashlib.sha256(rendered["content"].encode()).hexdigest(),
        "character_positions_reported": True,
        "exact_token_depth_claimed": False,
        "requires_explanation_words": MIN_EXPLANATION_WORDS,
        "requested_explanation_words": 150,
    }
    return {"content": rendered["content"], "needles": needles, "metadata": metadata}


def check_runtime(payload):
    errors = []
    if not isinstance(payload, dict):
        errors.append("runtime payload is not an object")
    else:
        extra = set(payload) - set(EXPECTED_RUNTIME)
        if extra:
            errors.append("runtime descriptor has unexpected keys")
        for key, expected in EXPECTED_RUNTIME.items():
            actual = payload.get(key)
            if key in ("strict_device", "preallocated", "loaded"):
                valid = actual is expected
            elif key == "slot_limits":
                valid = (isinstance(actual, list) and len(actual) == len(expected)
                         and all(type(value) is int and value == wanted
                                 for value, wanted in zip(actual, expected)))
            elif key in ("engine", "context_mode", "native_patch"):
                valid = type(actual) is str and actual == expected
            else:
                valid = type(actual) is int and actual == expected
            if not valid:
                errors.append("runtime %s mismatch" % key)
    return {"passed": not errors, "errors": errors,
            "exact_contract_key_count": len(EXPECTED_RUNTIME),
            "declared_limits_only": True, "capacity_evidence": "none"}


def _props_values(payload):
    if not isinstance(payload, dict):
        return None, None, None
    settings = payload.get("default_generation_settings")
    n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
    if n_ctx is None:
        n_ctx = payload.get("n_ctx")
    alias = payload.get("model_alias")
    if alias is None:
        alias = payload.get("model")
    if alias is None:
        alias = payload.get("model_name")
    return n_ctx, payload.get("total_slots"), alias


def check_props(payload, model=ALIAS):
    n_ctx, total_slots, alias = _props_values(payload)
    errors = []
    if type(n_ctx) is not int or n_ctx != EXPECTED_RUNTIME["max_context"]:
        errors.append("props max context mismatch")
    if type(total_slots) is not int or total_slots != EXPECTED_RUNTIME["parallel"]:
        errors.append("props total_slots mismatch")
    if alias != model:
        errors.append("props model alias mismatch")
    return {"passed": not errors, "errors": errors,
            "n_ctx": n_ctx, "total_slots": total_slots, "model_alias": alias}


def _slot_rows(payload):
    rows = payload.get("slots") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise QualificationError("slots endpoint returned an unsupported shape")
    return rows


def check_slots(payload, expected_limits=None):
    expected = list(expected_limits or EXPECTED_RUNTIME["slot_limits"])
    errors, slots, seen = [], [], set()
    try:
        rows = _slot_rows(payload)
    except QualificationError as exc:
        return {"passed": False, "errors": [str(exc)], "slots": []}
    for row in rows:
        if not isinstance(row, dict):
            errors.append("slot entry is not an object")
            continue
        slot_id, n_ctx = row.get("id"), row.get("n_ctx")
        processing = row.get("is_processing")
        if type(slot_id) is not int or not 0 <= slot_id < len(expected) or slot_id in seen:
            errors.append("slot id missing, duplicate, or out of range")
            continue
        seen.add(slot_id)
        if type(n_ctx) is not int or n_ctx != expected[slot_id]:
            errors.append("slot %d n_ctx mismatch" % slot_id)
        if type(processing) is not bool:
            errors.append("slot %d is_processing is not boolean" % slot_id)
            processing = False
        role = "long" if slot_id == EXPECTED_RUNTIME["long_slot"] else "short"
        slots.append({"id": slot_id, "n_ctx": n_ctx, "role": role,
                      "is_processing": processing})
    if len(seen) != len(expected):
        errors.append("slots do not cover every slot id")
    slots.sort(key=lambda item: item["id"])
    return {"passed": not errors, "errors": errors, "slots": slots}


def processing_slot_ids(slots):
    checked = check_slots(slots)
    if not checked["passed"]:
        raise QualificationError("slots snapshot is invalid: " + "; ".join(checked["errors"][:2]))
    return [slot["id"] for slot in checked["slots"] if slot["is_processing"]]


def _metric_total(row):
    for key in ("n_prompt_tokens", "prompt_tokens", "total_prompt_tokens"):
        value = row.get(key)
        if type(value) is int and value >= 0:
            return value
    return None


def metrics_slots(payload):
    """Extract official /metrics slot state/prompt_read by slot id.

    The released server nests ``engine.slots_view()`` under ``live.slots``; a
    compatible top-level ``slots_view`` is also accepted. ``/slots.n_prompt_tokens``
    is the full prompt size, not prefill progress. Only ``prompt_read`` from this
    view is treated as read progress.
    """
    if not isinstance(payload, dict):
        raise QualificationError("metrics response is not an object")
    view = payload.get("slots_view")
    if view is None:
        live = payload.get("live")
        if isinstance(live, dict):
            view = live.get("slots")
            if view is None:
                view = live.get("slots_view")
    if view is None:
        raise QualificationError("metrics did not include slots_view")
    rows = []
    if isinstance(view, list):
        rows = view
    elif isinstance(view, dict):
        for key, value in view.items():
            if isinstance(value, dict):
                rows.append(dict(value, id=value.get("id", key)))
    else:
        raise QualificationError("metrics slots_view has an unsupported shape")
    parsed = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        slot_id = row.get("id", row.get("slot"))
        if isinstance(slot_id, str) and slot_id.isdigit():
            slot_id = int(slot_id)
        if type(slot_id) is not int or not 0 <= slot_id < 4:
            continue
        state = row.get("state")
        prompt_read = row.get("prompt_read")
        parsed[slot_id] = {
            "state": state.casefold() if isinstance(state, str) else None,
            "raw_state": state if isinstance(state, str) else None,
            "prompt_read": prompt_read if type(prompt_read) is int and prompt_read >= 0 else None,
            "n_prompt_tokens": _metric_total(row),
        }
    if not parsed:
        raise QualificationError("metrics slots_view exposed no usable slot rows")
    return parsed


def summarize_prefill_evidence(metrics_snapshots, long_interval, short_semantic_intervals,
                               long_total_prompt_tokens, round_start=None):
    """Evidence that a short semantic delta occurred during long prefill.

    The requirement is state in a prefill/reading state with prompt_read below
    the full prompt size, at a time inside a short request's semantic interval.
    Request overlap alone is not a four-decoder claim.
    """
    evidence = {
        "available": bool(metrics_snapshots),
        "observed": False,
        "source": "official /metrics slots_view.state and slots_view.prompt_read",
        "snapshot_count": len(metrics_snapshots),
        "long_total_prompt_tokens": long_total_prompt_tokens,
        "long_prefill_states_accepted": ["reading", "prefill", "prompt"],
        "observed_snapshots": [],
        "observed_snapshot_count": 0,
        "observed_snapshots_truncated": False,
        "short_semantic_generation_during_long_prefill": False,
        "short_indices": [],
        "four_active_decoders_proved": False,
        "n_prompt_tokens_used_as_prefill_progress": False,
        "scope": ("long prefill versus short semantic generation; request overlap is "
                  "reported separately and is not proof of four decoders"),
        "unavailable_reason": None if metrics_snapshots else "no metrics snapshots observed",
    }
    for timestamp, rows in metrics_snapshots:
        if not long_interval or not (long_interval[0] <= timestamp <= long_interval[1]):
            continue
        long_row = rows.get(0) if isinstance(rows, dict) else None
        if not long_row:
            continue
        state = long_row.get("state")
        prompt_read = long_row.get("prompt_read")
        row_total = long_row.get("n_prompt_tokens")
        total = row_total if type(row_total) is int and row_total > 0 else long_total_prompt_tokens
        total_source = ("metrics.prompt_tokens" if type(row_total) is int and row_total > 0
                        else "CPU-counted rendered input")
        if state not in ("reading", "prefill", "prompt"):
            continue
        if type(prompt_read) is not int or type(total) is not int or prompt_read >= total:
            continue
        active = [index for index, interval in enumerate(short_semantic_intervals)
                  if interval and interval[0] <= timestamp <= interval[1]]
        if not active:
            continue
        record = {
            "offset_seconds": (round(timestamp - round_start, 3)
                               if isinstance(round_start, (int, float)) else None),
            "long_state": long_row.get("raw_state"),
            "prompt_read": prompt_read,
            "long_total_prompt_tokens": total,
            "long_total_prompt_tokens_source": total_source,
            "short_semantic_indices": active,
            "short_states": {
                str(index): (rows.get(index) or {}).get("raw_state") for index in active},
        }
        evidence["observed_snapshot_count"] += 1
        if len(evidence["observed_snapshots"]) < 8:
            evidence["observed_snapshots"].append(record)
        else:
            evidence["observed_snapshots_truncated"] = True
        for index in active:
            if index not in evidence["short_indices"]:
                evidence["short_indices"].append(index)
    evidence["observed"] = evidence["observed_snapshot_count"] > 0
    evidence["short_semantic_generation_during_long_prefill"] = evidence["observed"]
    evidence["short_indices"].sort()
    if metrics_snapshots and not evidence["observed"]:
        evidence["unavailable_reason"] = (
            "slots_view was present but no long reading/prefill snapshot with prompt_read "
            "below the full prompt size overlapped a short semantic interval")
    return evidence


def eligible_slots(required, short_context=None, parallel=None, long_slot=None):
    """The runtime policy affinity: a request over the short window is long-only.

    ``required`` is the prompt plus the reply budget the adapter routes on (the
    adapter caps a short-eligible reply to the short window's room)."""
    short_context = EXPECTED_RUNTIME["short_context"] if short_context is None else short_context
    parallel = EXPECTED_RUNTIME["parallel"] if parallel is None else parallel
    long_slot = EXPECTED_RUNTIME["long_slot"] if long_slot is None else long_slot
    if type(required) is not int or required <= 0:
        raise QualificationError("required context must be a positive integer")
    if required <= short_context:
        return tuple(range(parallel))
    return (long_slot,)


def summarize_slot_observations(snapshots, long_interval, short_intervals):
    processing = set()
    long_seen = False
    short_seen = set()
    simultaneous_four = False
    max_processing = 0
    for timestamp, ids in snapshots:
        ids = [value for value in ids if type(value) is int and 0 <= value < 4]
        processing.update(ids)
        max_processing = max(max_processing, len(ids))
        long_active = long_interval and long_interval[0] <= timestamp <= long_interval[1]
        short_active = any(start <= timestamp <= end for start, end in short_intervals)
        if long_active and 0 in ids:
            long_seen = True
        if short_active:
            short_seen.update(value for value in ids if 1 <= value <= 3)
        if long_active and short_active and {0, 1, 2, 3}.issubset(ids):
            simultaneous_four = True
    return {
        "polls": len(snapshots),
        "processing_slot_ids": sorted(processing),
        "max_processing_observed": max_processing,
        "long_slot0_processing_observed": long_seen,
        "short_slots_processing_observed": sorted(short_seen),
        "short_slots_1_2_3_processing_observed": short_seen == {1, 2, 3},
        "simultaneous_four_processing_observed": simultaneous_four,
        "four_active_decoders_proved": False,
        "decoder_claim": ("not proved: /slots exposes is_processing only, so this is request "
                          "overlap evidence, not four concurrent decoders"),
        "active_window_tokens_per_second": None,
        "active_window_unavailable_reason": "no real per-token counters exposed by /slots",
        "extra_long_live_probe": {
            "performed": False,
            "claim_supported": False,
            "reason": ("/slots exposes is_processing only and a queued long request has no "
                       "slot identity; its activity cannot be claimed from this endpoint"),
        },
        "passed": long_seen and short_seen == {1, 2, 3},
    }


def _intersection(intervals):
    if not intervals or any(not interval for interval in intervals):
        return None
    starts = [item[0] for item in intervals]
    ends = [item[1] for item in intervals]
    return max(0.0, min(ends) - max(starts))


def overlap_report(long_interval, short_intervals, long_semantic, short_semantics):
    valid = bool(long_interval) and len(short_intervals) == SHORT_REQUEST_COUNT
    all_within = valid and all(
        long_interval[0] < start and end < long_interval[1]
        for start, end in short_intervals)
    request_intersection = _intersection([long_interval, *short_intervals]) if valid else None
    semantic_intersection = _intersection([long_semantic, *short_semantics])
    semantic_ok = semantic_intersection is not None and semantic_intersection > 0
    return {
        "all_shorts_within_long_request": bool(all_within),
        "request_intersection_seconds": request_intersection,
        "strict_four_request_overlap": bool(all_within and request_intersection
                                            and request_intersection > 0),
        "semantic_delta_intersection_seconds": semantic_intersection,
        "all_four_semantic_delta_intervals_overlap": bool(semantic_ok),
        "four_active_decoders_proved": False,
        "decoder_evidence_scope": "request_active_and_semantic_delta_intervals_only",
        "active_window_tokens_per_second": None,
        "active_window_unavailable_reason": (
            "no real per-token counters between semantic events; SSE frames are not tokens"),
        "overlap_definition": (
            "max(0, min(last)-(max(first)) over actual request or semantic-delta intervals"),
    }


def _safe_error(exc):
    if isinstance(exc, DeadlineExceeded):
        return "deadline"
    if isinstance(exc, RequestTimeout):
        return "request timed out"
    if isinstance(exc, HttpStatusError):
        return "HTTP request failed (status %d)" % exc.status
    if isinstance(exc, QualificationError):
        return str(exc)
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "request timed out"
    return "request failed"


def _error_kind(exc):
    if isinstance(exc, DeadlineExceeded):
        return "deadline"
    if isinstance(exc, (RequestTimeout, socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, HttpStatusError):
        return "http_status"
    return "error"


class _Call:
    def __init__(self, clock):
        self.clock = clock
        self.started = None
        self.ended = None
        self.result = None
        self.error = None
        self.error_kind = None
        self.done = threading.Event()
        self.thread = None


def _start_call(function, clock):
    call = _Call(clock)

    def runner():
        call.started = clock()
        try:
            call.result = function()
        except BaseException as exc:  # noqa: BLE001 - redacted into the report
            call.error, call.error_kind = _safe_error(exc), _error_kind(exc)
        finally:
            call.ended = clock()
            call.done.set()

    call.thread = threading.Thread(target=runner, daemon=True)
    call.thread.start()
    return call


def _wait_calls(calls, deadline, client):
    while not all(call.done.is_set() for call in calls):
        remaining = deadline.remaining()
        if remaining <= 0:
            client.abort()
            for call in calls:
                call.done.wait(min(0.05, max(0.0, deadline.remaining() + 0.05)))
            return False
        time.sleep(min(0.05, remaining))
    return True


class SlotMonitor:
    def __init__(self, client, timeout, clock, deadline, snapshots, metrics_snapshots):
        self.client = client
        self.timeout = timeout
        self.clock = clock
        self.deadline = deadline
        self.snapshots = snapshots
        self.metrics_snapshots = metrics_snapshots
        self.errors = []
        self.metrics_errors = []
        self.metrics_failures = 0
        self.metrics_enabled = True
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop.wait(0.2):
            if self.deadline.remaining() <= 0:
                return
            try:
                payload = self.client.call(
                    "/slots", timeout=min(float(self.timeout), 1.5))
                self.snapshots.append((self.clock(), processing_slot_ids(payload)))
            except QualificationError as exc:
                self.errors.append(_safe_error(exc))
            except Exception:  # noqa: BLE001 - a monitor must never kill the round
                self.errors.append("slot observation failed")
            if not self.metrics_enabled:
                continue
            try:
                payload = self.client.call(
                    "/metrics", timeout=min(float(self.timeout), 3.0))
                self.metrics_snapshots.append((self.clock(), metrics_slots(payload)))
                self.metrics_failures = 0
            except HttpStatusError as exc:
                self.metrics_errors.append(_safe_error(exc))
                if exc.status in (401, 403, 404):
                    # A missing or unauthorized route is permanent for this run.
                    self.metrics_enabled = False
                else:
                    self.metrics_failures += 1
                    if self.metrics_failures >= 3:
                        self.metrics_enabled = False
            except QualificationError as exc:
                self.metrics_errors.append(_safe_error(exc))
                self.metrics_failures += 1
                if self.metrics_failures >= 3:
                    self.metrics_enabled = False
            except Exception:  # noqa: BLE001
                self.metrics_errors.append("metrics observation failed")
                self.metrics_enabled = False

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=1.0)


def _long_payload(args, content):
    return {
        "model": args.model,
        "max_tokens": args.reply_reserve,
        "messages": [{"role": "user", "content": content}],
        "thinking": {"type": "disabled"},
        "temperature": 0,
        "stream": True,
    }


def _short_fixture(round_index, index, seed=ARCHIVE_SEED):
    digest = hashlib.sha256(("%d:%d:%d" % (seed, round_index, index)).encode()).hexdigest()
    marker = "SHORT-%d-%d-%s" % (round_index, index, digest[:12].upper())
    a = 100 + int(digest[12:16], 16) % 900
    b = 100 + int(digest[16:20], 16) % 900
    content = (
        "Short semantic request %d for an archive qualification. The intake controller checks "
        "the bundle verifier while the staging coordinator records a bounded note. Return ONLY "
        'one JSON object of the form {"marker":"%s","answer":<integer>,'
        '"explanation":"..."} . The answer must be the integer sum of %d and %d. The explanation '
        "must be at least 80 words, about 100 words, about archive reliability, indexing, "
        "retrieval, and validation. Do not place the marker or answer only in reasoning." %
        (index, marker, a, b))
    return {"marker": marker, "answer": a + b, "content": content,
            "marker_sha256": hashlib.sha256(marker.encode()).hexdigest(),
            "arithmetic": "%d+%d" % (a, b)}


def _short_payload(args, fixture):
    return {
        "model": args.model,
        "messages": [{"role": "user", "content": fixture["content"]}],
        "max_tokens": args.short_output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": SHORT_REASONING_EFFORT,
        "chat_template_kwargs": {"reasoning_effort": SHORT_REASONING_EFFORT},
    }


def _sanitize_call(call, round_start, max_tokens):
    record = call.result if isinstance(call.result, dict) else {}
    text = record.get("text") if isinstance(record.get("text"), str) else None
    raw_usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
    input_tokens = raw_usage.get("input_tokens", raw_usage.get("prompt_tokens"))
    output_tokens = raw_usage.get("output_tokens", raw_usage.get("completion_tokens"))
    started = record.get("started_at", call.started)
    ended = record.get("ended_at", call.ended)
    first_semantic = record.get("first_semantic_at")
    last_semantic = record.get("last_semantic_at")
    first_text = record.get("first_text_at")
    last_text = record.get("last_text_at")

    def relative(value):
        return round(value - round_start, 3) if isinstance(value, (int, float)) else None

    return {
        "completed": bool(call.done.is_set() and call.result is not None and call.error is None),
        "error": call.error,
        "error_kind": call.error_kind,
        "started_offset_seconds": relative(started),
        "ended_offset_seconds": relative(ended),
        "first_semantic_offset_seconds": relative(first_semantic),
        "last_semantic_offset_seconds": relative(last_semantic),
        "first_text_offset_seconds": relative(first_text),
        "last_text_offset_seconds": relative(last_text),
        "usage": {"input_tokens": input_tokens if type(input_tokens) is int else None,
                  "output_tokens": output_tokens if type(output_tokens) is int else None,
                  "source": "server_usage_only"},
        "stop_reason": record.get("stop_reason"),
        "finish_reason": record.get("finish_reason"),
        "sse_event_count": record.get("sse_event_count"),
        "stream_bytes": record.get("stream_bytes"),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest() if text is not None else None,
        "text_characters": len(text) if text is not None else 0,
        "reasoning_present": bool(record.get("thinking_text")),
        "validation_text_scope": "assistant_final_text_only",
        "max_tokens": max_tokens,
        "_text": text,
        "_started": started,
        "_ended": ended,
        "_first_semantic": first_semantic,
        "_last_semantic": last_semantic,
    }


def _public(record):
    return {key: value for key, value in record.items() if not key.startswith("_")}


def _not_truncated(record, allowed):
    reason = record.get("stop_reason") or record.get("finish_reason")
    output = record["usage"]["output_tokens"]
    return (reason in allowed and type(output) is int and output > 0
            and output < record["max_tokens"])


def _round_report(args, round_index, cold, managed, cpu_count, long_call,
                  short_calls, fixtures, snapshots, metrics_snapshots, monitor_errors,
                  metrics_errors, deadline_exceeded, setup_error, round_start, clock):
    long_record = _sanitize_call(long_call, round_start, args.reply_reserve)
    shorts = [_sanitize_call(call, round_start, args.short_output_tokens)
              for call in short_calls]
    long_validation = (validate_long_answer(long_record["_text"], managed["needles"])
                       if long_record["_text"] is not None else
                       {"passed": False, "error": "missing assistant final text"})
    long_input_match = (type(long_record["usage"]["input_tokens"]) is int
                        and long_record["usage"]["input_tokens"] == cpu_count)
    long_not_truncated = _not_truncated(long_record, ("end_turn", "stop_sequence", "stop"))
    long_passed = bool(long_record["completed"] and long_validation["passed"]
                       and long_input_match and long_not_truncated
                       and type(long_record["usage"]["output_tokens"]) is int
                       and long_record["usage"]["output_tokens"] > 0)
    short_results = []
    for index, (record, fixture) in enumerate(zip(shorts, fixtures)):
        validation = (validate_short_answer(record["_text"], fixture["marker"], fixture["answer"])
                      if record["_text"] is not None else
                      {"passed": False, "error": "missing assistant final text"})
        not_truncated = _not_truncated(record, ("stop",))
        prompt_within = len(fixture["content"].encode("utf-8")) + args.short_output_tokens < args.short_context
        passed = bool(record["completed"] and validation["passed"] and not_truncated
                      and prompt_within and type(record["usage"]["output_tokens"]) is int
                      and record["usage"]["output_tokens"] > 0)
        short_results.append({
            "index": index,
            "requested_reasoning_effort": SHORT_REASONING_EFFORT,
            "requested_chat_template_kwargs": {
                "reasoning_effort": SHORT_REASONING_EFFORT},
            "marker_sha256": fixture["marker_sha256"],
            "arithmetic": fixture["arithmetic"],
            "prompt_characters": len(fixture["content"]),
            "within_short_context_including_output": prompt_within,
            "validation": validation,
            "not_truncated": not_truncated,
            **_public(record),
            "passed": passed,
        })
    long_interval = ((long_record["_started"], long_record["_ended"])
                     if long_record["_started"] is not None and long_record["_ended"] is not None
                     else None)
    short_intervals = [((record["_started"], record["_ended"])
                        if record["_started"] is not None and record["_ended"] is not None
                        else None) for record in shorts]
    long_semantic = ((long_record["_first_semantic"], long_record["_last_semantic"])
                     if long_record["_first_semantic"] is not None
                     and long_record["_last_semantic"] is not None else None)
    short_semantics = [((record["_first_semantic"], record["_last_semantic"])
                        if record["_first_semantic"] is not None
                        and record["_last_semantic"] is not None else None)
                       for record in shorts]
    slots = summarize_slot_observations(
        snapshots, long_interval,
        [interval for interval in short_intervals if interval is not None])
    overlap = overlap_report(long_interval, short_intervals, long_semantic, short_semantics)
    prefill_evidence = summarize_prefill_evidence(
        metrics_snapshots, long_interval, short_semantics, cpu_count, round_start)
    if COLD_READ_POLICY == "exclusive":
        prefill_gate = (not cold) or (not prefill_evidence["available"]) \
            or not prefill_evidence["observed"]
    else:
        prefill_gate = (not cold) or (not prefill_evidence["available"]) \
            or prefill_evidence["observed"]
    output_total = sum(record["usage"]["output_tokens"] for record in shorts
                       if type(record["usage"]["output_tokens"]) is int)
    if type(long_record["usage"]["output_tokens"]) is int:
        output_total += long_record["usage"]["output_tokens"]
    else:
        output_total = None
    round_wall = None
    if long_interval and all(short_intervals):
        round_wall = max([long_interval[1], *[item[1] for item in short_intervals]]) - min(
            [long_interval[0], *[item[0] for item in short_intervals]])
    timeout_or_deadline = any(record["error_kind"] in ("timeout", "deadline")
                              for record in [long_record, *shorts])
    gates = {
        "no_deadline": not deadline_exceeded,
        "no_setup_error": setup_error is None,
        "long_completed": bool(long_record["completed"]),
        "long_server_input_matches_cpu_count": bool(long_input_match),
        "long_answer_exact_and_explained": bool(long_validation["passed"]),
        "long_not_truncated": bool(long_not_truncated),
        "exactly_three_short_requests_started": len(short_calls) == SHORT_REQUEST_COUNT,
        "three_short_completed": (len(shorts) == SHORT_REQUEST_COUNT
                                  and all(record["completed"] for record in shorts)),
        "short_answers_exact_and_explained": (len(short_results) == SHORT_REQUEST_COUNT
                                               and all(item["validation"]["passed"]
                                                       for item in short_results)),
        "shorts_not_truncated": (len(short_results) == SHORT_REQUEST_COUNT
                                 and all(item["not_truncated"] for item in short_results)),
        "short_prompts_within_short_context": (len(short_results) == SHORT_REQUEST_COUNT
                                                and all(
            item["within_short_context_including_output"] for item in short_results)),
        "all_shorts_within_long_active_request": overlap["all_shorts_within_long_request"],
        "four_request_intervals_intersect": bool(overlap["strict_four_request_overlap"]),
        "long_slot0_processing_observed": slots["long_slot0_processing_observed"],
        "short_slots_1_2_3_processing_observed": slots["short_slots_1_2_3_processing_observed"],
        **({"cold_read_exclusive_or_unavailable": bool(prefill_gate),
            "shorts_done_within_limit_of_long_first_token": bool(
                long_semantic and all(short_semantics)
                and max(item[1] for item in short_semantics) - long_semantic[0]
                <= EXCLUSIVE_SHORT_DONE_S)}
           if COLD_READ_POLICY == "exclusive" else
           {"cold_short_semantic_during_long_prefill_or_unavailable": bool(prefill_gate)}),
    }
    passed = all(gates.values())
    if deadline_exceeded or timeout_or_deadline:
        status = "inconclusive"
    elif passed:
        status = "passed"
    else:
        status = "failed"
    partial = deadline_exceeded or setup_error is not None or not all(
        record["completed"] for record in [long_record, *shorts]) \
        or len(short_calls) != SHORT_REQUEST_COUNT
    error = None
    if setup_error:
        error = setup_error
    else:
        for record in [long_record, *shorts]:
            if record["error"]:
                error = record["error"]
                break
        if error is None and not passed:
            error = "one or more round gates failed"
    return {
        "round": round_index,
        "cold": cold,
        "warm_cached": not cold,
        "prompt_reused_from_cold": not cold,
        "status": status,
        "passed": passed,
        "partial": partial,
        "deadline_exceeded": deadline_exceeded,
        "setup_error": setup_error,
        "error": error,
        "elapsed_seconds": round(clock() - round_start, 3),
        "cpu_input_tokens": cpu_count,
        "long": {
            **_public(long_record),
            "validation": long_validation,
            "cpu_input_tokens": cpu_count,
            "server_input_matches_cpu_count": long_input_match,
            "not_truncated": long_not_truncated,
            "passed": long_passed,
        },
        "shorts": short_results,
        "slots": slots,
        "slots_note": ("/slots.n_prompt_tokens is the full prompt size, not prefill "
                       "progress; prefill/decode evidence uses /metrics prompt_read"),
        "prefill_decode_evidence": prefill_evidence,
        "cold_prefill_overlap_proved": bool(
            cold and prefill_evidence["available"] and prefill_evidence["observed"]),
        "cold_prefill_overlap_claimed_as_four_decoders": False,
        "overlap": overlap,
        "round_wall_seconds": round(round_wall, 3) if round_wall is not None else None,
        "total_server_output_tokens": output_total,
        "request_wall_output_tokens_per_second": (
            output_total / round_wall if output_total is not None and round_wall and round_wall > 0
            else None),
        "request_wall_rate_scope": (
            "actual server usage / request wall; includes prefill, queueing, and non-decode time; "
            "not active-window throughput"),
        "active_window_tokens_per_second": None,
        "active_window_unavailable_reason": (
            "no real per-token counters; SSE frames are not tokens"),
        "four_active_decoders_proved": False,
        "token_accounting": TOKEN_ACCOUNTING,
        "gates": gates,
        "monitor_errors": monitor_errors,
        "metrics_errors": metrics_errors,
        "sample_policy": {
            "long_requests": 1,
            "short_requests": SHORT_REQUEST_COUNT,
            "round_kind": "cold" if cold else "cached-repeat",
            "prompt_reused": not cold,
            "cache_reuse_counter": "unavailable",
            "cache_note": ("same prompt and slot path are repeated for cached rounds; exact "
                           "cached-token replay counters are not exposed and are not claimed"),
        },
    }


def run_round(client, args, managed, cpu_count, cold, round_index, deadline):
    clock = client.clock
    round_start = clock()
    snapshots, monitor_errors = [], []
    metrics_snapshots, metrics_errors = [], []
    long_call = None
    short_calls = []
    monitor = None
    deadline_exceeded = False
    setup_error = None
    try:
        long_call = _start_call(
            lambda: client.collect_anthropic(_long_payload(args, managed["content"]),
                                             args.reply_reserve), clock)
        activation = None
        consecutive_errors = 0
        while True:
            if deadline.remaining() <= 0:
                raise DeadlineExceeded("total qualification deadline exceeded")
            if long_call.done.is_set():
                break
            try:
                payload = client.call("/slots", timeout=min(float(args.timeout), 2.0))
                snapshots.append((clock(), processing_slot_ids(payload)))
                consecutive_errors = 0
                if 0 in snapshots[-1][1]:
                    activation = clock()
                    break
            except QualificationError as exc:
                monitor_errors.append(_safe_error(exc))
                consecutive_errors += 1
                if consecutive_errors >= 10:
                    raise QualificationError("unable to observe /slots") from None
            time.sleep(min(0.1, max(0.0, deadline.remaining())))
        if activation is not None and long_call.done.is_set():
            activation = None
        if activation is not None:
            monitor = SlotMonitor(client, args.timeout, clock, deadline, snapshots,
                                  metrics_snapshots)
            monitor.start()
            barrier = threading.Barrier(SHORT_REQUEST_COUNT)
            fixtures = [_short_fixture(round_index, index) for index in range(SHORT_REQUEST_COUNT)]
            for index, fixture in enumerate(fixtures):
                payload = _short_payload(args, fixture)

                def worker(payload=payload):
                    barrier.wait(timeout=max(0.001, min(30.0, deadline.remaining())))
                    return client.collect_openai(payload, args.short_output_tokens)

                short_calls.append(_start_call(worker, clock))
            if not _wait_calls([long_call, *short_calls], deadline, client):
                deadline_exceeded = True
        else:
            if not _wait_calls([long_call], deadline, client):
                deadline_exceeded = True
    except DeadlineExceeded as exc:
        deadline_exceeded = True
        client.abort()
        setup_error = None
    except QualificationError as exc:
        setup_error = str(exc)
        client.abort()
    except Exception:  # noqa: BLE001 - never persist a raw exception
        setup_error = "unexpected qualification failure"
        client.abort()
    finally:
        if monitor is not None:
            monitor.finish()
        monitor_errors.extend(monitor.errors if monitor is not None else [])
        metrics_errors.extend(monitor.metrics_errors if monitor is not None else [])
        if deadline_exceeded or setup_error:
            client.abort()
    if long_call is None:
        long_call = _start_call(lambda: (_ for _ in ()).throw(QualificationError("not started")),
                                clock)
        long_call.done.wait(0.01)
    fixtures = [_short_fixture(round_index, index) for index in range(len(short_calls))]
    report = _round_report(args, round_index, cold, managed, cpu_count,
                           long_call, short_calls, fixtures,
                           snapshots, metrics_snapshots, monitor_errors, metrics_errors,
                           deadline_exceeded, setup_error, round_start, clock)
    report["short_requests_started"] = len(short_calls)
    report["long_slots_activation_observed"] = any(
        ids and 0 in ids for _, ids in snapshots)
    return report


def _attempt(function):
    try:
        return function(), None
    except HttpStatusError as exc:
        return None, "HTTP request failed (status %d)" % exc.status
    except QualificationError as exc:
        return None, str(exc)


def run_smoke(client, args):
    gates, errors = {}, []
    models, error = _attempt(lambda: client.call("/v1/models"))
    ids = []
    if isinstance(models, dict) and isinstance(models.get("data"), list):
        ids = [item.get("id") for item in models["data"]
               if isinstance(item, dict) and isinstance(item.get("id"), str)]
    gates["models_authenticated"] = args.model in ids
    if error:
        errors.append(error)

    unauth_401 = wrong_401 = False
    for label, auth in (("unauthenticated", False), ("wrong_key", WRONG_KEY)):
        try:
            client.call("/v1/models", auth=auth)
        except HttpStatusError as exc:
            value = exc.status == 401
        except QualificationError as exc:
            errors.append(str(exc))
            value = False
        else:
            value = False
        if label == "unauthenticated":
            unauth_401 = value
        else:
            wrong_401 = value
    gates["models_unauthenticated_401"] = unauth_401
    gates["models_wrong_key_401"] = wrong_401

    runtime, error = _attempt(lambda: client.call("/runtime"))
    runtime_check = check_runtime(runtime)
    gates["runtime_policy"] = runtime_check["passed"]
    if error:
        errors.append(error)
    props, error = _attempt(lambda: client.call("/props"))
    props_check = check_props(props, args.model)
    gates["props_policy"] = props_check["passed"]
    if error:
        errors.append(error)
    slots_payload, error = _attempt(lambda: client.call("/slots"))
    slots_check = check_slots(slots_payload)
    gates["slots_policy"] = slots_check["passed"]
    if error:
        errors.append(error)

    q_result = None
    try:
        q_result = q.smoke(client, args.short_output_tokens)
        gates["strict_json_chat"] = bool(q_result.get("chat_structured"))
        gates["calculator_tool_roundtrip"] = bool(
            q_result.get("calculator_call") and q_result.get("tool_result_roundtrip"))
        gates["q_smoke_passed"] = bool(q_result.get("passed"))
    except q.QualificationError as exc:
        errors.append(str(exc))
        gates.update(strict_json_chat=False, calculator_tool_roundtrip=False,
                     q_smoke_passed=False)
    except Exception:  # noqa: BLE001
        errors.append("q smoke failed")
        gates.update(strict_json_chat=False, calculator_tool_roundtrip=False,
                     q_smoke_passed=False)

    overcontext_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": EXPECTED_RUNTIME["max_context"] + 1,
        "temperature": 0,
        "stream": True,
    }
    try:
        overcontext_status = client.status_for("/v1/chat/completions", overcontext_payload,
                                               timeout=min(float(args.timeout), 30.0))
    except QualificationError as exc:
        errors.append(str(exc))
        overcontext_status = None
    except Exception:  # noqa: BLE001 - a probe failure is a failed gate, not a crash
        errors.append("over-context probe failed")
        overcontext_status = None
    gates["overcontext_rejected_status_400"] = overcontext_status == 400
    redirects = getattr(client, "redirects_followed", 0)
    gates["redirects_not_followed"] = redirects == 0
    result = {
        "passed": all(gates.values()),
        "status": "passed" if all(gates.values()) else "failed",
        "gates": gates,
        "models": {"ids": ids},
        "runtime": runtime,
        "runtime_check": runtime_check,
        "props": {"n_ctx": props_check["n_ctx"],
                  "total_slots": props_check["total_slots"],
                  "model_alias": props_check["model_alias"]},
        "props_check": props_check,
        "slots": slots_check["slots"],
        "slots_check": slots_check,
        "auth_security": {
            "unauthenticated_models_401": unauth_401,
            "wrong_key_models_401": wrong_401,
            "redirects_followed": redirects,
            "proxies_disabled": True,
        },
        "overcontext": {
            "status": overcontext_status,
            "tiny_prompt": True,
            "huge_max_tokens": EXPECTED_RUNTIME["max_context"] + 1,
            "request_count_safe": "stream headers only; no large prefill or generation consumed",
        },
        "q_smoke": q_result,
        "errors": errors,
        "scope": ("declared limits, authentication, structured chat, calculator tool/result, "
                  "and over-context rejection; not model/metadata capacity and not SWE parity"),
    }
    return result


def run_mixed(client, args, report, deadline):
    mixed = {
        "status": "inconclusive",
        "passed": False,
        "phase": "preflight",
        "error": None,
        "rounds_requested": 1 + args.warm_rounds,
        "rounds_completed": 0,
        "deadline_exceeded": False,
    }
    report["mixed"] = mixed
    gates = {}
    try:
        runtime = client.call("/runtime")
        runtime_check = check_runtime(runtime)
        gates["runtime_policy"] = runtime_check["passed"]
        mixed["runtime"] = runtime
        mixed["runtime_check"] = runtime_check
        props = client.call("/props")
        props_check = check_props(props, args.model)
        gates["props_policy"] = props_check["passed"]
        mixed["props"] = {"n_ctx": props_check["n_ctx"],
                          "total_slots": props_check["total_slots"],
                          "model_alias": props_check["model_alias"]}
        slots = client.call("/slots")
        slots_check = check_slots(slots)
        gates["slots_policy"] = slots_check["passed"]
        mixed["slots"] = slots_check["slots"]
        if not all(gates.values()):
            raise QualificationError("runtime/props/slots preflight failed")
        if args.long_context > EXPECTED_RUNTIME["max_context"]:
            raise QualificationError("--long-context exceeds the runtime maximum")
        if args.short_context > EXPECTED_RUNTIME["short_context"]:
            raise QualificationError("--short-context exceeds the runtime short window")
        target = args.long_context - args.reply_reserve - args.safety_reserve
        if target <= 0:
            raise QualificationError("reply and safety reserves leave no prompt target")
        mixed["phase"] = "calibration"
        mixed["calibration"] = {
            "completed": False,
            "prompt_target_tokens": target,
            "formula": "long_context - reply_reserve - safety_reserve",
            "long_context": args.long_context,
            "reply_reserve": args.reply_reserve,
            "safety_reserve": args.safety_reserve,
        }
        managed = calibrate_archive(client, args.model, target, deadline)
        calibration = managed["metadata"]
        mixed["calibration"] = dict(calibration, completed=True)
        if not calibration["within_64_tokens_under_target"]:
            raise QualificationError("prompt count is not within 64 tokens under target")
        mixed["phase"] = "rounds"
        mixed.update(
            cpu_input_tokens=calibration["prompt_count_tokens"],
            prompt_sha256=calibration["prompt_sha256"],
            needle_positions=calibration["needle_positions"],
            long_request={
                "endpoint": LONG_ENDPOINT,
                "count_endpoint": COUNT_ENDPOINT,
                "model": args.model,
                "max_tokens": args.reply_reserve,
                "thinking": {"type": "disabled"},
                "temperature": 0,
                "stream": True,
                "count_and_generation_messages_and_thinking_match": True,
                "rendered_input_counted_before_inference": True,
            },
            short_request={
                "endpoint": SHORT_ENDPOINT,
                "max_tokens": args.short_output_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": SHORT_REASONING_EFFORT,
                "chat_template_kwargs": {
                    "reasoning_effort": SHORT_REASONING_EFFORT},
            },
        )
        rounds = []
        expected_rounds = 1 + args.warm_rounds
        for index in range(expected_rounds):
            cold = index == 0
            round_report = run_round(client, args, managed,
                                     calibration["prompt_count_tokens"],
                                     cold, index, deadline)
            rounds.append(round_report)
            mixed["rounds"] = rounds
            mixed["rounds_completed"] = len(rounds)
            if not round_report["passed"]:
                if round_report["status"] == "inconclusive":
                    mixed["deadline_exceeded"] = bool(round_report["deadline_exceeded"])
                break
        completed = len(rounds) == expected_rounds
        all_passed = completed and all(item["passed"] for item in rounds)
        cold_evidence = (rounds[0].get("prefill_decode_evidence") or {}) if rounds else {}
        mixed["prefill_overlap"] = {
            "cold_available": bool(cold_evidence.get("available")),
            "cold_proved": bool(cold_evidence.get("observed")),
            "claim": ("proved" if cold_evidence.get("observed") else
                      "unavailable_not_claimed" if not cold_evidence.get("available") else
                      "not_proved"),
            "scope": ("long prefill plus a short semantic-delta interval; request overlap "
                      "remains a separate label and never means four decoders"),
        }
        gates.update({
            "calibration_within_64_tokens_under_target":
                calibration["within_64_tokens_under_target"],
            "cold_round_passed": bool(rounds and rounds[0]["passed"]),
            **({"cold_read_exclusive_gate_passed": bool(
                    rounds and rounds[0]["gates"].get("cold_read_exclusive_or_unavailable"))}
               if COLD_READ_POLICY == "exclusive" else
               {"cold_prefill_overlap_gate_passed": bool(
                    rounds and rounds[0]["gates"].get(
                        "cold_short_semantic_during_long_prefill_or_unavailable"))}),
            "warm_cached_rounds_all_passed": bool(
                completed and all(item["passed"] for item in rounds[1:])),
            "all_rounds_completed": completed,
            "no_deadline": not mixed["deadline_exceeded"],
        })
        full = bool(all_passed and all(gates.values()))
        round_inconclusive = any(item.get("status") == "inconclusive" for item in rounds)
        mixed["gates"] = gates
        mixed["passed"] = full
        mixed["full_mixed_capacity_proved"] = full
        mixed["partial"] = not completed
        if mixed["deadline_exceeded"] or round_inconclusive:
            mixed["status"] = "inconclusive"
            mixed["error"] = ("total qualification deadline exceeded before all gates completed"
                              if mixed["deadline_exceeded"] else
                              "a round was inconclusive before all gates completed")
        elif full:
            mixed["status"] = "passed"
        else:
            mixed["status"] = "failed"
            if mixed["error"] is None:
                mixed["error"] = "one or more mixed-mode gates failed"
        if not full:
            mixed["capacity_claim"] = "not proved; all gates did not actually complete"
        return mixed["status"]
    except DeadlineExceeded:
        mixed["phase"] = mixed.get("phase", "preflight")
        mixed["status"] = "inconclusive"
        mixed["deadline_exceeded"] = True
        mixed["error"] = "total qualification deadline exceeded"
        mixed["gates"] = gates
        mixed["partial"] = True
        mixed["capacity_claim"] = "not proved; deadline expired"
        report["deadline_exceeded"] = True
        return "inconclusive"
    except RequestTimeout:
        mixed["status"] = "inconclusive"
        mixed["error"] = "request timed out before all gates completed"
        mixed["gates"] = gates
        mixed["partial"] = True
        mixed["capacity_claim"] = "not proved; request timeout"
        return "inconclusive"
    except QualificationError as exc:
        mixed["status"] = "failed"
        mixed["error"] = str(exc)
        mixed["gates"] = gates
        mixed["partial"] = True
        mixed["capacity_claim"] = "not proved"
        return "failed"
    except Exception:  # noqa: BLE001
        mixed["status"] = "failed"
        mixed["error"] = "unexpected mixed qualification failure"
        mixed["gates"] = gates
        mixed["partial"] = True
        mixed["capacity_claim"] = "not proved"
        return "failed"


def redact_report(value):
    if isinstance(value, dict):
        return {key: redact_report(item) for key, item in value.items()
                if str(key).lower() not in FORBIDDEN_REPORT_KEYS}
    if isinstance(value, list):
        return [redact_report(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return None


def write_report(path, report):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(redact_report(report), indent=2,
                                    sort_keys=True, allow_nan=False) + "\n")
        return True
    except (FileExistsError, OSError, ValueError):
        return False


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080",
                        help="server origin without a /v1 suffix")
    parser.add_argument("--model", default=ALIAS)
    parser.add_argument("--mode", choices=("smoke", "mixed"), default="smoke")
    parser.add_argument("--runtime-split", default="%d,%d" % DEFAULT_SPLIT,
                        help="MAX,SHORT: the candidate's long and short windows (sum with 3 shorts = 360448)")
    parser.add_argument("--cold-read-policy", choices=COLD_READ_POLICIES, default="overlap",
                        help="exclusive: the runtime reads a cold prompt alone (no short progress inside it)")
    parser.add_argument("--long-context", type=int, default=None)
    parser.add_argument("--short-context", type=int, default=None)
    parser.add_argument("--output", required=True, help="new JSON report path; existing paths are refused")
    parser.add_argument("--timeout", type=float, default=300,
                        help="bounded per-request network timeout in seconds")
    parser.add_argument("--deadline-seconds", type=float, default=2700,
                        help="total wall-clock deadline for the whole qualification")
    parser.add_argument("--reply-reserve", type=int, default=8192)
    parser.add_argument("--safety-reserve", type=int, default=1024)
    parser.add_argument("--short-output-tokens", type=int, default=256)
    parser.add_argument("--warm-rounds", type=int, default=2,
                        help="cached repeat rounds after the cold long round")
    args = parser.parse_args(argv)
    try:
        split = tuple(int(part, 10) for part in args.runtime_split.split(","))
        if len(split) != 2:
            raise ValueError
        configure_split(*split)
    except (ValueError, QualificationError):
        parser.error("--runtime-split must be MAX,SHORT with MAX + 3*SHORT = 360448, aligned, SHORT >= 32768")
    global COLD_READ_POLICY
    COLD_READ_POLICY = args.cold_read_policy
    if args.long_context is None:
        args.long_context = EXPECTED_RUNTIME["max_context"]
    if args.short_context is None:
        args.short_context = EXPECTED_RUNTIME["short_context"]
    if not args.model or any(ord(char) < 32 or ord(char) == 127 for char in args.model):
        parser.error("--model must be a non-empty single-line name")
    if args.long_context < 1 or args.short_context < 1:
        parser.error("--long-context and --short-context must be positive")
    if args.long_context > EXPECTED_RUNTIME["max_context"]:
        parser.error("--long-context cannot exceed the %d runtime maximum" % EXPECTED_RUNTIME["max_context"])
    if args.short_context > EXPECTED_RUNTIME["short_context"]:
        parser.error("--short-context cannot exceed the %d runtime short window" % EXPECTED_RUNTIME["short_context"])
    if args.short_output_tokens < 1 or args.short_output_tokens >= args.short_context:
        parser.error("--short-output-tokens must be positive and below --short-context")
    if args.reply_reserve < 1 or args.safety_reserve < 0:
        parser.error("--reply-reserve must be positive and --safety-reserve nonnegative")
    if args.long_context - args.reply_reserve - args.safety_reserve < 256:
        parser.error("reserves must leave at least 256 prompt tokens")
    if args.warm_rounds < 0:
        parser.error("--warm-rounds cannot be negative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if not math.isfinite(args.deadline_seconds) or args.deadline_seconds <= 0:
        parser.error("--deadline-seconds must be positive and finite")
    try:
        validate_base_url(args.base_url)
    except QualificationError as exc:
        parser.error(str(exc))
    return args


def base_report(args):
    mixed = args.mode == "mixed"
    warm = args.warm_rounds if mixed else 0
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL,
        "mode": args.mode,
        "status": "inconclusive",
        "passed": False,
        "inconclusive": True,
        "partial": False,
        "full_mixed_capacity_proved": False,
        "deadline_exceeded": False,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "finished_at": None,
        "elapsed_seconds": None,
        "base_url": args.base_url,
        "model": args.model,
        "scope": QUALIFICATION_SCOPE,
        "credential_policy": "environment variable only; no credential files are read",
        "settings": {
            "base_url": args.base_url,
            "model": args.model,
            "mode": args.mode,
            "long_context": args.long_context,
            "short_context": args.short_context,
            "timeout_seconds": args.timeout,
            "deadline_seconds": args.deadline_seconds,
            "reply_reserve_tokens": args.reply_reserve,
            "safety_reserve_tokens": args.safety_reserve,
            "short_output_tokens": args.short_output_tokens,
            "warm_rounds": args.warm_rounds,
            "long_generation_endpoint": LONG_ENDPOINT,
            "long_count_endpoint": COUNT_ENDPOINT,
            "short_generation_endpoint": SHORT_ENDPOINT,
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "stream": True,
            "server_lifecycle_actions": False,
            "history_or_prompt_body_persisted": False,
            "token_accounting": TOKEN_ACCOUNTING,
        },
        "sample_policy": {
            "cold_long_rounds": 1 if mixed else 0,
            "warm_cached_long_rounds": warm,
            "short_requests_per_round": SHORT_REQUEST_COUNT if mixed else 0,
            "total_long_requests": 1 + warm if mixed else 0,
            "total_short_requests": SHORT_REQUEST_COUNT * (1 + warm) if mixed else 0,
            "samples_are_explicit_not_aggregated_medians": True,
            "counts_exclude_smoke_gates": True,
            "extra_live_second_long_probe": False,
            "note": ("one cold plus the requested cached repeats; the second-long queue is "
                     "covered by an offline policy/observation test, not another live 256K request"),
        },
        "runtime": None,
        "props": None,
        "slots": None,
        "queue_policy_evidence": {
            "live_second_long_probe": False,
            "reason": ("no second 256K request or queue-blocking inference is sent; a queued "
                       "long request has no slot identity, so /slots cannot prove it active"),
            "runtime_affinity_helper": "eligible_slots(required > short_context) == (0,)",
            "covered_by_offline_tests": True,
        },
        "smoke": None,
        "mixed": None,
        "error": None,
        "throughput_claim": "none; active-window TPS is null without real per-token counters",
        "semantics_scope": ("retrieval plus basic structured text; not coding, SWE, or quality parity"),
    }


def _finish(report, status, error=None, partial=False, deadline_exceeded=False):
    report["status"] = status
    report["passed"] = status == "passed"
    report["inconclusive"] = status == "inconclusive"
    report["partial"] = bool(partial)
    if deadline_exceeded:
        report["deadline_exceeded"] = True
    if error is not None:
        report["error"] = error
    report["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return report


def _install_interrupt_handlers():
    """Turn SIGTERM into KeyboardInterrupt so a partial report can be saved."""
    previous = {}

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    try:
        previous[signal.SIGTERM] = signal.signal(signal.SIGTERM, interrupt)
    except (AttributeError, OSError, ValueError):
        pass
    return previous


def main(argv=None):
    args = arguments(argv)
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        print("FAIL: output path already exists")
        return 1
    previous_handlers = _install_interrupt_handlers()
    report = base_report(args)
    started = time.monotonic()
    deadline = Deadline(args.deadline_seconds, clock=time.monotonic)
    client = None
    status = "failed"
    error = None
    partial = False
    try:
        key = load_api_key(os.environ)
        if not key:
            raise QualificationError("API_KEY environment variable is required")
        client = HttpClient(args.base_url, key, args.timeout)
        client.set_deadline(deadline)
        report["base_url"] = client.base_url
        smoke = run_smoke(client, args)
        report["smoke"] = smoke
        report["runtime"] = smoke.get("runtime")
        report["props"] = smoke.get("props")
        report["slots"] = smoke.get("slots")
        if args.mode == "smoke":
            status = "passed" if smoke["passed"] else "failed"
            if status != "passed":
                error = "smoke gates failed"
        else:
            if not smoke["passed"]:
                report["mixed"] = {
                    "status": "not_run",
                    "passed": False,
                    "reason": "smoke_failed",
                    "full_mixed_capacity_proved": False,
                }
                status = "failed"
                error = "smoke gates failed; mixed capacity was not attempted"
            else:
                status = run_mixed(client, args, report, deadline)
                mixed = report.get("mixed") or {}
                if mixed.get("deadline_exceeded"):
                    report["deadline_exceeded"] = True
                partial = bool(mixed.get("partial")) or status == "inconclusive"
                if status != "passed":
                    error = mixed.get("error") or "mixed qualification did not pass"
    except DeadlineExceeded as exc:
        status, error, partial = "inconclusive", str(exc), True
        report["deadline_exceeded"] = True
    except QualificationError as exc:
        status, error = "failed", str(exc)
    except KeyboardInterrupt:
        status, error, partial = "inconclusive", "interrupted", True
    except Exception:  # noqa: BLE001 - raw exceptions may contain secrets or paths
        status, error = "failed", "unexpected qualification failure"
    finally:
        if client is not None:
            client.abort()
        for _signal, _handler in previous_handlers.items():
            try:
                signal.signal(_signal, _handler)
            except (OSError, ValueError):
                pass
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if status == "passed" and args.mode == "mixed":
            mixed = report.get("mixed") or {}
            report["full_mixed_capacity_proved"] = bool(
                mixed.get("full_mixed_capacity_proved") and mixed.get("passed"))
        else:
            report["full_mixed_capacity_proved"] = False
        _finish(report, status, error, partial,
                report.get("deadline_exceeded", False))
        saved = write_report(output, report)
    if not saved:
        print("FAIL: unable to save report")
        return 1
    print(("PASS" if status == "passed" else "INCONCLUSIVE" if status == "inconclusive"
           else "FAIL") + ": " + args.mode + " qualification; report saved")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
