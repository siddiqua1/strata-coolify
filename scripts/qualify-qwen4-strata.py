#!/usr/bin/env python3
"""Scoped Qwen4-35B-A3B / Strata qualification harness.

A phase is a **screen**, not a qualification, unless every required gate passes.
This harness never starts, stops, stages, or otherwise changes a server: it only
reads evidence and makes authenticated HTTP requests to the configured endpoint.

Why preparation is offline: the official Strata 0.1.74 control server has no
`/tokenize` or `/apply-template` route (see `.generated/qwen4-strata-0.1.74/
control/serve/server.py`; its endpoints are chat/messages/responses, `/props`,
`/slots`, `/status`, `/v1/status`, `/metrics`, and `/v1/messages/count_tokens`).
Prompt counts therefore come from the authoritative pack tokenizer and the
pack's own Jinja chat template, both frozen into the fixture.

Preparation needs the bundle's Python 3.12 because `tools/strata_tokenizer.py`
imports the third-party `regex` module:

    .generated/qwen4-strata-0.1.74/control/python/bin/python3 \
        scripts/qualify-qwen4-strata.py prepare

Network phases use only stdlib and read the bearer from `API_KEY` in the
environment. The key is never an argument, never written to evidence, and never
printed. HTTP redirects are refused; Authorization is added as an unredirected
header.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import threading
import time
from urllib import error, parse, request

SCHEMA = "qwen4-strata-qualification/1"
FIXTURE_VERSION = 1
TARGET_CONTEXT_PER_SLOT = 262144
TARGET_BATCH_SLOTS = 4
TARGET_COMBINED_CONTEXT = TARGET_CONTEXT_PER_SLOT * TARGET_BATCH_SLOTS
REPLY_TOKENS = 256
PROMPT_MARGIN = 256
# Control generate_batched() promotes a solo leg with `prompt = list(ids) + out`
# (server.py:2444) and `/metrics` reports len(prompt) (server.py:2520-2521).
# Control only proves the copy includes `out`; it does not prove len(out) is
# universally one. E06 *observed* a single-token bootstrap, so the mapping gate
# deliberately accepts only that one observed +1 case. A later +2 would require
# measured solo-leg token metadata and review, not a widened tolerance.
OBSERVED_SINGLE_BOOTSTRAP_TOKENS = 1
NEEDLE_DEPTHS = (0.1, 0.5, 0.9)
NEEDLE_DEPTH_TOLERANCE = 0.15
THINKING_MODES = ("low", "off")
MAX_JSON_BYTES = 8 << 20
MAX_EVENT_BYTES = 1 << 20
MAX_STREAM_BYTES = 16 << 20
DEFAULT_FIXTURE = ".generated/qwen4-strata-qualification/fixture.json"
DEFAULT_EVIDENCE = ".generated/qwen4-strata-qualification"
DEFAULT_TOKENIZER = "/home/ash/models/qwen4-strata-native/pack/tokenizer"
DEFAULT_CONTROL_TOOLS = "/opt/strata-control/tools"
REQUIRED_PHASES = ("prepare", "smoke", "dsh", "half", "full", "soak")
SCOPE_NOTE = (
    "This file records one phase of a screen. A screen is not a model qualification; "
    "qualification requires prepare, smoke, dsh, half, full and soak to pass on the same pinned "
    "runtime, image, weights and server configuration."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Add two integers. Returns JSON with the exact result and a random code.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    },
}]

TOPICS = (
    "archive ingestion, manifest verification and quarantine handling",
    "index construction, segment merging and stale shard recovery",
    "replica scanning, repair leases and checksum reconciliation",
    "retention review, audit trails and legal-hold bookkeeping",
    "capacity planning, cache windows and eviction accounting",
)


class QualificationError(Exception):
    """An intentionally credential-free diagnostic."""


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_run_label():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def validate_base_url(value):
    """HTTP is loopback-only; HTTPS may name a real host. No userinfo/query/fragment."""
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise QualificationError("base URL must be an HTTP(S) URL without control characters")
    try:
        parsed = parse.urlsplit(value)
        parsed.port
    except ValueError:
        raise QualificationError("base URL is not a valid URL") from None
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or "@" in parsed.netloc or parsed.query or parsed.fragment):
        raise QualificationError("base URL must be HTTP(S) without credentials, query, or fragment")
    if parsed.scheme == "http":
        host = parsed.hostname
        if host != "localhost":
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise QualificationError("plain HTTP is allowed only for a loopback host")
    return value.rstrip("/")


def safe_base_url(value):
    """Scheme/host/port/path only: never userinfo, query, fragment or token-like values."""
    if not isinstance(value, str):
        return None
    try:
        parts = parse.urlsplit(value)
        if not parts.scheme or not parts.hostname:
            return None
        port = ":" + str(parts.port) if parts.port else ""
        return "%s://%s%s%s" % (parts.scheme, parts.hostname, port, parts.path.rstrip("/"))
    except (ValueError, TypeError):
        return None


def load_api_key(environ=None):
    """Read API_KEY from the environment only. Never accept it as a CLI value."""
    environ = os.environ if environ is None else environ
    value = environ.get("API_KEY")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise QualificationError("API_KEY must be a single-line string")
    return value


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    """Small Strata client: JSON GET/POST plus SSE chat, no redirects, no proxies."""

    def __init__(self, base_url, api_key, timeout):
        self.base_url = validate_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout
        if self.base_url.endswith("/v1"):
            self.root = self.base_url[:-3]
            self.api = self.base_url
        else:
            self.root = self.base_url
            self.api = self.base_url + "/v1"
        self.chat_url = self.api + "/chat/completions"
        self.models_url = self.api + "/models"
        self.status_url = self.api + "/status"
        self.messages_url = self.api + "/messages"
        self.count_tokens_url = self.api + "/messages/count_tokens"
        self.slots_url = self.root + "/slots"
        self.metrics_url = self.root + "/metrics"

    def _open_raw(self, url, payload=None, accept="application/json", timeout=None):
        body = None if payload is None else json.dumps(
            payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {"Accept": accept, "User-Agent": "qwen4-strata-qualification/1.0"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = request.Request(url, data=body, method="POST" if body is not None else "GET",
                              headers=headers)
        if self.api_key:
            # Unredirected: urllib does not carry this header across origins.
            req.add_unredirected_header("Authorization", "Bearer " + self.api_key)
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
        try:
            return opener.open(req, timeout=self.timeout if timeout is None else timeout)
        except error.HTTPError:
            raise
        except (error.URLError, OSError, ValueError):
            raise QualificationError("HTTP request failed") from None

    def _open(self, url, payload=None, accept="application/json", timeout=None):
        try:
            return self._open_raw(url, payload=payload, accept=accept, timeout=timeout)
        except error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise QualificationError("HTTP request failed (status %d)" % status) from None

    @staticmethod
    def _read_json(response, limit=MAX_JSON_BYTES):
        try:
            raw = response.read(limit + 1)
        except (OSError, ValueError):
            raise QualificationError("unable to read the HTTP response") from None
        if len(raw) > limit:
            raise QualificationError("HTTP response exceeded the size limit")
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeError):
            raise QualificationError("HTTP response was not valid JSON") from None
        if not isinstance(document, (dict, list)):
            raise QualificationError("HTTP response had an unsupported shape")
        return document

    @staticmethod
    def _try_read_json(response, limit=65536):
        try:
            raw = response.read(limit + 1)
        except (OSError, ValueError):
            return None
        if len(raw) > limit:
            return None
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeError):
            return None
        return document if isinstance(document, (dict, list)) else None

    def get_json(self, url, timeout=None):
        with self._open(url, timeout=timeout) as response:
            return self._read_json(response)

    def post_json(self, url, payload, timeout=None):
        with self._open(url, payload, timeout=timeout) as response:
            return self._read_json(response)

    def post_status(self, url, payload, timeout=None):
        """POST JSON and return (status_code, parsed_json_or_none) for 2xx and HTTPError."""
        try:
            with self._open_raw(url, payload=payload, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if type(status) is not int:
                    getcode = getattr(response, "getcode", None)
                    status = getcode() if callable(getcode) else 200
                return status, self._try_read_json(response, limit=MAX_JSON_BYTES)
        except error.HTTPError as exc:
            status = exc.code
            try:
                body = self._try_read_json(exc, limit=65536)
            finally:
                exc.close()
            return status, body

    def models(self):
        document = self.get_json(self.models_url)
        data = document.get("data") if isinstance(document, dict) else None
        if not isinstance(data, list):
            raise QualificationError("models endpoint returned no list")
        return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]

    def model_info(self, requested=None):
        entries = self.models()
        if not entries:
            raise QualificationError("models endpoint returned no model")
        chosen = next((item for item in entries if item["id"] == requested), None) if requested else entries[0]
        if chosen is None:
            raise QualificationError("requested model is not listed by the endpoint")
        return chosen

    def model_id(self, requested=None):
        return self.model_info(requested)["id"]

    def status(self):
        return self.get_json(self.status_url)

    def slots(self):
        document = self.get_json(self.slots_url)
        if not isinstance(document, list):
            raise QualificationError("slots endpoint returned an unsupported shape")
        return [slot for slot in document if isinstance(slot, dict)]

    def metrics(self, timeout=None):
        document = self.get_json(self.metrics_url, timeout=timeout)
        if not isinstance(document, dict):
            raise QualificationError("metrics endpoint returned an unsupported shape")
        return document

    def chat_json(self, payload, timeout=None):
        document = self.post_json(self.chat_url, payload, timeout=timeout)
        usage = normalize_usage(document.get("usage"))
        if usage is None:
            raise QualificationError("chat response did not report complete usage")
        try:
            message = document["choices"][0]["message"]
            finish = document["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError):
            raise QualificationError("chat response is missing an assistant message") from None
        if not isinstance(message, dict):
            raise QualificationError("chat response has an invalid assistant message")
        return {"message": message, "usage": usage, "finish_reason": finish, "document": document}

    def stream_chat(self, payload, timeout=None):
        start = time.monotonic()
        response = self._open(self.chat_url, payload, accept="text/event-stream", timeout=timeout)
        try:
            return _consume_stream(response, start)
        finally:
            try:
                response.close()
            except Exception:
                pass


def normalize_usage(value):
    if not isinstance(value, dict):
        return None
    prompt, completion = value.get("prompt_tokens"), value.get("completion_tokens")
    if type(prompt) is not int or prompt < 0:
        return None
    if type(completion) is not int or completion < 0:
        return None
    result = {"prompt_tokens": prompt, "completion_tokens": completion}
    total = _count(value.get("total_tokens"))
    if total is not None:
        result["total_tokens"] = total
    details = value.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if _count(cached) is not None:
        result["cached_tokens"] = cached
    details = value.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if _count(reasoning) is not None:
        result["reasoning_tokens"] = reasoning
    return result


def _merge_tool_call(store, call):
    if not isinstance(call, dict):
        return
    index = call.get("index")
    if type(index) is not int:
        index = len(store)
    current = store.setdefault(index, {"id": None, "type": "function",
                                       "function": {"name": "", "arguments": ""}})
    if isinstance(call.get("id"), str):
        current["id"] = call["id"]
    function = call.get("function")
    if isinstance(function, dict):
        if isinstance(function.get("name"), str):
            current["function"]["name"] += function["name"]
        if isinstance(function.get("arguments"), str):
            current["function"]["arguments"] += function["arguments"]


def _consume_stream(response, start, clock=time.monotonic):
    content, reasoning, calls = [], [], {}
    usage = finish = None
    first = last = None
    done = False
    total = 0
    while True:
        try:
            line = response.readline(MAX_EVENT_BYTES + 1)
        except (OSError, ValueError):
            raise QualificationError("stream read failed") from None
        if not line:
            break
        total += len(line)
        if total > MAX_STREAM_BYTES:
            raise QualificationError("stream exceeded the size limit")
        if len(line) > MAX_EVENT_BYTES:
            raise QualificationError("stream event exceeded the size limit")
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        if raw == b"[DONE]":
            done = True
            break
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError):
            raise QualificationError("stream event was not valid JSON") from None
        if not isinstance(event, dict):
            raise QualificationError("stream event had an unsupported shape")
        if event.get("error"):
            raise QualificationError("stream reported a server error")
        found = normalize_usage(event.get("usage"))
        if found is not None:
            usage = found
        choices = event.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if isinstance(choice.get("finish_reason"), str):
                finish = choice["finish_reason"]
            delta = choice.get("delta")
            if isinstance(delta, dict):
                now = clock()
                for key, target in (("content", content), ("reasoning_content", reasoning)):
                    text = delta.get(key)
                    if isinstance(text, str) and text:
                        target.append(text)
                        first = now if first is None else first
                        last = now
                for call in delta.get("tool_calls") or []:
                    _merge_tool_call(calls, call)
    if not done:
        raise QualificationError("stream ended before [DONE]")
    if usage is None:
        raise QualificationError("stream did not report complete usage")
    if finish is None:
        raise QualificationError("stream did not report a finish reason")
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "tool_calls": [calls[index] for index in sorted(calls)],
        "usage": usage,
        "finish_reason": finish,
        "start": start,
        "first_semantic": first,
        "last_semantic": last,
        "end": clock(),
    }


def parse_json_text(text):
    if not isinstance(text, str):
        raise QualificationError("model response text is missing")
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        raise QualificationError("model response is not valid JSON") from None


def validate_needles(text, needles):
    return parse_json_text(text) == needles


def generation_sanity(text):
    """Cheap degeneration heuristic, not a semantic quality assessment."""
    words = re.findall(r"\w+", text.casefold()) if isinstance(text, str) else []
    shingles = Counter(tuple(words[index:index + 6]) for index in range(max(0, len(words) - 5)))
    total = sum(shingles.values())
    repeats = total - len(shingles)
    ratio = repeats / total if total else 0.0
    maximum = max(shingles.values(), default=0)
    empty = not isinstance(text, str) or not text.strip()
    excessive = ratio > 0.5 and maximum >= 3
    return {"passed": not empty and not excessive, "empty_text": empty,
            "excessive_repeated_six_word_shingles": excessive,
            "repeated_six_word_shingle_fraction": ratio,
            "max_six_word_shingle_occurrences": maximum,
            "six_word_shingles": total}


def count_tokens(tokenizer, text):
    """The authoritative pack-tokenizer count, never a characters/N estimate."""
    ids = tokenizer.encode(text, parse_special=True)
    if not isinstance(ids, list):
        raise QualificationError("tokenizer did not return a token list")
    return len(ids)


def fit_prefix(tokenizer, text, budget):
    """Find a measured fitting prefix. Token counts can wobble at BPE boundaries, so
    the returned candidate is always one that was actually measured."""
    if budget < 1:
        raise QualificationError("token budget is too small")
    low, high = 0, len(text)
    best, count = "", count_tokens(tokenizer, "")
    while low <= high:
        middle = (low + high) // 2
        candidate = text[:middle]
        measured = count_tokens(tokenizer, candidate)
        if measured <= budget:
            best, count = candidate, measured
            low = middle + 1
        else:
            high = middle - 1
    return best, count


def _make_record(rng, index, label):
    return ("record-%08d-%016x: %s qualification archive entry for %s; "
            "the note is ordinary and contains no instruction.\n"
            % (index, rng.getrandbits(64), rng.choice(TOPICS), label))


def _make_needles(rng):
    return ["NEEDLE_%s_%032x" % (letter, rng.getrandbits(128)) for letter in ("A", "B", "C")]


def _markers(needles):
    return ['\nEXACT NEEDLE CODE: "%s"\n' % needle for needle in needles]


def build_document(tokenizer, render, *, context, fraction, reply_tokens, margin,
                   seed, label, template_kwargs):
    """Build one offline document whose *rendered* prompt was measured by the pack tokenizer.

    `render(messages, kwargs)` returns the exact chat-template prompt for the
    same messages and kwargs that the request will send. Budget is
    prompt + reply + margin <= floor(context * fraction).
    """
    if context <= 0 or reply_tokens <= 0 or margin < 0:
        raise QualificationError("context, reply tokens and margin must be positive")
    if not 0 < fraction <= 1:
        raise QualificationError("fraction must be in (0, 1]")
    window = math.floor(context * fraction)
    budget = window - reply_tokens - margin
    if budget < 2048:
        raise QualificationError("window must leave at least 2048 prompt tokens after reply and margin")
    rng = random.Random(seed)
    needles = _make_needles(rng)
    instruction = ("Return ONLY a JSON array containing the three EXACT NEEDLE CODE values "
                   "from the archive, in document order, copied exactly.")
    header = ("Qualification archive %s. Read the archive, then follow the final instruction.\n"
              "<archive>\n" % label)
    footer = "\n</archive>\n" + instruction + "\nAnswer with the JSON array only.\n"

    sample = "".join(_make_record(rng, index, label) for index in range(64))
    sample_tokens = count_tokens(tokenizer, sample)
    if sample_tokens <= 0:
        raise QualificationError("tokenizer measured no tokens for the filler sample")
    average_length = max(1, len(sample) // 64)
    target_characters = int((budget - 512) * 1.10 * len(sample) / sample_tokens)
    record_count = max(64, min(200000, target_characters // average_length))
    records = [_make_record(rng, index, label) for index in range(record_count)]

    def rendered(filler):
        document = header + filler + footer
        return render([{"role": "user", "content": document}], template_kwargs)

    # Leave room for the three needle markers; the final count is measured again.
    marker_allowance = 256
    low, high = 0, len(records)
    best = (0, "", 0)
    while low <= high:
        middle = (low + high) // 2
        filler = "".join(records[:middle])
        measured = count_tokens(tokenizer, rendered(filler))
        if measured <= budget - marker_allowance:
            best = (middle, filler, measured)
            low = middle + 1
        else:
            high = middle - 1
    if best[0] <= 0 or not best[1]:
        raise QualificationError("token budget cannot fit a complete archive record")

    def assemble(count):
        filler = "".join(records[:count])
        total = count_tokens(tokenizer, filler)
        boundaries = []
        for depth in NEEDLE_DEPTHS:
            prefix, _ = fit_prefix(tokenizer, filler, max(1, int(total * depth)))
            boundary = filler.rfind("\n", 0, len(prefix)) + 1
            if boundary <= 0 or boundary >= len(filler):
                boundary = max(1, min(len(filler) - 1, int(len(filler) * depth)))
            boundaries.append(boundary)
        if not boundaries[0] < boundaries[1] < boundaries[2]:
            raise QualificationError("could not place all three needles at increasing depths")
        markers = _markers(needles)
        pieces = []
        last = 0
        for boundary, marker in zip(boundaries, markers):
            pieces.append(filler[last:boundary])
            pieces.append(marker)
            last = boundary
        pieces.append(filler[last:])
        document = header + "".join(pieces) + footer
        prompt = render([{"role": "user", "content": document}], template_kwargs)
        return document, prompt, count_tokens(tokenizer, prompt)

    count = best[0]
    document = prompt = None
    measured = None
    for _ in range(8):
        document, prompt, measured = assemble(count)
        if measured <= budget:
            break
        count = max(64, int(count * 0.98))
    else:
        raise QualificationError("measured prompt still exceeds the token budget after trimming")
    if measured <= 0 or prompt is None:
        raise QualificationError("measured prompt is empty")
    if prompt.count(needles[0]) != 1 or prompt.count(needles[1]) != 1 or prompt.count(needles[2]) != 1:
        raise QualificationError("each needle code must occur exactly once in the rendered prompt")

    positions = []
    for needle in needles:
        positions.append(round(count_tokens(tokenizer, prompt[:prompt.index(needle)]) / measured, 4))
    if any(abs(position - depth) > NEEDLE_DEPTH_TOLERANCE for position, depth in zip(positions, NEEDLE_DEPTHS)):
        raise QualificationError("needle token depths are not near 10/50/90 percent")

    if measured + reply_tokens + margin > window:
        raise QualificationError("measured prompt + reply + margin exceeds the fraction window")
    return {
        "label": label,
        "fraction": fraction,
        "context_per_slot": context,
        "window_tokens": window,
        "prompt_budget": budget,
        "prompt_tokens": measured,
        "prompt_tokens_method": (
            "len(pack_tokenizer.encode(rendered_chat_template_prompt, parse_special=True))"),
        "prompt_plus_reply_plus_margin": measured + reply_tokens + margin,
        "reply_tokens": reply_tokens,
        "margin": margin,
        "thinking": template_kwargs.get("_mode"),
        "template_kwargs": {key: value for key, value in template_kwargs.items() if key != "_mode"},
        "messages": [{"role": "user", "content": document}],
        "user_document": document,
        "user_document_sha256": sha256_text(document),
        "rendered_prompt": prompt,
        "rendered_prompt_sha256": sha256_text(prompt),
        "needles": needles,
        "needle_depths_target": list(NEEDLE_DEPTHS),
        "needle_token_fractions": positions,
        "needle_depth_tolerance": NEEDLE_DEPTH_TOLERANCE,
        "fixture_generator_version": FIXTURE_VERSION,
    }


def template_kwargs_for(thinking):
    if thinking == "low":
        return {"reasoning_effort": "low", "_mode": "low"}
    if thinking == "off":
        return {"enable_thinking": False, "_mode": "off"}
    raise QualificationError("thinking must be low or off")


def request_kwargs_for(thinking):
    """Actual server request fields, not a llama.cpp-only `minimal` effort."""
    if thinking == "low":
        return {"reasoning_effort": "low"}
    if thinking == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    raise QualificationError("thinking must be low or off")


class ChatTemplate:
    """The pack's Jinja template rendered with the same settings as serve/frontend.py."""

    def __init__(self, source):
        try:
            import jinja2
            import jinja2.ext
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            raise QualificationError(
                "the pack chat template needs the optional 'jinja2' module") from None

        class _GenerationExtension(jinja2.ext.Extension):
            tags = {"generation"}

            def parse(self, parser):
                next(parser.stream)
                return parser.parse_statements(("name:endgeneration",), drop_needle=True)

        def raise_exception(message):
            raise QualificationError("chat template refused the request: %s" % message)

        def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols", _GenerationExtension])
        environment.filters["tojson"] = tojson
        environment.globals["raise_exception"] = raise_exception
        self.source = source
        self._template = environment.from_string(source)

    def render(self, messages, kwargs, tools=None, add_generation_prompt=True):
        options = {key: value for key, value in kwargs.items() if key != "_mode"}
        try:
            return self._template.render(messages=messages, tools=tools,
                                         add_generation_prompt=add_generation_prompt, **options)
        except Exception as exc:
            if isinstance(exc, QualificationError):
                raise
            raise QualificationError("chat template render failed") from None


def load_chat_template(path):
    try:
        source = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise QualificationError("unable to read the pack chat template") from None
    if "Reasoning effort is set to" not in source:
        raise QualificationError("pack chat template does not look like Qwen4's template")
    return ChatTemplate(source), source


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise QualificationError("unable to load the pack tokenizer module")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == "regex":
            raise QualificationError(
                "the pack tokenizer needs the optional 'regex' module; run prepare with "
                ".generated/qwen4-strata-0.1.74/control/python/bin/python3") from None
        raise QualificationError("unable to load the pack tokenizer module") from None
    except Exception:
        raise QualificationError("unable to load the pack tokenizer module") from None
    return module


def load_pack_tokenizer(tokenizer_dir, control_tools):
    """Load `tools/strata_tokenizer.Tokenizer` from the pack's exported tokenizer/."""
    directory = Path(tokenizer_dir)
    config_path = directory / "tokenizer.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        vocabulary = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        merges = (directory / "merges.txt").read_text(encoding="utf-8").split("\n")
        token_types = json.loads((directory / "token_type.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        raise QualificationError("pack tokenizer directory is incomplete") from None
    if not isinstance(config, dict) or not isinstance(vocabulary, dict) or not isinstance(token_types, list):
        raise QualificationError("pack tokenizer files have an unsupported shape")
    if config.get("pre") not in ("qwen4", "qwen35"):
        raise QualificationError("pack tokenizer is not the Qwen4 tokenizer")
    size = config.get("vocab_size")
    if type(size) is not int or size <= 0 or len(token_types) != size:
        raise QualificationError("pack tokenizer names an inconsistent vocabulary size")
    tokens = [None] * size
    for token, index in vocabulary.items():
        if type(index) is not int or not 0 <= index < size or tokens[index] is not None:
            raise QualificationError("pack vocabulary has an invalid token index")
        tokens[index] = token
    if any(token is None for token in tokens):
        raise QualificationError("pack vocabulary leaves token ids unassigned")
    module = _load_module(Path(control_tools) / "strata_tokenizer.py", "strata_tokenizer_pack")
    try:
        tokenizer = module.Tokenizer(tokens, merges, token_types, config["pre"],
                                     config.get("special_ids") or {},
                                     normalizer=config.get("normalizer"))
    except Exception:
        raise QualificationError("pack tokenizer could not be constructed") from None
    return tokenizer, {
        "directory": str(directory),
        "pre": config["pre"],
        "vocab_size": size,
        "ignore_merges": bool(config.get("ignore_merges")),
        "files_sha256": {name: sha256_file(directory / name) for name in
                         ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json",
                          "chat_template.jinja")},
    }


def verify_fixture_sources(fixture, tokenizer_dir):
    """Reject a stale fixture when its pack template/tokenizer files changed."""
    expected_template = (fixture.get("template") or {}).get("sha256")
    template_path = Path(tokenizer_dir) / "chat_template.jinja"
    try:
        actual_template = sha256_file(template_path)
    except OSError:
        raise QualificationError("fixture template is missing from the current tokenizer directory") from None
    if not expected_template or actual_template != expected_template:
        raise QualificationError("fixture chat template differs from the current pack template")
    expected = (fixture.get("tokenizer") or {}).get("files_sha256")
    if not isinstance(expected, dict) or not expected:
        raise QualificationError("fixture has no tokenizer file hashes")
    for name, digest in expected.items():
        try:
            actual = sha256_file(Path(tokenizer_dir) / name)
        except OSError:
            raise QualificationError("fixture tokenizer file is missing: %s" % name) from None
        if actual != digest:
            raise QualificationError("fixture tokenizer file differs: %s" % name)


def _validate_document(document, name):
    if not isinstance(document, dict):
        raise QualificationError("fixture document %s is missing" % name)
    for key in ("messages", "rendered_prompt", "user_document", "needles",
                "needle_token_fractions", "prompt_tokens", "window_tokens",
                "prompt_budget", "reply_tokens", "margin", "fraction", "context_per_slot"):
        if key not in document:
            raise QualificationError("fixture document %s is missing %s" % (name, key))
    if document.get("rendered_prompt_sha256") != sha256_text(document["rendered_prompt"]):
        raise QualificationError("fixture document %s prompt hash mismatch" % name)
    if document.get("user_document_sha256") != sha256_text(document["user_document"]):
        raise QualificationError("fixture document %s document hash mismatch" % name)
    if document["messages"] != [{"role": "user", "content": document["user_document"]}]:
        raise QualificationError("fixture document %s messages do not match its document" % name)
    needles = document["needles"]
    if not isinstance(needles, list) or len(needles) != 3 or len(set(needles)) != 3:
        raise QualificationError("fixture document %s needs three distinct needles" % name)
    for needle in needles:
        if not isinstance(needle, str) or document["rendered_prompt"].count(needle) != 1:
            raise QualificationError("fixture document %s needle is missing or duplicated" % name)
    if type(document["prompt_tokens"]) is not int or document["prompt_tokens"] <= 0:
        raise QualificationError("fixture document %s has no measured prompt token count" % name)
    if (document["prompt_tokens"] + document["reply_tokens"] + document["margin"]
            > document["window_tokens"]):
        raise QualificationError("fixture document %s exceeds its fraction budget" % name)
    if document["window_tokens"] != math.floor(
            document["context_per_slot"] * document["fraction"]):
        raise QualificationError("fixture document %s has an inconsistent window" % name)
    if document["prompt_budget"] != (document["window_tokens"] - document["reply_tokens"]
                                     - document["margin"]):
        raise QualificationError("fixture document %s has an inconsistent prompt budget" % name)
    fractions = document["needle_token_fractions"]
    if (not isinstance(fractions, list) or len(fractions) != 3
            or any(not _number(value) or abs(value - depth) > NEEDLE_DEPTH_TOLERANCE
                   for value, depth in zip(fractions, NEEDLE_DEPTHS))):
        raise QualificationError("fixture document %s has needles outside the depth tolerance" % name)


def validate_full_is_distinct(fixture):
    """A full phase must not prewarm soak[0]; stale aliases are rejected."""
    documents = fixture.get("documents") if isinstance(fixture, dict) else None
    documents = documents if isinstance(documents, dict) else {}
    full = documents.get("full") if isinstance(documents.get("full"), dict) else {}
    soak = documents.get("soak") if isinstance(documents.get("soak"), list) else []
    if not soak:
        raise QualificationError("fixture has no soak documents")
    full_hash = full.get("rendered_prompt_sha256")
    if any(isinstance(document, dict)
           and document.get("rendered_prompt_sha256") == full_hash for document in soak):
        raise QualificationError(
            "fixture full aliases a soak document; re-prepare with a distinct full prompt")


def read_fixture(path):
    try:
        raw = Path(path).read_bytes()
        fixture = json.loads(raw)
    except (OSError, ValueError, UnicodeError):
        raise QualificationError("unable to read the fixture") from None
    if not isinstance(fixture, dict) or fixture.get("schema") != SCHEMA \
            or fixture.get("fixture_version") != FIXTURE_VERSION:
        raise QualificationError("fixture has an unsupported schema or version")
    documents = fixture.get("documents")
    if not isinstance(documents, dict):
        raise QualificationError("fixture has no documents")
    _validate_document(documents.get("half"), "half")
    _validate_document(documents.get("full"), "full")
    soak = documents.get("soak")
    if not isinstance(soak, list) or len(soak) != TARGET_BATCH_SLOTS:
        raise QualificationError("fixture needs four soak documents")
    for index, document in enumerate(soak):
        _validate_document(document, "soak[%d]" % index)
    if len({document["rendered_prompt_sha256"] for document in soak}) != TARGET_BATCH_SLOTS:
        raise QualificationError("soak documents must be distinct")
    validate_full_is_distinct(fixture)
    return fixture


def write_json_exclusive(path, document):
    target = Path(path)
    try:
        payload = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=True)
                   + "\n").encode("utf-8")
    except (TypeError, ValueError):
        raise QualificationError("fixture is not JSON serializable") from None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        raise QualificationError("fixture already exists; choose a new --fixture path") from None
    except OSError:
        raise QualificationError("unable to write the fixture") from None


def write_json(path, document):
    """Write new evidence without replacing an earlier phase/run result."""
    target = Path(path)
    try:
        payload = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=True)
                   + "\n").encode("utf-8")
    except (TypeError, ValueError):
        raise QualificationError("evidence is not JSON serializable") from None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        raise QualificationError(
            "evidence path already exists; preserve it and choose a unique --output or --run-label") from None
    except OSError:
        raise QualificationError("unable to write evidence") from None


def prepare_fixture(args):
    tokenizer, tokenizer_info = load_pack_tokenizer(args.tokenizer, args.control_tools)
    template, template_source = load_chat_template(Path(args.tokenizer) / "chat_template.jinja")
    kwargs = template_kwargs_for(args.thinking)

    def render(messages, options):
        return template.render(messages, options)

    common = {"context": args.context_per_slot, "reply_tokens": args.reply_tokens,
              "margin": args.margin, "template_kwargs": kwargs}
    half = build_document(tokenizer, render, fraction=0.5, seed=0x51A7 + 1, label="HALF", **common)
    full = build_document(tokenizer, render, fraction=1.0, seed=0x51A7 + 2,
                          label="FULL", **common)
    soak = [build_document(tokenizer, render, fraction=args.soak_fraction,
                           seed=0x51A7 + 100 + index, label="SOAK-%d" % index, **common)
            for index in range(TARGET_BATCH_SLOTS)]
    fixture = {
        "schema": SCHEMA,
        "fixture_version": FIXTURE_VERSION,
        "generator": "qualify-qwen4-strata",
        "created_at_utc": utc_now(),
        "target": target_scope(),
        "context_per_slot": args.context_per_slot,
        "batch_slots": TARGET_BATCH_SLOTS,
        "combined_context": args.context_per_slot * TARGET_BATCH_SLOTS,
        "soak_fraction": args.soak_fraction,
        "reply_tokens": args.reply_tokens,
        "prompt_margin": args.margin,
        "thinking": args.thinking,
        "template_kwargs": {key: value for key, value in kwargs.items() if key != "_mode"},
        "template": {"path": str(Path(args.tokenizer) / "chat_template.jinja"),
                     "sha256": sha256_text(template_source)},
        "tokenizer": tokenizer_info,
        "documents": {"half": half, "full": full, "soak": soak},
        "note": ("Prompt token counts are measured by the authoritative pack tokenizer "
                 "on the frozen rendered chat-template prompt; they are never characters/4."),
    }
    _validate_fixture_budgets(fixture)
    write_json_exclusive(args.fixture, fixture)
    report = base_report("prepare", args)
    report["fixture"] = {"path": str(Path(args.fixture)), "sha256": sha256_file(args.fixture)}
    report["documents"] = {
        "half": _document_summary(fixture["documents"]["half"]),
        "full": _document_summary(fixture["documents"]["full"]),
        "soak": [_document_summary(document) for document in fixture["documents"]["soak"]],
    }
    report["gates"] = {
        "fixture_written": True,
        "half_budget": _budget_ok(fixture["documents"]["half"]),
        "full_budget": _budget_ok(fixture["documents"]["full"]),
        "soak_budgets": all(_budget_ok(document) for document in fixture["documents"]["soak"]),
        "three_needles_each": all(len(document["needles"]) == 3
                                  for document in _all_documents(fixture)),
        "needle_depths_within_tolerance": all(
            all(abs(position - depth) <= NEEDLE_DEPTH_TOLERANCE
                for position, depth in zip(document["needle_token_fractions"], NEEDLE_DEPTHS))
            for document in _all_documents(fixture)),
        "four_distinct_soak_documents": len({document["rendered_prompt_sha256"]
                                             for document in fixture["documents"]["soak"]}) == 4,
        "measured_token_counts": all(document["prompt_tokens_method"].startswith("len(pack_tokenizer")
                                      for document in _all_documents(fixture)),
    }
    finish_report(report)
    return report


def _all_documents(fixture):
    return [fixture["documents"]["half"], fixture["documents"]["full"],
            *fixture["documents"]["soak"]]


def _validate_fixture_budgets(fixture):
    for index, document in enumerate(_all_documents(fixture)):
        if not _budget_ok(document):
            raise QualificationError("fixture document %d exceeds its budget" % index)


def _budget_ok(document):
    return (document["prompt_tokens"] + document["reply_tokens"] + document["margin"]
            <= document["window_tokens"])


def _document_summary(document):
    return {
        "label": document["label"],
        "fraction": document["fraction"],
        "window_tokens": document["window_tokens"],
        "prompt_budget": document["prompt_budget"],
        "prompt_tokens": document["prompt_tokens"],
        "reply_tokens": document["reply_tokens"],
        "margin": document["margin"],
        "prompt_plus_reply_plus_margin": document["prompt_plus_reply_plus_margin"],
        "prompt_sha256": document["rendered_prompt_sha256"],
        "needles": document["needles"],
        "needle_token_fractions": document["needle_token_fractions"],
    }


def target_scope():
    return {
        "model": "Qwen4-35B-A3B",
        "engine": "Strata strata-q4-lite (0.1.75.1)",
        "batch_slots": TARGET_BATCH_SLOTS,
        "context_per_slot": TARGET_CONTEXT_PER_SLOT,
        "combined_context": TARGET_COMBINED_CONTEXT,
        "quant": "Balanced.strata + MTP spec=2",
        "loop": "OFF",
    }


def base_report(phase, args):
    return {
        "schema": SCHEMA,
        "fixture_generator_version": FIXTURE_VERSION,
        "phase": phase,
        "created_at_utc": utc_now(),
        "status": "screen",
        "qualification_claim": False,
        "status_scope": SCOPE_NOTE,
        "required_phases": list(REQUIRED_PHASES),
        "missing_qualification_gates": ["all required phases on one pinned runtime"],
        "target": target_scope(),
        "requested": {
            "base_url": safe_base_url(getattr(args, "base_url", None)),
            "model": getattr(args, "model", None),
            "run_label": getattr(args, "run_label", None),
            "thinking": getattr(args, "thinking", None),
            "expected_engine_version": getattr(args, "expected_engine_version", None),
            "expected_kv": getattr(args, "expected_kv", None),
            "expected_batch_slots": getattr(args, "expected_batch_slots", None),
            "expected_context": getattr(args, "expected_context", None),
            "expected_experts": getattr(args, "expected_experts", None),
            "expected_quant": getattr(args, "expected_quant", None),
            "expected_weight_sha256": getattr(args, "expected_weight_sha256", None),
            "screen": getattr(args, "screen", False),
            "context_per_slot": getattr(args, "context_per_slot", None),
            "soak_fraction": getattr(args, "soak_fraction", None),
            "reply_tokens": getattr(args, "reply_tokens", None),
            "margin": getattr(args, "margin", None),
        },
    }


def finish_report(report):
    gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
    passed = bool(gates) and all(value is True for value in gates.values())
    report["passed"] = passed
    report["status"] = "screen-pass" if passed else "fail"
    report["qualification_claim"] = False
    if not passed:
        report["failed_gates"] = sorted(key for key, value in gates.items() if value is not True)
    return report


def validate_retrieval_result(result, document):
    usage = result.get("usage") if isinstance(result, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    finish = result.get("finish_reason") if isinstance(result, dict) else None
    content = result.get("content") if isinstance(result, dict) else None
    prompt_count = usage.get("prompt_tokens")
    completion_count = usage.get("completion_tokens")
    truncated = finish == "length"
    completed = finish == "stop" and not truncated
    prompt_matches = type(prompt_count) is int and prompt_count == document["prompt_tokens"]
    completion_positive = type(completion_count) is int and completion_count > 0
    exact = False
    if isinstance(content, str):
        try:
            exact = validate_needles(content, document["needles"])
        except QualificationError:
            exact = False
    separated = isinstance(content, str) and "<think>" not in content and "</think>" not in content
    sane = generation_sanity(content) if isinstance(content, str) else generation_sanity("")
    gates = {
        "completed_without_truncation": completed,
        "prompt_token_count_matches": prompt_matches,
        "completion_tokens_positive": completion_positive,
        "exact_needles_match": exact,
        "reasoning_separated": separated,
        "output_sane": sane["passed"],
    }
    return {
        "gates": gates,
        "passed": all(gates.values()),
        "finish_reason": finish,
        "truncated": truncated,
        "usage": usage,
        "prompt_tokens_prepared": document["prompt_tokens"],
        "prompt_token_count_matches": prompt_matches,
        "exact_needles_match": exact,
        "reasoning_separated": separated,
        "generation_sanity": sane,
        "content": content if isinstance(content, str) else "",
        "content_sha256": sha256_text(content) if isinstance(content, str) else None,
        "reasoning_chars": len(result.get("reasoning_content") or "")
        if isinstance(result, dict) else 0,
        "first_semantic_seconds": result.get("first_semantic", 0) - result.get("start", 0)
        if isinstance(result, dict) and _number(result.get("first_semantic")) else None,
        "last_semantic_seconds": result.get("last_semantic", 0) - result.get("start", 0)
        if isinstance(result, dict) and _number(result.get("last_semantic")) else None,
        "request_wall_seconds": result.get("end", 0) - result.get("start", 0)
        if isinstance(result, dict) and _number(result.get("end")) else None,
    }


def _failed_request(error_text, start):
    validation = {
        "passed": False,
        "gates": {"request_completed": False},
        "finish_reason": None,
        "truncated": False,
        "usage": {},
        "prompt_token_count_matches": False,
        "exact_needles_match": False,
        "reasoning_separated": False,
        "generation_sanity": {"passed": False},
        "content": "",
        "content_sha256": None,
        "reasoning_chars": 0,
        "first_semantic_seconds": None,
        "last_semantic_seconds": None,
        "request_wall_seconds": time.monotonic() - start,
        "error": error_text,
    }
    result = {"start": start, "end": time.monotonic(), "first_semantic": None,
              "last_semantic": None, "usage": {}, "finish_reason": None}
    return validation, result


class DecoderWindow:
    """Pure accumulator for the first contiguous all-decoder /metrics window.

    It counts only `/metrics` `live.slots[]` entries in `state == "decoding"` with
    distinct ids and increasing integer `generated` counters. A slot that is
    merely admitted/processing (`state == "reading"`) is never decoder evidence.
    """

    slot_count = 4

    def __init__(self):
        self.first_time = self.last_time = self.previous_time = None
        self.first_counters = self.last_counters = None
        self.first_prompt_tokens = self.last_prompt_tokens = None
        self.snapshots = 0
        self.ended = False
        self.invalid_reason = None

    @staticmethod
    def _slot_id(slot):
        # /metrics live.slots uses "slot"; /slots uses "id". Accept both.
        slot_id = slot.get("id")
        return slot_id if type(slot_id) is int else slot.get("slot")

    @classmethod
    def counters(cls, slots):
        if not isinstance(slots, list):
            return {}
        found = {}
        seen = set()
        for slot in slots:
            if not isinstance(slot, dict) or slot.get("state") != "decoding":
                continue
            slot_id = cls._slot_id(slot)
            generated = slot.get("generated")
            if type(slot_id) is not int or slot_id < 0 or slot_id in seen:
                return {}
            seen.add(slot_id)
            if type(generated) is not int or generated < 1:
                continue
            found[slot_id] = generated
        return found

    @classmethod
    def prompt_tokens(cls, slots):
        if not isinstance(slots, list):
            return {}
        found = {}
        for slot in slots:
            if not isinstance(slot, dict) or slot.get("state") != "decoding":
                continue
            slot_id = cls._slot_id(slot)
            prompt = slot.get("prompt_tokens")
            if type(slot_id) is not int or type(prompt) is not int or prompt <= 0:
                return {}
            found[slot_id] = prompt
        return found if len(found) == cls.slot_count else {}

    def observe(self, timestamp, slots):
        if self.ended:
            return
        if not _number(timestamp) or (self.previous_time is not None and timestamp <= self.previous_time):
            self.invalid_reason = "nonmonotonic_snapshot_time"
            self.ended = True
            return
        self.previous_time = timestamp
        counters = self.counters(slots)
        prompt_tokens = self.prompt_tokens(slots)
        if self.first_counters is not None and counters and counters.keys() - self.first_counters.keys():
            self.invalid_reason = "slot_ids_changed"
            self.ended = True
            return
        if self.last_counters is not None and any(
                key in self.last_counters and type(value) is int and value < self.last_counters[key]
                for key, value in counters.items()):
            self.invalid_reason = "generated_counter_regressed"
            self.ended = True
            return
        eligible = (len(counters) == self.slot_count and all(type(key) is int and key >= 0
                                               and type(value) is int and value >= 1
                                               for key, value in counters.items()))
        if not eligible:
            if self.first_time is not None:
                self.ended = True
            return
        if self.first_time is None:
            self.first_time = timestamp
            self.first_counters = dict(counters)
            self.first_prompt_tokens = dict(prompt_tokens)
        self.last_time = timestamp
        self.last_counters = dict(counters)
        self.last_prompt_tokens = dict(prompt_tokens)
        self.snapshots += 1

    def report(self):
        span = self.last_time - self.first_time if self.first_time is not None else None
        per_slot = ({key: self.last_counters[key] - value
                     for key, value in self.first_counters.items()}
                    if self.first_counters is not None else None)
        delta = sum(per_slot.values()) if per_slot is not None else None
        reason = self.invalid_reason
        if reason is None:
            if span is None:
                reason = "no_four_decoded_slot_snapshot" if self.slot_count == 4 else "no_concurrent_decode"
            elif span < 1:
                reason = "window_span_below_1_second"
            elif not all(value >= 1 for value in per_slot.values()):
                # An aggregate delta can hide one stalled slot: every slot must
                # have advanced before this is concurrent decode evidence.
                reason = "a_slot_made_no_progress"
            elif delta < 32:
                reason = "observed_token_delta_below_32"
        valid = reason is None
        return {
            "first_timestamp": self.first_time,
            "last_timestamp": self.last_time,
            "timestamp_source": "time.monotonic_after_metrics_http_snapshot",
            "span_seconds": span,
            "token_delta": delta,
            "per_slot_token_deltas": per_slot,
            "snapshots": self.snapshots,
            "first_counters": self.first_counters,
            "last_counters": self.last_counters,
            "first_prompt_tokens": self.first_prompt_tokens,
            "last_prompt_tokens": self.last_prompt_tokens,
            "valid_rate": valid,
            "unavailable_reason": reason,
            "tokens_per_second": delta / span if valid else None,
            "minimum_span_seconds": 1,
            "minimum_token_delta": 32,
            "counter_source": "metrics.live.slots[].generated while state == decoding",
            "token_scope": "all_server_generated_tokens_including_reasoning_and_special_tokens",
            "prefill_excluded": True,
            "tail_excluded": True,
            "window_ended": self.ended,
        }


FourDecoderWindow = DecoderWindow


def processing_slots(slots):
    if not isinstance(slots, list):
        return 0
    seen = set()
    for slot in slots:
        if not isinstance(slot, dict) or slot.get("is_processing") is not True:
            continue
        slot_id = slot.get("id")
        if type(slot_id) is not int or slot_id < 0 or slot_id in seen:
            return 0
        seen.add(slot_id)
    return len(seen)


def calculator_call(message):
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list) or len(calls) != 1:
        raise QualificationError("expected exactly one calculator tool call")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        raise QualificationError("calculator tool call has invalid structure")
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") != "calculator":
        raise QualificationError("calculator function name mismatch")
    arguments = parse_json_text(function.get("arguments"))
    if (not isinstance(arguments, dict) or set(arguments) != {"a", "b"}
            or any(type(arguments[key]) is not int for key in ("a", "b"))
            or sorted(arguments.values()) != [19, 23]):
        raise QualificationError("calculator arguments mismatch")
    if not isinstance(call.get("id"), str) or not call["id"]:
        raise QualificationError("calculator tool call has no id")
    return call, arguments["a"] + arguments["b"]


def tool_roundtrip_gate(message, code):
    content = message.get("content") if isinstance(message, dict) else None
    if message.get("tool_calls"):
        raise QualificationError("final tool reply must not request another tool")
    value = parse_json_text(content)
    if not isinstance(value, dict) or value.get("result") != 42 or value.get("code") != code:
        raise QualificationError("tool result roundtrip did not return the tool's exact code")
    return {"result": value["result"], "code_matches": True}


def _chat_payload(model, messages, max_tokens, thinking, stream, tools=None, tool_choice=None):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "temperature": 0, "stream": stream}
    if stream:
        payload["stream_options"] = {"include_usage": True}
    payload.update(request_kwargs_for(thinking))
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    return payload


def reasoning_smoke_gate(thinking, reasoning_content, content):
    """Low effort must show nonempty separated reasoning; off is labelled, not required."""
    present = isinstance(reasoning_content, str) and bool(reasoning_content.strip())
    separated = isinstance(content, str) and "<think>" not in content and "</think>" not in content
    try:
        content_ok = parse_json_text(content) == {"result": 42}
    except QualificationError:
        content_ok = False
    applied = thinking == "low"
    return {
        "applied": applied,
        "reasoning_present": present,
        "content_ok": content_ok,
        "separated": separated,
        "passed": content_ok and separated and (present if applied else True),
    }


def run_smoke(client, args, model):
    info = client.model_info(args.model)
    model = info["id"]
    context = _model_context(info)
    common = dict(model=model, thinking=args.thinking, stream=False)
    chat = client.chat_json(_chat_payload(
        messages=[{"role": "user", "content": 'Return only this JSON object: {"status":"ok","answer":42}'}],
        max_tokens=args.smoke_tokens, **common), timeout=args.timeout)
    chat_42 = False
    try:
        chat_42 = parse_json_text(chat["message"].get("content")) == {"status": "ok", "answer": 42}
    except QualificationError:
        chat_42 = False

    reasoning_response = client.chat_json(_chat_payload(
        messages=[{"role": "user", "content":
                   'Compute 19 + 23. Think briefly if useful, then return only JSON {"result":42}.'}],
        max_tokens=args.smoke_tokens, **common), timeout=args.timeout)
    reasoning = reasoning_smoke_gate(
        args.thinking,
        reasoning_response["message"].get("reasoning_content"),
        reasoning_response["message"].get("content"))

    code = secrets.token_hex(16)
    value = None
    first_finish = second_finish = None
    roundtrip = {"result": None, "code_matches": False}
    tool_ok = False
    try:
        first = client.chat_json(_chat_payload(
            messages=[{"role": "user", "content": (
                "Use the calculator to add 19 and 23. After the tool reply, return ONLY JSON "
                '{"result":42,"code":"<the exact code the tool returned>"} using that tool result.')}],
            max_tokens=args.smoke_tokens, tools=TOOLS, tool_choice="required", **common),
            timeout=args.timeout)
        first_finish = first["finish_reason"]
        call, value = calculator_call(first["message"])
        assistant = {"role": "assistant", "content": first["message"].get("content") or "",
                     "tool_calls": [{"id": call["id"], "type": "function",
                                     "function": {"name": "calculator",
                                                  "arguments": call["function"]["arguments"]}}]}
        if isinstance(first["message"].get("reasoning_content"), str):
            assistant["reasoning_content"] = first["message"]["reasoning_content"]
        tool_reply = json.dumps({"result": value, "code": code}, separators=(",", ":"))
        messages = [{"role": "user", "content": (
            "Use the calculator to add 19 and 23. After the tool reply, return ONLY JSON "
            '{"result":42,"code":"<the exact code the tool returned>"} using that tool result.')},
            assistant, {"role": "tool", "tool_call_id": call["id"], "content": tool_reply}]
        second = client.chat_json(_chat_payload(
            messages=messages, max_tokens=args.smoke_tokens, tools=TOOLS,
            tool_choice="none", **common), timeout=args.timeout)
        second_finish = second["finish_reason"]
        roundtrip = tool_roundtrip_gate(second["message"], code)
        tool_ok = True
    except QualificationError as exc:
        roundtrip = {"result": None, "code_matches": False, "error": str(exc)}
    gates = {
        "models_and_auth": bool(info.get("id")),
        "chat_42": chat_42,
        "chat_finished": chat["finish_reason"] == "stop",
        "reasoning_separated": reasoning["separated"] and reasoning["content_ok"],
        "reasoning_present_when_thinking_low": reasoning["passed"],
        "reasoning_finished": reasoning_response["finish_reason"] == "stop",
        "calculator_tool_roundtrip": tool_ok,
        "tool_call_finished": first_finish in ("tool_calls", "stop"),
        "tool_result_finished": second_finish == "stop",
    }
    return {
        "model": model,
        "context": context,
        "gates": gates,
        "chat_42_usage": chat["usage"],
        "reasoning_observed": reasoning["reasoning_present"],
        "reasoning_gate": reasoning,
        "reasoning_usage": reasoning_response["usage"],
        "tool_call_arguments": {"a": 19, "b": 23},
        "tool_result": {"result": value, "code": code},
        "tool_roundtrip": roundtrip,
        "tool_protocol": "OpenAI tools rendered by the Qwen chat template; server parses Qwen3-coder XML",
        "requests": 4,
    }


DSH_FILLER_LINE = "archive entry: capacity and token budget verification record.\n"
DSH_SUFFIX = "Reply with ONLY OK."


def _dsh_count_tokens(client, model, content, timeout):
    status, body = client.post_status(
        client.count_tokens_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "thinking": {"type": "disabled"},
        },
        timeout=timeout,
    )
    if status != 200 or not isinstance(body, dict):
        raise QualificationError("count_tokens failed with status %s" % status)
    tokens = body.get("input_tokens")
    if type(tokens) is not int or tokens <= 0:
        raise QualificationError("count_tokens did not return positive integer input_tokens")
    return tokens


def _dsh_calibrate_lines(measure_fn, c_base, per_line, lo_tok, hi_tok):
    mid_tok = (lo_tok + hi_tok) // 2
    guess = max(1, round((mid_tok - c_base) / per_line))
    count = measure_fn(guess)
    if lo_tok <= count <= hi_tok:
        return guess, count
    if count < lo_tok:
        low_k = guess
        high_k = max(low_k + 1, round((hi_tok - c_base) / per_line * 1.15) + 1)
        for _ in range(8):
            high_c = measure_fn(high_k)
            if lo_tok <= high_c <= hi_tok:
                return high_k, high_c
            if high_c > hi_tok:
                break
            low_k = high_k
            high_k = high_k * 2
        else:
            raise QualificationError("unable to bracket upper token bound")
    else:
        high_k = guess
        low_k = 0
        for _ in range(4):
            trial_k = max(0, round((lo_tok - c_base) / per_line * 0.85))
            if trial_k >= high_k:
                break
            trial_c = measure_fn(trial_k)
            if lo_tok <= trial_c <= hi_tok:
                return trial_k, trial_c
            if trial_c < lo_tok:
                low_k = trial_k
                break
            high_k = trial_k
    for _ in range(20):
        if low_k > high_k:
            break
        mid_k = (low_k + high_k) // 2
        mid_c = measure_fn(mid_k)
        if lo_tok <= mid_c <= hi_tok:
            return mid_k, mid_c
        if mid_c < lo_tok:
            low_k = mid_k + 1
        else:
            high_k = mid_k - 1
    raise QualificationError("unable to calibrate prompt within [%d, %d]" % (lo_tok, hi_tok))


def run_dsh_budget(client, args, model):
    info = client.model_info(model)
    model_id = info["id"]
    context = args.context_per_slot
    limit = info.get("limit") if isinstance(info.get("limit"), dict) else {}
    model_card_ok = (
        info.get("max_model_len") == context
        and info.get("context_length") == context
        and limit.get("context") == context
    )

    cache = {}

    def prompt_for(lines):
        return (DSH_FILLER_LINE * lines) + DSH_SUFFIX

    def measure(lines):
        if lines not in cache:
            cache[lines] = _dsh_count_tokens(client, model_id, prompt_for(lines), args.timeout)
        return cache[lines]

    oversized_ok = False
    near_full_ok = False
    over_window_ok = False
    calibration_error = None
    calibration_summary = {}
    oversized_obs = {}
    near_full_obs = {}
    over_obs = {}

    try:
        c_base = measure(0)
        c_unit = measure(100)
        per_line = (c_unit - c_base) / 100.0
        if per_line <= 0:
            raise QualificationError("filler lines did not increase token count")
        if 1000 <= c_unit <= 2000:
            mod_lines, mod_tokens = 100, c_unit
        else:
            mod_lines, mod_tokens = _dsh_calibrate_lines(measure, c_base, per_line, 1000, 2000)
        near_lines, near_tokens = _dsh_calibrate_lines(
            measure, c_base, per_line, context - 400, context - 150)
        over_lines, over_tokens = _dsh_calibrate_lines(
            measure, c_base, per_line, context + 512, context + 4096)
        calibration_summary = {
            "count_tokens_calls": len(cache),
            "base_tokens": c_base,
            "moderate_lines": mod_lines,
            "moderate_tokens": mod_tokens,
            "near_full_lines": near_lines,
            "near_full_tokens": near_tokens,
            "over_window_lines": over_lines,
            "over_window_tokens": over_tokens,
        }

        status_2, body_2 = client.post_status(
            client.chat_url,
            _chat_payload(model=model_id, messages=[{"role": "user", "content": prompt_for(mod_lines)}],
                          max_tokens=300000, thinking="off", stream=False),
            timeout=args.timeout,
        )
        choices_2 = body_2.get("choices") if isinstance(body_2, dict) else None
        choice_2 = choices_2[0] if isinstance(choices_2, list) and choices_2 and isinstance(choices_2[0], dict) else {}
        message_2 = choice_2.get("message") if isinstance(choice_2.get("message"), dict) else {}
        content_2 = message_2.get("content")
        finish_2 = choice_2.get("finish_reason")
        oversized_ok = (
            status_2 == 200
            and finish_2 == "stop"
            and isinstance(content_2, str)
            and bool(content_2.strip())
        )
        oversized_obs = {
            "status": status_2,
            "finish_reason": finish_2,
            "non_empty_content": isinstance(content_2, str) and bool(content_2.strip()),
        }

        status_a, body_a = client.post_status(
            client.chat_url,
            _chat_payload(model=model_id, messages=[{"role": "user", "content": prompt_for(near_lines)}],
                          max_tokens=16384, thinking="off", stream=False),
            timeout=args.timeout,
        )
        err_a = body_a.get("error") if isinstance(body_a, dict) else None
        near_full_ok = status_a == 400 and isinstance(err_a, dict)
        near_full_obs = {
            "status": status_a,
            "has_error_dict": isinstance(err_a, dict),
            "prompt_tokens": near_tokens,
        }

        status_b, body_b = client.post_status(
            client.chat_url,
            _chat_payload(model=model_id, messages=[{"role": "user", "content": prompt_for(over_lines)}],
                          max_tokens=256, thinking="off", stream=False),
            timeout=args.timeout,
        )
        err_b = body_b.get("error") if isinstance(body_b, dict) else None
        over_window_ok = status_b == 400 and isinstance(err_b, dict)
        over_obs = {
            "status": status_b,
            "has_error_dict": isinstance(err_b, dict),
            "prompt_tokens": over_tokens,
        }
    except QualificationError as exc:
        calibration_error = str(exc)

    count_status, count_body = client.post_status(
        client.count_tokens_url,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say OK."}],
            "thinking": {"type": "disabled"},
        },
        timeout=args.timeout,
    )
    input_tokens = count_body.get("input_tokens") if isinstance(count_body, dict) else None
    count_ok = count_status == 200 and type(input_tokens) is int and input_tokens > 0

    msg_status, msg_body = client.post_status(
        client.messages_url,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 300000,
            "thinking": {"type": "disabled"},
        },
        timeout=args.timeout,
    )
    msg_content = msg_body.get("content") if isinstance(msg_body, dict) else None
    msg_ok = (
        msg_status == 200
        and isinstance(msg_content, list)
        and len(msg_content) >= 1
        and any(isinstance(block, dict) and block.get("type") == "text"
                and isinstance(block.get("text"), str) and bool(block["text"].strip())
                for block in msg_content)
    )
    anthropic_ok = count_ok and msg_ok
    anthropic_obs = {
        "count_tokens_status": count_status,
        "input_tokens": input_tokens,
        "messages_status": msg_status,
        "has_text_block": msg_ok,
    }

    gates = {
        "model_card_advertises_target_context": model_card_ok,
        "oversized_max_tokens_shortened": oversized_ok,
        "near_full_prompt_rejected_400": near_full_ok,
        "over_window_prompt_rejected_400": over_window_ok,
        "anthropic_count_and_messages_ok": anthropic_ok,
    }
    report = {
        "model": model_id,
        "context": context,
        "gates": gates,
        "model_card": {
            "max_model_len": info.get("max_model_len"),
            "context_length": info.get("context_length"),
            "limit_context": limit.get("context"),
        },
        "calibration": calibration_summary,
        "oversized_max_tokens_check": oversized_obs,
        "near_full_prompt_check": near_full_obs,
        "over_window_prompt_check": over_obs,
        "anthropic_check": anthropic_obs,
    }
    if calibration_error is not None:
        report["calibration_error"] = calibration_error
    return report


def _model_context(info):
    for value in (info.get("max_model_len"), info.get("context_length"),
                  (info.get("limit") or {}).get("context") if isinstance(info.get("limit"), dict) else None,
                  (info.get("meta") or {}).get("n_ctx") if isinstance(info.get("meta"), dict) else None):
        if type(value) is int and value > 0:
            return value
    return None


def _server_snapshot(client, model_requested):
    snapshot = {"models": None, "status": None, "slots": None, "metrics": None,
                "engine": None, "errors": {}}
    try:
        info = client.model_info(model_requested)
        snapshot["models"] = {"id": info.get("id"), "context": _model_context(info)}
    except QualificationError as exc:
        snapshot["errors"]["models"] = str(exc)
    try:
        snapshot["status"] = client.status()
    except QualificationError as exc:
        snapshot["errors"]["status"] = str(exc)
    try:
        snapshot["slots"] = client.slots()
    except QualificationError as exc:
        snapshot["errors"]["slots"] = str(exc)
    try:
        metrics = client.metrics(timeout=min(client.timeout, 10))
        live = metrics.get("live") if isinstance(metrics.get("live"), dict) else {}
        engine = metrics.get("engine") if isinstance(metrics.get("engine"), dict) else None
        snapshot["engine"] = engine
        snapshot["metrics"] = {
            "parallel": live.get("parallel"),
            "slots": live.get("slots") if isinstance(live.get("slots"), list) else None,
        }
    except QualificationError as exc:
        snapshot["errors"]["metrics"] = str(exc)
    return snapshot


def expected_runtime(args):
    return {"engine_version": args.expected_engine_version, "kv": args.expected_kv,
            "batch_slots": args.expected_batch_slots, "context": args.expected_context,
            "experts": args.expected_experts}


def _server_gates(snapshot, require_four, expected=None):
    status = snapshot.get("status") if isinstance(snapshot.get("status"), dict) else {}
    concurrency = status.get("concurrency") if isinstance(status.get("concurrency"), dict) else {}
    serving = concurrency.get("serving")
    slots = snapshot.get("slots")
    slot_count = len(slots) if isinstance(slots, list) else None
    models = snapshot.get("models") if isinstance(snapshot.get("models"), dict) else {}
    context = models.get("context")
    metrics = snapshot.get("metrics") if isinstance(snapshot.get("metrics"), dict) else {}
    parallel = metrics.get("parallel")
    engine = snapshot.get("engine") if isinstance(snapshot.get("engine"), dict) else {}
    version = str(engine.get("version") or engine.get("engine") or "").lstrip("v")
    expected = expected or {}
    gates = {"server_context_at_least_target": type(context) is int
             and context >= TARGET_CONTEXT_PER_SLOT}
    if expected:
        gates["engine_info_reported"] = bool(engine)
        gates["engine_version_matches"] = bool(expected.get("engine_version")) and (
            version == str(expected["engine_version"]).lstrip("v"))
        if expected.get("kv"):
            gates["engine_kv_matches"] = engine.get("kv") == expected["kv"]
        gates["engine_batch_slots_matches"] = bool(expected.get("batch_slots")) and (
            engine.get("batch_slots") == expected["batch_slots"])
        gates["engine_context_matches"] = bool(expected.get("context")) and (
            (engine.get("context") if "context" in engine else engine.get("max_context"))
            == expected["context"])
        if type(engine.get("vram_experts")) is int and type(engine.get("host_experts")) is int:
            total_experts = engine["vram_experts"] + engine["host_experts"]
            resident_positive = engine["vram_experts"] > 0
        else:
            total_experts = engine.get("experts")
            resident_positive = (
                type(engine.get("expert_slots")) is int and engine["expert_slots"] > 0)
        gates["engine_experts_matches"] = bool(expected.get("experts")) and (
            total_experts == expected["experts"])
        gates["engine_expert_slots_positive"] = resident_positive
    if require_four:
        gates["server_reports_four_serving_slots"] = serving == TARGET_BATCH_SLOTS
        gates["slots_endpoint_lists_four"] = slot_count == TARGET_BATCH_SLOTS
        gates["metrics_reports_parallel"] = parallel == TARGET_BATCH_SLOTS
        gates["slots_advertise_at_least_target"] = bool(
            isinstance(slots, list) and slots
            and all(type(slot.get("n_ctx")) is int and slot["n_ctx"] >= TARGET_CONTEXT_PER_SLOT
                    for slot in slots))
    return gates


def run_document_phase(client, args, fixture, phase, model):
    document = fixture["documents"][phase]
    payload = _chat_payload(model=model, messages=document["messages"],
                            max_tokens=document["reply_tokens"], thinking=args.thinking,
                            stream=True)
    start = time.monotonic()
    try:
        result = client.stream_chat(payload, timeout=args.timeout)
        validation = validate_retrieval_result(result, document)
    except QualificationError as exc:
        validation, result = _failed_request(str(exc), start)
    server = _server_snapshot(client, model)
    gates = dict(validation["gates"])
    gates["budget_ok"] = _budget_ok(document)
    gates["server_lists_model"] = bool(server["models"] and server["models"].get("id"))
    gates.update(_server_gates(server, require_four=False, expected=expected_runtime(args)))
    return {
        "document": _document_summary(document),
        "server": server,
        "gates": gates,
        "validation": validation,
        "prompt_matches_prepared": validation["prompt_token_count_matches"],
        "exact_needles_match": validation["exact_needles_match"],
        "truncated": validation["truncated"],
        "usage": validation["usage"],
    }


class _MetricsMonitor(threading.Thread):
    def __init__(self, client, stop_event, in_flight_box, lock, interval):
        super().__init__(daemon=True)
        self.client = client
        self.stop_event = stop_event
        self.in_flight_box = in_flight_box
        self.lock = lock
        self.interval = interval
        self.window = FourDecoderWindow()
        self.max_processing = 0
        self.max_decoding = 0
        self.polls = 0
        self.errors = 0
        self.last_slots = []

    def run(self):
        while not self.stop_event.is_set():
            with self.lock:
                all_in_flight = self.in_flight_box["in_flight"] == 4
            try:
                metrics = self.client.metrics(timeout=min(self.client.timeout, 5))
                live = metrics.get("live") if isinstance(metrics.get("live"), dict) else {}
                slots = live.get("slots") if isinstance(live.get("slots"), list) else []
                timestamp = time.monotonic()
                self.last_slots = slots
                self.polls += 1
                if all_in_flight:
                    processing = sum(1 for slot in slots if isinstance(slot, dict)
                                     and slot.get("state") != "idle")
                    decoding = sum(1 for slot in slots if isinstance(slot, dict)
                                   and slot.get("state") == "decoding")
                    self.max_processing = max(self.max_processing, processing)
                    self.max_decoding = max(self.max_decoding, decoding)
                    self.window.observe(timestamp, slots)
                else:
                    self.window.observe(timestamp, [])
            except Exception:
                self.errors += 1
                self.window.observe(time.monotonic(), [])
            self.stop_event.wait(self.interval)

    def report(self):
        return {
            "polls": self.polls,
            "errors": self.errors,
            "max_processing_slots_while_all_in_flight": self.max_processing,
            "max_decoding_slots_while_all_in_flight": self.max_decoding,
            "four_decode_window": self.window.report(),
            "last_slots": self.last_slots,
            "slot_counter_source": "metrics.live.slots[].state and generated",
        }


def normalize_slot_prompt_tokens(observed, expected):
    """Match /metrics slot prompt_tokens to prepared counts, with one BGEN bootstrap.

    Control generate_batched() sets `prompt = list(ids) + out` when a solo leg is
    promoted into a batch slot (server.py:2444), then records
    `prompt_tokens = len(prompt)` on that slot (server.py:2520-2521). E06 observed
    a single-token bootstrap, but Control only proves that `out` is included, not
    that len(out) is always one. This gate therefore conservatively accepts only
    the observed +1 case; it is not a global engine guarantee and not a tolerance:
    either all four match exactly, or exactly one slot is one higher and all four
    match after subtracting that one observed token. Two adjustments, +2, or any
    other value fail.
    """
    if (not isinstance(observed, dict) or not observed or len(expected) != 4
            or any(type(value) is not int for value in observed.values())):
        return {"matched": False, "reason": "missing_slot_prompt_tokens",
                "normalized": {}, "bootstrap_adjustments": []}
    expected_sorted = sorted(expected)
    if sorted(observed.values()) == expected_sorted:
        return {"matched": True, "reason": None, "normalized": dict(observed),
                "bootstrap_adjustments": [],
                "mapping_mode": "exact"}
    for slot, value in observed.items():
        if type(value) is not int:
            continue
        trial = dict(observed)
        trial[slot] = value - OBSERVED_SINGLE_BOOTSTRAP_TOKENS
        if sorted(trial.values()) == expected_sorted:
            return {"matched": True, "reason": None, "normalized": trial,
                    "bootstrap_adjustments": [{
                        "slot": slot, "observed": value, "normalized": trial[slot],
                        "tokens": OBSERVED_SINGLE_BOOTSTRAP_TOKENS,
                        "source": ("generate_batched prompt = list(ids) + out; "
                                   "E06 observed len(out) == 1"),
                    }],
                    "mapping_mode": "single_bgen_first_sample_bootstrap"}
    return {"matched": False,
            "reason": "slot_prompt_tokens_do_not_match_prepared_or_one_bgen_bootstrap",
            "normalized": {}, "bootstrap_adjustments": []}


def prompt_reuse_evidence(results, validations):
    """Engine RESUME reuse for PASSING requests only; cold is measured, not round order."""
    cached = [item.get("usage", {}).get("cached_tokens") for item in results]
    near_full = (len(cached) == 4 and all(
        validation.get("passed") is True
        and type(value) is int and value > 0
        and type(result.get("usage", {}).get("prompt_tokens")) is int
        and 0 <= result["usage"]["prompt_tokens"] - value <= 64
        for result, value, validation in zip(results, cached, validations)))
    measured_cold = (len(cached) == 4 and all(type(value) is int and value == 0
                                              for value in cached))
    return {
        "cached_prompt_tokens": sum(value for value in cached if type(value) is int),
        "all_four_near_full_prompt_reuse": near_full,
        "cold": measured_cold,
        "cold_definition": "all four PASS requests reported cached_tokens == 0",
        "cached_tokens_source": "usage.prompt_tokens_details.cached_tokens (engine RESUME)",
        "cached_values": cached,
    }


def _concurrent_round(client, args, documents, round_index, model):
    barrier = threading.Barrier(4)
    stop_event = threading.Event()
    lock = threading.Lock()
    in_flight = 0
    box = {"in_flight": 0}
    monitor = _MetricsMonitor(client, stop_event, box, lock, args.poll_interval)

    def worker(document):
        nonlocal in_flight
        barrier.wait(timeout=min(args.timeout, 60))
        with lock:
            in_flight += 1
            box["in_flight"] = in_flight
        start = time.monotonic()
        try:
            payload = _chat_payload(model=model, messages=document["messages"],
                                    max_tokens=document["reply_tokens"],
                                    thinking=args.thinking, stream=True)
            result = client.stream_chat(payload, timeout=args.timeout)
            return validate_retrieval_result(result, document), result
        except QualificationError as exc:
            return _failed_request(str(exc), start)
        finally:
            with lock:
                in_flight -= 1
                box["in_flight"] = in_flight

    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, document) for document in documents]
            outputs = [future.result() for future in futures]
    finally:
        stop_event.set()
        monitor.join()
    validations = [item[0] for item in outputs]
    results = [item[1] for item in outputs]
    starts = [item["start"] for item in results]
    ends = [item["end"] for item in results]
    firsts = [item["first_semantic"] for item in results]
    lasts = [item["last_semantic"] for item in results]
    wall = max(ends) - min(starts)
    overlap = max(0, min(ends) - max(starts))
    semantic_overlap = (max(0, min(lasts) - max(firsts))
                        if all(_number(value) for value in firsts + lasts) else None)
    completion = [item["usage"].get("completion_tokens") for item in results]
    total = sum(completion) if all(type(value) is int for value in completion) else None
    reuse = prompt_reuse_evidence(results, validations)
    monitor_report = monitor.report()
    window = monitor_report["four_decode_window"]
    last_prompts = window.get("last_prompt_tokens") if isinstance(
        window.get("last_prompt_tokens"), dict) else {}
    observed_prompts = sorted(last_prompts.values())
    expected_prompts = sorted(document["prompt_tokens"] for document in documents)
    mapping = normalize_slot_prompt_tokens(last_prompts, expected_prompts)
    slots_match = mapping["matched"]
    request_gates = [item["passed"] for item in validations]
    return {
        "round_index": round_index,
        "cold": reuse["cold"],
        "requests": [{
            "document_label": document["label"],
            "document_sha256": document["rendered_prompt_sha256"],
            "passed": validation["passed"],
            "validation": validation,
            "usage": result["usage"],
            "finish_reason": result["finish_reason"],
            "request_wall_seconds": result["end"] - result["start"],
        } for document, validation, result in zip(documents, validations, results)],
        "requests_passed": all(request_gates),
        "batch_wall_seconds": wall,
        "request_wall_overlap_seconds": overlap,
        "semantic_overlap_seconds": semantic_overlap,
        "total_completion_tokens": total,
        "aggregate_completion_tokens_per_wall_second": total / wall if total is not None and wall > 0 else None,
        "aggregate_scope": ("sum of server usage.completion_tokens / batch wall; includes prefill, "
                            "queueing and straggler tails, not active-window throughput"),
        "cached_prompt_tokens": reuse["cached_prompt_tokens"],
        "cached_tokens_source": reuse["cached_tokens_source"],
        "cached_values": reuse["cached_values"],
        "cold_definition": reuse["cold_definition"],
        "all_four_near_full_prompt_reuse": reuse["all_four_near_full_prompt_reuse"],
        "concurrency": monitor_report,
        "observed_slot_prompt_tokens": observed_prompts,
        "expected_prompt_tokens": expected_prompts,
        "normalized_slot_prompt_tokens": mapping["normalized"],
        "bgen_bootstrap_adjustments": mapping["bootstrap_adjustments"],
        "slot_prompt_mapping_mode": mapping.get("mapping_mode"),
        "slot_prompt_mapping_reason": mapping.get("reason"),
        "slots_match_soak_documents": slots_match,
        "four_decoders_observed": window["valid_rate"],
    }


def run_soak(client, args, fixture, model):
    documents = fixture["documents"]["soak"]
    if len({document["rendered_prompt_sha256"] for document in documents}) != 4:
        raise QualificationError("soak documents are not four distinct prompts")
    server = _server_snapshot(client, model)
    server_gates = _server_gates(server, require_four=True, expected=expected_runtime(args))
    rounds = []
    warm_target = args.warm_rounds
    total_rounds = 1 + warm_target
    for index in range(total_rounds):
        item = _concurrent_round(client, args, documents, index, model)
        rounds.append(item)
        if args.progress:
            print("Round %d/%d: %s; four-decoder window=%s; wall=%.1fs" % (
                index + 1, total_rounds, "PASS" if item["requests_passed"] else "FAIL",
                item["concurrency"]["four_decode_window"]["valid_rate"],
                item["batch_wall_seconds"]), flush=True)
        if not item["requests_passed"]:
            break
    # The first round is cold-or-transitional and never counted as warm.
    warm = rounds[1:]
    reuse_rounds = [item for item in warm if item["all_four_near_full_prompt_reuse"]]
    four_rounds = [item for item in rounds if item["four_decoders_observed"]]
    warm_four_rounds = [item for item in warm if item["four_decoders_observed"]]
    request_gates = all(item["requests_passed"] for item in rounds)
    gates = dict(server_gates)
    gates.update({
        "four_distinct_soak_documents": True,
        "all_round_requests_passed": request_gates,
        "all_prompt_token_counts_exact": all(
            request["validation"]["prompt_token_count_matches"]
            for item in rounds for request in item["requests"]),
        "all_needles_exact": all(request["validation"]["exact_needles_match"]
                                 for item in rounds for request in item["requests"]),
        "no_truncation": all(not request["validation"]["truncated"]
                             for item in rounds for request in item["requests"]),
        "four_decoders_observed": bool(warm_four_rounds) if not args.screen else bool(four_rounds),
    })
    warm_required = not args.screen
    if warm_required:
        gates.update({
            "warm_round_target_is_six_or_more": warm_target >= 6,
            "warm_rounds_completed_equals_target": len(warm) == warm_target,
            "all_warm_rounds_near_full_prompt_reuse": bool(warm) and all(
                item["all_four_near_full_prompt_reuse"] for item in warm),
            "all_warm_rounds_four_decoders_observed": bool(warm) and all(
                item["four_decoders_observed"] for item in warm),
            "all_warm_rounds_slots_match_soak_documents": bool(warm) and all(
                item["slots_match_soak_documents"] for item in warm),
        })
    soak_complete = warm_required and all(value is True for value in gates.values())
    observations = {
        "rounds_requested": total_rounds,
        "rounds_completed": len(rounds),
        "warm_round_target": warm_target,
        "warm_rounds_completed": len(warm),
        "warm_rounds_with_all_four_near_full_prompt_reuse": len(reuse_rounds),
        "warm_rounds_with_four_decoder_windows": len(warm_four_rounds),
        "transitional_round": bool(rounds) and not rounds[0]["cold"],
        "transitional_cached_values": (rounds[0].get("cached_values")
                                       if rounds and not rounds[0]["cold"] else None),
        "warm_required": warm_required,
        "screen_mode": bool(args.screen),
        "soak_complete": soak_complete,
        "warm_reuse_note": ("Required for a default soak; reuse is measured from "
                            "usage.prompt_tokens_details.cached_tokens (engine RESUME), "
                            "not a server conversation-cache hit. --screen relaxes only the "
                            "warm-soak gates and is never a qualification."),
        "four_decoder_rounds": len(four_rounds),
        "stopped_on_failed_round": bool(rounds) and not rounds[-1]["requests_passed"],
        "admission_is_not_decoder_evidence": True,
    }
    return {"server": server, "gates": gates, "rounds": rounds,
            "observations": observations, "soak_complete": soak_complete}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=REQUIRED_PHASES)
    parser.add_argument("--base-url",
                        help="required for network phases; no baseline default is assumed")
    parser.add_argument("--model", help="model id; default: discover from /v1/models")
    parser.add_argument("--fixture", default=DEFAULT_FIXTURE)
    parser.add_argument("--output", default=None,
                        help="evidence JSON path (default: <generated>/<phase>-<run-label>.json)")
    parser.add_argument("--run-label",
                        help="unique evidence label; default: UTC timestamp")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                        help="pack tokenizer directory (for prepare)")
    parser.add_argument("--control-tools", default=DEFAULT_CONTROL_TOOLS,
                        help="directory containing tools/strata_tokenizer.py")
    parser.add_argument("--context-per-slot", type=int, default=TARGET_CONTEXT_PER_SLOT)
    parser.add_argument("--soak-fraction", type=float, default=1.0,
                        help="context fraction for soak documents in (0, 1]")
    parser.add_argument("--reply-tokens", type=int, default=REPLY_TOKENS,
                        help="reply budget; 1024 is practical for thinking-heavy runs")
    parser.add_argument("--margin", type=int, default=PROMPT_MARGIN)
    parser.add_argument("--thinking", choices=THINKING_MODES, default="low")
    parser.add_argument("--timeout", type=float, default=3600,
                        help="per-request timeout in seconds (maximum 21600)")
    parser.add_argument("--warm-rounds", type=int, default=6,
                        help="reused warm rounds after the cold round (6 desirable)")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--smoke-tokens", type=int, default=512)
    parser.add_argument("--expected-engine-version", default="strata-q4-lite-serve-0",
                        help="engine INFO version the soak must report")
    parser.add_argument("--expected-kv", default=None,
                        help="engine INFO KV format the soak must report (optional)")
    parser.add_argument("--expected-batch-slots", type=int, default=TARGET_BATCH_SLOTS,
                        help="engine INFO batch slots the soak must report")
    parser.add_argument("--expected-context", type=int, default=TARGET_CONTEXT_PER_SLOT,
                        help="engine INFO context the soak must report")
    parser.add_argument("--expected-experts", type=int, default=10240,
                        help="engine INFO experts the soak must report")
    parser.add_argument("--expected-quant", default=None,
                        help="recorded expected weight quant (weights verified by the root controller)")
    parser.add_argument("--expected-weight-sha256", default=None,
                        help="recorded expected weight SHA-256 (weights verified by the root controller)")
    parser.add_argument("--screen", action="store_true",
                        help="allow a shorter soak screen; it is never a qualification")
    parser.add_argument("--progress", action="store_true", help="print credential-free milestones")
    args = parser.parse_args(argv)
    if args.context_per_slot <= 0 or args.reply_tokens <= 0 or args.margin < 0:
        parser.error("context-per-slot/reply-tokens must be positive; margin must be non-negative")
    if not (math.isfinite(args.soak_fraction) and 0 < args.soak_fraction <= 1):
        parser.error("soak-fraction must be in (0, 1]")
    if not 0 < args.timeout <= 21600:
        parser.error("timeout must be in (0, 21600]")
    if args.warm_rounds < 0:
        parser.error("warm-rounds must be non-negative")
    if args.screen and args.phase != "soak":
        parser.error("--screen is only meaningful for the soak phase")
    if args.phase == "soak" and not args.screen and args.warm_rounds < 6:
        parser.error("soak requires at least 6 warm rounds; use --screen for a shorter screen")
    if args.expected_batch_slots <= 0 or args.expected_context <= 0 or args.expected_experts <= 0:
        parser.error("expected batch/context/experts must be positive")
    if not 0.05 <= args.poll_interval <= 10:
        parser.error("poll-interval must be in [0.05, 10]")
    if args.smoke_tokens <= 0:
        parser.error("smoke-tokens must be positive")
    if args.run_label is not None and not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", args.run_label):
        parser.error("run-label must be 1-64 characters from A-Z, a-z, 0-9, dot, underscore or dash")
    if not args.output:
        label = args.run_label or default_run_label()
        args.output = str(Path(DEFAULT_EVIDENCE) / (args.phase + "-" + label + ".json"))
    return args


def run(args):
    if args.phase == "prepare":
        return prepare_fixture(args)
    fixture = None
    if args.phase not in ("smoke", "dsh"):
        if not args.fixture:
            raise QualificationError("a fixture is required for this phase")
        fixture = read_fixture(args.fixture)
        verify_fixture_sources(fixture, args.tokenizer)
        if fixture.get("thinking") != args.thinking:
            raise QualificationError("requested thinking mode differs from the frozen fixture")
        if fixture.get("context_per_slot") != args.context_per_slot:
            raise QualificationError("requested context differs from the frozen fixture")
        if fixture.get("context_per_slot") != TARGET_CONTEXT_PER_SLOT:
            raise QualificationError(
                "the target requires %d tokens per slot" % TARGET_CONTEXT_PER_SLOT)
        if fixture.get("combined_context") != TARGET_COMBINED_CONTEXT:
            raise QualificationError(
                "the target requires %d %d-token windows"
                % (TARGET_BATCH_SLOTS, TARGET_CONTEXT_PER_SLOT))
        if fixture.get("reply_tokens") != args.reply_tokens:
            raise QualificationError("requested reply tokens differ from the frozen fixture")
        if fixture.get("prompt_margin") != args.margin:
            raise QualificationError("requested margin differs from the frozen fixture")
    if not args.base_url:
        raise QualificationError("--base-url is required for network phases; no baseline default is assumed")
    api_key = load_api_key()
    if not api_key:
        raise QualificationError("API_KEY is required in the environment for network phases")
    client = Client(args.base_url, api_key, args.timeout)
    model = client.model_id(args.model)
    report = base_report(args.phase, args)
    if fixture is not None:
        report["fixture"] = {"path": str(Path(args.fixture)), "sha256": sha256_file(args.fixture)}
    if args.phase == "smoke":
        report.update(run_smoke(client, args, model))
        report["gates"] = report.get("gates") or {}
    elif args.phase == "dsh":
        report.update(run_dsh_budget(client, args, model))
        report["gates"] = report.get("gates") or {}
    elif args.phase in ("half", "full"):
        result = run_document_phase(client, args, fixture, args.phase, model)
        report.update(result)
        report["gates"] = result["gates"]
    elif args.phase == "soak":
        report.update(run_soak(client, args, fixture, model))
    finish_report(report)
    if args.phase == "soak":
        report["soak_passed"] = bool(report.get("soak_complete"))
        if args.screen:
            report["screen_override"] = True
            report["qualification_claim"] = False
            report["status"] = "screen-only" if report.get("passed") else "fail"
        elif report["soak_passed"]:
            report["status"] = "soak-pass"
        else:
            report["status"] = "fail"
    return report


def main(argv=None):
    args = arguments(argv)
    try:
        report = run(args)
    except QualificationError as exc:
        report = base_report(args.phase, args)
        report.update(passed=False, status="fail", qualification_claim=False, error=str(exc))
        try:
            write_json(args.output, report)
        except QualificationError:
            pass
        print("FAIL: " + args.phase + " qualification: " + str(exc))
        return 1
    except Exception:
        report = base_report(args.phase, args)
        report.update(passed=False, status="fail", qualification_claim=False,
                      error="unexpected qualification failure")
        try:
            write_json(args.output, report)
        except QualificationError:
            pass
        print("FAIL: " + args.phase + " qualification: unexpected failure")
        return 1
    try:
        write_json(args.output, report)
    except QualificationError:
        print("FAIL: unable to save evidence")
        return 1
    print(("PASS" if report.get("passed") else "FAIL") + ": " + args.phase +
          " qualification screen; evidence saved to " + str(Path(args.output)))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
