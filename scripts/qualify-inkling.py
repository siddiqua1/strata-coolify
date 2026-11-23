#!/usr/bin/env python3
"""Qualify an OpenAI-compatible llama.cpp server; Python 3 standard library only.

No requests are streamed. Decode rates use server decode timings or real token
counter deltas in contiguous four-decoder windows, never SSE chunks. Legacy
request-wall rates remain separately labeled. Run smoke first, then a half-context
retrieval/decode test before attempting four full contexts.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import statistics
import threading
import time
from urllib import error, parse, request


# Inkling's pinned template uses reasoning_effort, not enable_thinking:
# https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/chat_template.jinja
# Live /apply-template verification: "none" renders default effort0.9 in this
# release, while "minimal" renders0.1. Request the actual supported low effort;
# never advertise disabled reasoning. Keep the effort fixed across a history.
REQUESTED_EFFORT = "minimal"
THINKING_KWARGS = {"reasoning_effort": REQUESTED_EFFORT}
FIXTURE_GENERATOR_VERSION = 2


class QualificationError(Exception):
    """An intentionally credential-free diagnostic."""


class Client:
    def __init__(self, base_url, key, timeout):
        url = parse.urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise QualificationError("base URL must be an HTTP(S) URL without credentials, query, or fragment")
        self.base = base_url.rstrip("/")
        if self.base.endswith("/v1"):
            self.base = self.base[:-3]
        self.key = key
        self.timeout = timeout

    def call(self, path, payload=None, timeout=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = request.Request(self.base + path, data=body, headers={
            "Content-Type": "application/json",
            "User-Agent": "inkling-qualification/1.0",
        })
        # Send the key to the configured endpoint, never to a redirect target.
        # urllib copies regular headers across origins, but not these headers.
        req.add_unredirected_header("Authorization", "Bearer " + self.key)
        try:
            with request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as response:
                result = json.load(response)
        except error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise QualificationError("HTTP request failed (status %d)" % status) from None
        except (error.URLError, OSError, ValueError):
            # Do not include URLs, server bodies, or OS exception strings: these
            # may contain credentials or the secret-file path.
            raise QualificationError("HTTP request failed or returned invalid JSON") from None
        return result

    def apply_template(self, text):
        # The official /apply-template handler uses the same chat-parameter
        # parser as /v1/chat/completions and returns its rendered prompt:
        # https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp
        result = self.call("/apply-template", {
            "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": dict(THINKING_KWARGS), "reasoning_effort": REQUESTED_EFFORT,
        })
        prompt = result.get("prompt") if isinstance(result, dict) else None
        if not isinstance(prompt, str) or not prompt or text not in prompt:
            raise QualificationError("/apply-template did not preserve the user document")
        return prompt

    def count(self, text):
        result = self.call("/tokenize", {"content": text, "add_special": True})
        tokens = result.get("tokens") if isinstance(result, dict) else None
        if not isinstance(tokens, list):
            raise QualificationError("/tokenize did not return a token list")
        return len(tokens)


def fit_prefix(client, text, budget):
    """Find a measured fitting prefix without retaining token vectors.

    Token count can fluctuate slightly at BPE boundaries; binary search is used
    only to find a fitting candidate, not to assert mathematical monotonicity.
    Every returned candidate has actually been measured.
    """
    if budget < 1:
        raise QualificationError("token budget is too small")
    lo, hi = 0, len(text)
    best, count = "", client.count("")
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid]
        measured = client.count(candidate)
        if measured <= budget:
            best, count = candidate, measured
            lo = mid + 1
        else:
            hi = mid - 1
    if not best:
        raise QualificationError("cannot fit document into token budget")
    return best, count


def make_document(client, context, fraction, output_tokens, sample, retrieval):
    window = math.floor(context * fraction)
    budget = window - output_tokens - 1024
    if budget < 256:
        raise QualificationError("window must leave at least 256 prompt tokens after output and template reserve")
    rng = random.Random(0x1A11CE + sample)
    nonce = "%032x" % rng.getrandbits(128)
    needles = ["INKLING_%s_%032x" % (label, rng.getrandbits(128)) for label in ("A", "B", "C")]
    if retrieval:
        instruction = 'Return ONLY a JSON array containing the three EXACT NEEDLE values in document order. Copy each value exactly.'
    else:
        instruction = "After reading the archive, write a varied, detailed essay about archival reliability, indexing, retrieval, and validation. Avoid repeating phrases or listing identical entries. Continue until the output limit; do not stop early."
    header = "Unique qualification prefix: " + nonce + "\n" + instruction + "\n<archive>\n"
    footer = "\n</archive>\n" + instruction + "\nAnswer:\n"
    markers = ['EXACT NEEDLE: "' + needle + '"\nEND NEEDLE\n' for needle in needles]
    skeleton = header + "".join(markers) + footer
    overhead = client.count(client.apply_template(skeleton)) + 32
    if budget - overhead < 32:
        raise QualificationError("token budget cannot fit document instructions and needles")
    # Each record and the very first prompt prefix are unique per sample. Build
    # O(context) characters once, not repeated token arrays or quadratic copies.
    records = []
    size = 0
    while size < budget * 8:
        line = "record-%08d-%016x: ordinary archive entry.\n" % (len(records), rng.getrandbits(64))
        records.append(line)
        size += len(line)
    source = "".join(records)
    del records
    filler, _ = fit_prefix(client, source, budget - overhead)
    del source
    # Never leave a partial final record, or split a hash around a needle: a
    # dangling hex suffix can otherwise be mistaken for continuation of its code.
    filler = filler[:filler.rfind("\n") + 1]
    if not filler:
        raise QualificationError("token budget cannot fit a complete archive record")
    # Search real tokenizer counts for approximate depths, then snap backward to
    # an existing record boundary. Final rendered counts still gate the budget.
    total = client.count(filler)
    boundaries = []
    for fraction_at in (0.1, 0.5, 0.9):
        prefix, _ = fit_prefix(client, filler, max(1, int(total * fraction_at)))
        boundaries.append(filler.rfind("\n", 0, len(prefix)) + 1)
    pieces, last = [], 0
    for boundary, marker in zip(boundaries, markers):
        pieces.extend((filler[last:boundary], marker))
        last = boundary
    pieces.append(filler[last:])
    body = "".join(pieces)
    user_document = header + body + footer
    prompt = client.apply_template(user_document)
    count = client.count(prompt)
    if count > budget:
        raise QualificationError("measured prompt exceeds reserved token budget")
    positions = []
    for needle in needles:
        positions.append(round(client.count(prompt[:prompt.index(needle)]) / count, 4))
    # Retrieval uses chat parsing to separate final content from reasoning.
    # /apply-template and chat receive exactly the same user turn and kwargs.
    return user_document if retrieval else prompt, needles, {"sample": sample, "prompt_tokens_measured": count,
                             "window_tokens": window, "prompt_budget": budget,
                             "prompt_format": "server_chat_template",
                             "fixture_generator_version": FIXTURE_GENERATOR_VERSION,
                             "needle_token_fractions": positions}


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


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def decode_metrics(response, wall_seconds, client=None):
    """Only predicted_ms is decode time; wall time always remains separately named."""
    timings = response.get("timings", {})
    usage = response.get("usage", {})
    timings = timings if isinstance(timings, dict) else {}
    usage = usage if isinstance(usage, dict) else {}
    count = timings.get("predicted_n", usage.get("completion_tokens"))
    source = "server" if number(count) else "unavailable"
    if not number(count) and client is not None and isinstance(response.get("content"), str):
        # Output-only tokenization must not count an added BOS token.
        result = client.call("/tokenize", {"content": response["content"], "add_special": False})
        if isinstance(result, dict) and isinstance(result.get("tokens"), list):
            count, source = len(result["tokens"]), "retokenized_output"
    count = count if number(count) else None
    milliseconds = timings.get("predicted_ms")
    return {
        "output_tokens": count, "output_token_source": source,
        "output_token_scope": "all_server_generated_tokens_including_reasoning_and_special_tokens" if source == "server" else "retokenized_visible_text_only" if source == "retokenized_output" else "unavailable",
        "request_wall_seconds": wall_seconds,
        "decode_seconds": milliseconds / 1000 if number(milliseconds) else None,
        "decode_tokens_per_second": count * 1000 / milliseconds if count is not None and number(milliseconds) and milliseconds > 0 else None,
        "prefill_tokens": timings.get("prompt_n") if number(timings.get("prompt_n")) else None,
        "prefill_seconds": timings["prompt_ms"] / 1000 if number(timings.get("prompt_ms")) else None,
    }


def generation_sanity(text):
    """Cheap degeneration heuristic, not a semantic quality assessment.

    Flag when over half of six-word shingles are repeats and a shingle occurs
    at least three times. Word normalization ignores case and punctuation.
    Word/shingle counts here are never used as model token counts.
    """
    words = re.findall(r"\w+", text.casefold()) if isinstance(text, str) else []
    shingles = Counter(tuple(words[i:i + 6]) for i in range(max(0, len(words) - 5)))
    total = sum(shingles.values())
    repeats = total - len(shingles)
    ratio = repeats / total if total else 0
    maximum = max(shingles.values(), default=0)
    empty = not isinstance(text, str) or not text.strip()
    excessive = ratio > 0.5 and maximum >= 3
    return {"passed": not empty and not excessive, "empty_text": empty,
            "excessive_repeated_six_word_shingles": excessive,
            "repeated_six_word_shingle_fraction": ratio,
            "max_six_word_shingle_occurrences": maximum,
            "six_word_shingles": total, "repeated_shingle_fraction_threshold": 0.5}


def summarize_decode(samples):
    rates = [item["decode_tokens_per_second"] for item in samples
             if item.get("passed") and number(item.get("decode_tokens_per_second"))
             and item["decode_tokens_per_second"] > 0]
    enough = len(rates) >= 6
    return {"valid_rate_samples": len(rates), "minimum_rate_samples": 6,
            "insufficient_samples": not enough,
            "median_decode_tokens_per_second": statistics.median(rates) if enough else None,
            "note": "sample-count gate only; not a statistical confidence claim"}


def completion(client, prompt, output_tokens, *, id_slot=None, cache_prompt=False):
    start = time.monotonic()
    payload = {
        "prompt": prompt, "n_predict": output_tokens, "temperature": 0,
        "stream": False, "cache_prompt": cache_prompt, "truncate": False,
    }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    response = client.call("/completion", payload)
    end = time.monotonic()
    if not isinstance(response, dict) or not isinstance(response.get("content"), str):
        raise QualificationError("completion response is missing content")
    if response.get("truncated") is True:
        raise QualificationError("server truncated the prompt")
    return response, start, end


def chat_message(response):
    try:
        message = response["choices"][0]["message"]
        if not isinstance(message, dict):
            raise TypeError
        return message
    except (KeyError, IndexError, TypeError):
        raise QualificationError("chat response is missing an assistant message") from None


def model_name(client):
    models = client.call("/v1/models")
    try:
        model = models["data"][0]["id"]
        if not isinstance(model, str) or not model:
            raise TypeError
    except (KeyError, IndexError, TypeError):
        raise QualificationError("models endpoint returned no model") from None
    return model


def retrieval_completion(client, user_document, model, output_tokens, *, id_slot=None, cache_prompt=False):
    """Validate final chat content, never concatenated native reasoning output.

    Verified in unslothai/llama.cpp release b12588-mix-c0c3de8, source commit
    883286076efe5b85fddb31d9cc7035a6b698ba9b: native serialization returns
    content.text; chat returns the parsed message and separate reasoning field.
    Effort 'none' is a request, not a guarantee of zero reasoning generation.
    """
    start = time.monotonic()
    payload = {
        "model": model, "messages": [{"role": "user", "content": user_document}],
        "max_tokens": output_tokens, "temperature": 0, "stream": False,
        "cache_prompt": cache_prompt, "truncate": False,
        "chat_template_kwargs": dict(THINKING_KWARGS), "reasoning_effort": REQUESTED_EFFORT,
    }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    response = client.call("/v1/chat/completions", payload)
    end = time.monotonic()
    message = chat_message(response)
    if message.get("tool_calls") or not isinstance(message.get("content"), str):
        raise QualificationError("retrieval chat response is missing final assistant text")
    if response.get("truncated") is True:
        raise QualificationError("server truncated the prompt")
    # Keep server metrics, but expose only final content to exact-answer checks.
    normalized = dict(response)
    normalized["content"] = message["content"]
    normalized["reasoning_present"] = bool(message.get("reasoning_content"))
    return normalized, start, end


def smoke(client, output_tokens):
    model = model_name(client)
    common = {"model": model, "temperature": 0, "stream": False, "max_tokens": output_tokens,
              "chat_template_kwargs": dict(THINKING_KWARGS), "reasoning_effort": REQUESTED_EFFORT}
    first = chat_message(client.call("/v1/chat/completions", dict(common, messages=[
        {"role": "user", "content": 'Return only this JSON object: {"status":"ok"}'}])))
    if parse_json_text(first.get("content")) != {"status": "ok"}:
        raise QualificationError("chat structured response check failed")
    tools = [{"type": "function", "function": {
        "name": "calculator", "description": "Add two integers", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"], "additionalProperties": False}}}]
    messages = [{"role": "user", "content": 'Use calculator to add 19 and 23. After the tool reply, return only JSON {"result":42} using its result.'}]
    assistant = chat_message(client.call("/v1/chat/completions", dict(common, messages=messages, tools=tools,
        tool_choice="required")))
    calls = assistant.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise QualificationError("expected exactly one calculator tool call")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str) or not call["id"]:
        raise QualificationError("calculator tool call has invalid structure")
    function = call.get("function", {})
    if not isinstance(function, dict) or function.get("name") != "calculator":
        raise QualificationError("calculator function name mismatch")
    arguments = parse_json_text(function.get("arguments"))
    if not isinstance(arguments, dict) or set(arguments) != {"a", "b"} or any(type(arguments[k]) is not int for k in ("a", "b")) or sorted(arguments.values()) != [19, 23]:
        raise QualificationError("calculator arguments mismatch")
    value = arguments["a"] + arguments["b"]
    messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"result": value})}])
    final = chat_message(client.call("/v1/chat/completions", dict(common, messages=messages, tools=tools, tool_choice="none")))
    if final.get("tool_calls") or parse_json_text(final.get("content")) != {"result": value}:
        raise QualificationError("calculator tool-result roundtrip check failed")
    return {"passed": True, "chat_structured": True, "calculator_call": True, "tool_result_roundtrip": True}


def long_samples(client, args):
    results = []
    retrieval = args.mode == "retrieval"
    model = model_name(client) if retrieval else None
    for sample in range(args.samples):
        prompt, needles, metadata = make_document(client, args.context, args.fraction, args.output_tokens, sample, retrieval)
        if retrieval:
            response, start, end = retrieval_completion(client, prompt, model, args.output_tokens)
        else:
            response, start, end = completion(client, prompt, args.output_tokens)
        # Chat final content alone cannot reconstruct all generated reasoning
        # tokens. If server counts are absent, leave retrieval metrics unknown.
        metadata.update(decode_metrics(response, end - start, None if retrieval else client))
        if retrieval:
            usage = response.get("usage", {})
            server_prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            metadata["server_prompt_tokens"] = server_prompt_tokens if number(server_prompt_tokens) else None
            matches = server_prompt_tokens == metadata["prompt_tokens_measured"] if number(server_prompt_tokens) else None
            metadata["prompt_token_count_matches"] = matches
            metadata["reasoning_present"] = response["reasoning_present"]
            metadata["validation_text_scope"] = "assistant_final_content_only"
            metadata["completion_endpoint"] = "/v1/chat/completions"
            try:
                exact_match = validate_needles(response["content"], needles)
            except QualificationError:
                exact_match = False
            metadata["exact_needles_match"] = exact_match
            passed = exact_match and matches is True
        else:
            metadata["completion_endpoint"] = "/completion"
            metadata["sanity_text_scope"] = "native_raw_generation_may_include_reasoning"
            metadata["generation_sanity"] = generation_sanity(response["content"])
            passed = bool(metadata["output_tokens"]) and metadata["generation_sanity"]["passed"]
        metadata["passed"] = passed
        results.append(metadata)
    return {"passed": all(item["passed"] for item in results), "samples": results,
            "decode_summary": summarize_decode(results)}


def slot_records(response):
    slots = response.get("slots") if isinstance(response, dict) else response
    if not isinstance(slots, list):
        raise QualificationError("slots endpoint returned an unsupported shape")
    return [slot for slot in slots if isinstance(slot, dict)]


def processing_slots(response):
    seen = set()
    for slot in slot_records(response):
        if slot.get("is_processing") is not True:
            continue
        slot_id = slot.get("id")
        if type(slot_id) is not int or slot_id < 0 or slot_id in seen:
            return 0
        seen.add(slot_id)
    return len(seen)


def decoding_slots(response):
    return sum(value >= 1 for value in decoded_slot_counters(response).values())


def decoded_slot_counters(response):
    """Unambiguous real generated-token counters, keyed by distinct slot ID.

    A next_token list describes one slot, not independent token increments. Do
    not sum its entries or accept conflicting counters, floats, or booleans.
    """
    counters = {}
    seen = set()
    for slot in slot_records(response):
        if slot.get("is_processing") is not True:
            continue
        slot_id = slot.get("id")
        if type(slot_id) is not int or slot_id < 0 or slot_id in seen:
            return {}
        seen.add(slot_id)
        tokens = slot.get("next_token")
        tokens = [tokens] if isinstance(tokens, dict) else tokens
        if not isinstance(tokens, list) or not tokens:
            continue
        values = [token.get("n_decoded") if isinstance(token, dict) else None for token in tokens]
        # Retain zero to detect a reset of an already-observed processing slot;
        # it is never eligible to start or extend the decoding window.
        if all(type(value) is int and value >= 0 for value in values) and len(set(values)) == 1:
            counters[slot_id] = values[0]
    return counters


class FourDecodeWindow:
    """Pure accumulator for the FIRST contiguous four-decoder observation window.

    Only differences of actual counters are counted: initial generation/prefill
    and the tail after the first slot drops out are deliberately excluded.
    Invalid observations never restart or splice a later window onto this one.
    """
    def __init__(self):
        self.first_time = self.last_time = self.previous_time = None
        self.first_counters = self.last_counters = None
        self.snapshots = 0
        self.ended = False
        self.invalid_reason = None

    def observe(self, timestamp, counters):
        if self.ended:
            return
        if not number(timestamp) or (self.previous_time is not None and timestamp <= self.previous_time):
            self.invalid_reason = "nonmonotonic_snapshot_time"
            self.ended = True
            return
        self.previous_time = timestamp
        if self.first_counters is not None and isinstance(counters, dict) and counters.keys() - self.first_counters.keys():
            self.invalid_reason = "slot_ids_changed"
            self.ended = True
            return
        if self.last_counters is not None and isinstance(counters, dict) and any(
                key in self.last_counters and type(value) is int and value < self.last_counters[key]
                for key, value in counters.items()):
            self.invalid_reason = "decoded_counter_regressed"
            self.ended = True
            return
        eligible = (isinstance(counters, dict) and len(counters) == 4
                    and all(type(key) is int and key >= 0 and type(value) is int and value >= 1
                            for key, value in counters.items()))
        if not eligible:
            if self.first_time is not None:
                self.ended = True
            return
        if self.first_time is None:
            self.first_time = timestamp
            self.first_counters = dict(counters)
        self.last_time = timestamp
        self.last_counters = dict(counters)
        self.snapshots += 1

    def report(self):
        span = self.last_time - self.first_time if self.first_time is not None else None
        delta = (sum(self.last_counters[key] - value for key, value in self.first_counters.items())
                 if self.first_counters is not None else None)
        reason = self.invalid_reason
        if reason is None:
            if span is None:
                reason = "no_four_decoded_slot_snapshot"
            elif span < 1:
                reason = "window_span_below_1_second"
            elif delta < 32:
                reason = "observed_token_delta_below_32"
        valid = reason is None
        return {"first_timestamp": self.first_time, "last_timestamp": self.last_time,
                "timestamp_source": "time.monotonic_after_slots_http_snapshot",
                "span_seconds": span, "token_delta": delta, "snapshots": self.snapshots,
                "first_counters": self.first_counters, "last_counters": self.last_counters,
                "valid_rate": valid, "unavailable_reason": reason,
                "tokens_per_second": delta / span if valid else None,
                "minimum_span_seconds": 1, "minimum_token_delta": 32,
                "counter_source": "slots[].next_token.n_decoded",
                "token_scope": "all_server_generated_tokens_including_reasoning_and_special_tokens",
                "prefill_excluded": True, "tail_excluded": True,
                "window_ended": self.ended}


def summarize_four_decode_windows(rounds):
    rates = [item["four_decode_window"]["tokens_per_second"] for item in rounds
             if item.get("passed") and item.get("four_decode_window", {}).get("valid_rate") is True
             and number(item["four_decode_window"].get("tokens_per_second"))
             and item["four_decode_window"]["tokens_per_second"] > 0]
    enough = len(rates) >= 6
    return {"valid_rate_rounds": len(rates), "minimum_rate_rounds": 6,
            "insufficient_samples": not enough,
            "median_tokens_per_second": statistics.median(rates) if enough else None,
            "unavailable_reason": None if enough else "requires_at_least_6_PASS_round_valid_window_rates",
            "note": "median of first contiguous four-decoder windows; sample-count gate only; no automatic warmup exclusion"}


def cache_reuse_metrics(response, prompt_tokens):
    """Require actual reused input tokens, not the retained post-request cache.

    Verified against b12588-mix-c0c3de8, commit
    883286076efe5b85fddb31d9cc7035a6b698ba9b (archive SHA256
    92ee8439f9ae51a40f15c168ac64e1d657bf8b08d301c96f8fb2d58625573607):
    tools/server/server-common.cpp serializes n_prompt_cached as timings.cache_n.
    server-context.cpp / server-task.cpp serialize slot.prompt.n_tokens() as
    tokens_cached: this is retained state, NOT proof of reuse (even a cold
    request can return a full tokens_cached). Never use it as a fallback.
    Hybrid recurrent/conv state needs server --ctx-checkpoints 1; without
    checkpoints full-prompt replay can invalidate the apparent common prefix.
    """
    timings = response.get("timings")
    cached = timings.get("cache_n") if isinstance(timings, dict) else None
    valid = number(cached) and cached == int(cached) and 0 <= cached <= prompt_tokens
    replayed = prompt_tokens - cached if valid else None
    return {"cache_tokens_reused": cached if valid else None,
            "cache_token_source": "timings.cache_n" if valid else "unavailable",
            "prompt_tokens_replayed": replayed,
            "maximum_prompt_tokens_replayed": 64,
            "near_full_prompt_cache_reuse": valid and cached > 0 and replayed <= 64}


def concurrent_round(client, args, round_index, preparation_state=None):
    retrieval = args.warm_retrieval
    reuse = args.reuse_preparation and preparation_state is not None
    preparation_skipped = reuse and "documents" in preparation_state
    if preparation_skipped:
        documents, model = preparation_state["documents"], preparation_state["model"]
    else:
        model = model_name(client) if retrieval else None
        documents = [make_document(client, args.context, args.fraction, args.output_tokens,
                                   100000 + round_index * 4 + i, retrieval) for i in range(4)]
    warm = args.warm_concurrent
    preparation = []
    preparation_wall = 0
    if warm and not preparation_skipped:
        # Finish each prefill before starting the next: a per-request timeout
        # covers one cold context, not four contending cold contexts.
        prep_start = time.monotonic()
        for index, (prompt, _, metadata) in enumerate(documents):
            rendered = client.apply_template(prompt) if retrieval else prompt
            if retrieval and client.count(rendered) != metadata["prompt_tokens_measured"]:
                raise QualificationError("warm retrieval preparation template count mismatch")
            response, start, end = completion(client, rendered, 0, id_slot=index, cache_prompt=True)
            metrics = decode_metrics(response, end - start)
            # This pinned release can sample/count one token at n_predict=0
            # before enforcing the limit, while emitting no text or tokens.
            # Accept only its explicit, internally consistent bookkeeping case.
            settings = response.get("generation_settings")
            timings = response.get("timings", {})
            sampled_only = (metrics["output_tokens"] == 1
                            and isinstance(timings, dict)
                            and type(timings.get("predicted_n")) is int
                            and timings["predicted_n"] == 1
                            and type(response.get("tokens_predicted")) is int
                            and response["tokens_predicted"] == 1
                            and response.get("tokens") == []
                            and response.get("stop_type") == "limit"
                            and isinstance(settings, dict)
                            and type(settings.get("n_predict")) is int
                            and settings["n_predict"] == 0)
            if response["content"] or not (metrics["output_tokens"] == 0 or sampled_only):
                raise QualificationError("warm preparation must generate zero output tokens or the verified empty one-token bookkeeping case")
            metrics["preparation_sampled_tokens"] = metrics["output_tokens"]
            metrics["preparation_emitted_text_tokens"] = 0
            metrics["empty_one_token_bookkeeping"] = sampled_only
            # No emitted generation interval exists here. A bookkeeping count
            # divided by a near-zero predicted_ms must not appear as huge tok/s.
            metrics["decode_tokens_per_second"] = None
            metrics["decode_seconds"] = None
            preparation.append(dict(metrics, id_slot=index,
                                    prompt_tokens_measured=metadata["prompt_tokens_measured"]))
            if getattr(args, "progress", False):
                print("Prepared slot %d: %d prompt tokens in %.2fs" %
                      (index, metadata["prompt_tokens_measured"], end - start), flush=True)
        preparation_wall = time.monotonic() - prep_start
        if reuse:
            # Keep immutable input metadata, not the per-round result dictionaries.
            # No automatic re-preparation on a later cache miss: that round fails.
            preparation_state.update(documents=documents, model=model)
    barrier, stop = threading.Barrier(4), threading.Event()
    lock = threading.Lock()
    in_flight = 0
    observations = {"available": False, "max_processing": 0, "max_decoding": 0, "polls": 0}
    four_decode_window = FourDecodeWindow()

    def monitor():
        while not stop.is_set():
            with lock:
                all_in_flight = in_flight == 4
            try:
                snapshot = client.call("/slots", timeout=min(client.timeout, 2))
                snapshot_time = time.monotonic()
                active, decoding = processing_slots(snapshot), decoding_slots(snapshot)
                four_decode_window.observe(snapshot_time, decoded_slot_counters(snapshot) if all_in_flight else {})
                observations["available"] = True
                # Admission/prefill is not evidence of simultaneous decoding.
                # Pre-existing activity before our batch starts is not evidence.
                if all_in_flight:
                    observations["max_processing"] = max(observations["max_processing"], active)
                    observations["max_decoding"] = max(observations["max_decoding"], decoding)
                observations["polls"] += 1
            except QualificationError:
                # A missing snapshot breaks contiguity too; never bridge a gap.
                four_decode_window.observe(time.monotonic(), {})
            stop.wait(0.05)

    def worker(index):
        nonlocal in_flight
        prompt, needles, input_metadata = documents[index]
        metadata = dict(input_metadata)
        barrier.wait(timeout=min(client.timeout, 60))
        with lock:
            in_flight += 1
        try:
            if retrieval:
                response, start, end = retrieval_completion(client, prompt, model, args.output_tokens,
                                                            id_slot=index, cache_prompt=True)
            elif warm:
                response, start, end = completion(client, prompt, args.output_tokens,
                                                  id_slot=index, cache_prompt=True)
            else:
                response, start, end = completion(client, prompt, args.output_tokens)
        finally:
            with lock:
                in_flight -= 1
        metadata.update(decode_metrics(response, end - start, None if retrieval else client))
        # Server predicted_ms spans a request's generation interval. With cold
        # siblings, that interval can include time stalled by their prefills.
        metadata["server_decode_interval_may_include_other_slot_prefill"] = True
        metadata["other_slot_prefill_scope"] = "bounded_checkpoint_tail_replay" if warm else "cold_full_prompt"
        metadata["completion_endpoint"] = "/v1/chat/completions" if retrieval else "/completion"
        metadata["sanity_text_scope"] = "assistant_final_content_only" if retrieval else "native_raw_generation_may_include_reasoning"
        metadata["generation_sanity"] = generation_sanity(response["content"])
        metadata["passed"] = bool(metadata["output_tokens"]) and metadata["generation_sanity"]["passed"]
        if retrieval:
            usage = response.get("usage", {})
            server_prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            metadata["server_prompt_tokens"] = server_prompt_tokens if number(server_prompt_tokens) else None
            metadata["prompt_token_count_matches"] = number(server_prompt_tokens) and server_prompt_tokens == metadata["prompt_tokens_measured"]
            metadata["reasoning_present"] = response["reasoning_present"]
            metadata["validation_text_scope"] = "assistant_final_content_only"
            try:
                metadata["exact_needles_match"] = validate_needles(response["content"], needles)
            except QualificationError:
                metadata["exact_needles_match"] = False
            metadata["passed"] = metadata["passed"] and metadata["exact_needles_match"] and metadata["prompt_token_count_matches"]
        if warm:
            metadata["id_slot"] = index
            metadata.update(cache_reuse_metrics(response, metadata["prompt_tokens_measured"]))
            metadata["passed"] = metadata["passed"] and metadata["near_full_prompt_cache_reuse"]
        metadata.update(start=start, end=end)
        return metadata

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(4)]
            results = [future.result() for future in futures]
    finally:
        stop.set()
        watcher.join()
    wall = max(item["end"] for item in results) - min(item["start"] for item in results)
    overlap = max(0, min(item["end"] for item in results) - max(item["start"] for item in results))
    tokens = [item["output_tokens"] for item in results]
    total = sum(tokens) if all(value is not None for value in tokens) else None
    for item in results:
        del item["start"], item["end"]
    report = {"passed": observations["max_decoding"] >= 4 and all(item["passed"] for item in results),
            "slots": observations, "four_decode_window": four_decode_window.report(),
            "four_request_wall_overlap_seconds": overlap,
            "actual_four_slot_processing_observed": observations["max_processing"] >= 4,
            "actual_four_slot_decoding_observed": observations["max_decoding"] >= 4,
            "batch_wall_seconds": wall, "total_output_tokens": total,
            "aggregate_output_tokens_per_wall_second": total / wall if total is not None and wall > 0 else None,
            "samples": results}
    if warm:
        preparation_tokens = sum(item["output_tokens"] for item in preparation)
        report.update(warm_concurrent=True, warm_retrieval=retrieval,
                      preparation_skipped=preparation_skipped, preparation_reused=preparation_skipped,
                      cold_preparation_wall_seconds=preparation_wall,
                      warm_decode_wall_seconds=wall, preparation_samples=preparation,
                      preparation_total_output_tokens=preparation_tokens,
                      preparation_sampled_tokens=preparation_tokens,
                      total_generated_tokens_including_preparation=total + preparation_tokens if total is not None else None,
                      total_output_token_scope="sum_of_decode_sample_output_tokens_with_per_sample_scopes",
                      required_server_context_checkpoints=1)
    return report


def run(client, args):
    if args.mode == "smoke":
        return smoke(client, args.output_tokens)
    if args.mode == "concurrent":
        preparation_state = {} if args.reuse_preparation else None
        rounds = []
        for index in range(args.samples):
            item = (concurrent_round(client, args, index, preparation_state)
                    if args.reuse_preparation else concurrent_round(client, args, index))
            rounds.append(item)
            if getattr(args, "progress", False):
                print("Round %d/%d: %s; generated=%s; wall=%.2fs" %
                      (index + 1, args.samples, "PASS" if item["passed"] else "FAIL",
                       item["total_output_tokens"], item["batch_wall_seconds"]), flush=True)
            # Never spend hours silently repeating a broken long-context cache.
            if not item["passed"]:
                break
        wall = sum(item["batch_wall_seconds"] for item in rounds)
        counts = [item["total_output_tokens"] for item in rounds]
        total = sum(counts) if all(count is not None for count in counts) else None
        report = {"passed": all(item["passed"] for item in rounds), "rounds": rounds,
                  "rounds_requested": args.samples, "rounds_completed": len(rounds),
                  "stopped_on_failed_round": not rounds[-1]["passed"],
                  "aggregate_output_tokens_per_wall_second": total / wall if total is not None and wall > 0 else None,
                  "aggregate_rate_includes_prefill": True,
                  "per_request_decode_summary": summarize_decode([sample for item in rounds for sample in item["samples"]]),
                  "four_decode_window_summary": summarize_four_decode_windows(rounds)}
        round_rates = [item["aggregate_output_tokens_per_wall_second"] for item in rounds
                       if item["passed"] and number(item.get("aggregate_output_tokens_per_wall_second"))
                       and item["aggregate_output_tokens_per_wall_second"] > 0]
        report["aggregate_round_rate_summary"] = {
            "valid_rate_rounds": len(round_rates), "minimum_rate_rounds": 6,
            "insufficient_samples": len(round_rates) < 6,
            "median_aggregate_output_tokens_per_wall_second": statistics.median(round_rates) if len(round_rates) >= 6 else None,
            "note": "median of round aggregate wall rates, distinct from overall weighted throughput; sample-count gate only"}
        if args.warm_concurrent:
            preparation_tokens = sum(item["preparation_total_output_tokens"] for item in rounds)
            report.update(warm_concurrent=True, warm_retrieval=args.warm_retrieval,
                          reuse_preparation=args.reuse_preparation,
                          cold_preparation_wall_seconds=sum(item["cold_preparation_wall_seconds"] for item in rounds),
                          warm_decode_wall_seconds=wall, total_output_tokens=total,
                          preparation_total_output_tokens=preparation_tokens,
                          preparation_sampled_tokens=preparation_tokens,
                          total_generated_tokens_including_preparation=total + preparation_tokens if total is not None else None,
                          total_output_token_scope="sum_of_decode_sample_output_tokens_with_per_sample_scopes",
                          aggregate_rate_includes_prefill=False,
                          aggregate_rate_includes_prompt_replay=True,
                          required_server_context_checkpoints=1)
        return report
    return long_samples(client, args)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--output", required=True, help="directory for metrics.json")
    parser.add_argument("--mode", choices=("smoke", "decode", "retrieval", "concurrent"), default="smoke")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--samples", type=int, default=6, help="samples, or four-request rounds for concurrent mode")
    parser.add_argument("--warm-concurrent", action="store_true",
                        help="concurrent mode only: sequentially prefill slots 0..3, then measure cached decode; hybrid models require server --ctx-checkpoints 1 (not 0)")
    parser.add_argument("--warm-retrieval", action="store_true",
                        help="requires --mode concurrent --warm-concurrent: validate exact needles in all four cached chat streams instead of essays")
    parser.add_argument("--reuse-preparation", action="store_true",
                        help="requires --warm-concurrent: prepare four histories once, reuse their pinned slots for every round; fail on cache loss without re-preparing")
    parser.add_argument("--progress", action="store_true", help="print credential-free preparation/round milestones; concurrent mode stops at the first failed round")
    parser.add_argument("--timeout", type=float, default=3600, help="per-request timeout in seconds (maximum 21600; permits multi-hour cold 256K prefill)")
    args = parser.parse_args(argv)
    if args.context < 1 or args.output_tokens < 1 or args.samples < 1 or not 0 < args.fraction <= 1 or not 0 < args.timeout <= 21600:
        parser.error("context/output-tokens/samples must be positive; fraction in (0,1]; timeout in (0,21600]")
    if args.warm_concurrent and args.mode != "concurrent":
        parser.error("--warm-concurrent requires --mode concurrent")
    if args.warm_retrieval and (args.mode != "concurrent" or not args.warm_concurrent):
        parser.error("--warm-retrieval requires --mode concurrent --warm-concurrent")
    if args.reuse_preparation and not args.warm_concurrent:
        parser.error("--reuse-preparation requires --warm-concurrent")
    return args


def main(argv=None):
    args = arguments(argv)
    report = {"mode": args.mode, "context": args.context, "fraction": args.fraction,
              "output_tokens_requested": args.output_tokens, "samples_requested": args.samples,
              "streaming": False, "template_reserve_tokens": 1024,
              "fixture_generator_version": FIXTURE_GENERATOR_VERSION,
              "prompt_format": "server_chat_template", "requested_chat_template_kwargs": dict(THINKING_KWARGS),
              "requested_reasoning_effort": REQUESTED_EFFORT, "zero_reasoning_guaranteed": False}
    try:
        try:
            key = Path(args.key_file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise QualificationError("unable to read API key") from None
        if not key or "\n" in key or "\r" in key:
            raise QualificationError("API key is empty or contains newlines")
        report.update(run(Client(args.base_url, key, args.timeout), args))
    except QualificationError as exc:
        report.update(passed=False, error=str(exc))
    except Exception:
        # A library exception must not expose request headers or a secret path.
        report.update(passed=False, error="unexpected qualification failure")
    try:
        directory = Path(args.output)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError):
        print("FAIL: unable to save metrics")
        return 1
    print(("PASS" if report["passed"] else "FAIL") + ": " + args.mode + " qualification; metrics saved")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
