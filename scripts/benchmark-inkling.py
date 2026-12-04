#!/usr/bin/env python3
"""Short deterministic screen for an OpenAI-compatible llama.cpp or Strata server.

This is a screen, not a qualification. It sends frozen English chat prompts and
reports server usage, labelled timing, and request-wall throughput. It never
starts, stages, or stops a server, and it reads no credential files.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import threading
import time
from urllib import error, parse, request

SEED_BASE = 123
FIXTURE_VERSION = 1
FIXTURE_SEED = 20261123
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
DEFAULT_REASONING_EFFORT = "minimal"
MAX_EVENT_BYTES = 1 << 20
MAX_STREAM_BYTES = 8 << 20
MAX_PROMPT_FILE_BYTES = 8 << 20
FIELDS = ("name", "content", "sha256", "characters", "words", "approx_tokens_estimate", "approx_tokens_method")
BAD_URL = "base URL must be HTTP(S), loopback for HTTP, and contain no userinfo, query, or fragment"
COMPLETION_SCOPE = ("server usage.completion_tokens; SSE frames are not token counts; "
                    "reasoning and special tokens are included when the server counts them")
AGG_SCOPE = ("sum of server usage.completion_tokens / batch_wall_seconds; includes prefill, "
             "queueing, network, and non-decode time; not per-slot throughput")
OVERLAP_DEF = "max(0, min(last_semantic_delta_time) - max(first_semantic_delta_time))"
ESTIMATE_NOTE = ("usage.completion_tokens / (last_semantic - first_semantic); the first event "
                 "can contain more than one token, so this is an estimate")

INSTRUCTIONS = (
    "Write a detailed technical explanation of the engineering notes below. Explain how the components interact, trace a normal request and a failure path, and discuss the trade-offs an operator should watch. Continue until the output limit.",
    "Write a technical explanation of the engineering notes below. Cover the data flow, failure handling, verification, and operational risks, then compare the design choices. Continue until the output limit.",
    "Prepare a detailed technical explanation of the system described in the engineering notes below. Walk through ingestion, indexing, repair, retention, and capacity behaviour, then explain the main trade-offs. Continue until the output limit.",
    "Explain the engineering notes below in depth for a technical audience. Describe how the services cooperate, what happens when a step fails, and which measurements would reveal trouble. Continue until the output limit.",
    "Give a thorough technical explanation of the archive system described below. Discuss its components, failure recovery, auditability, and capacity limits, and note the trade-offs. Continue until the output limit.",
    "Write a careful technical explanation of the engineering notes below. Follow one record from intake to retention, describe failure and repair, and identify the limits of the design. Continue until the output limit.",
)
TOPICS = (
    ("archive ingestion", ("intake controller", "bundle verifier", "archive worker", "staging coordinator"), ("submitted bundle", "manifest", "checksum ledger", "quarantine folder", "intake queue", "retention note"), ("careful", "incremental", "bounded", "explicit"), ("track", "verify", "record", "limit", "schedule", "preserve", "compare", "drain")),
    ("index maintenance", ("index builder", "segment planner", "merge worker", "query planner"), ("inverted index", "segment", "posting list", "merge window", "term dictionary", "stale shard"), ("steady", "conservative", "compact", "redundant"), ("merge", "measure", "copy", "limit", "schedule", "preserve", "compare", "drain")),
    ("replica repair", ("repair scheduler", "replica scanner", "recovery worker", "health monitor"), ("replica set", "repair lease", "missing block", "checksum report", "failed node", "quarantine list"), ("prompt", "bounded", "redundant", "explicit"), ("scan", "verify", "repair", "limit", "schedule", "preserve", "compare", "drain")),
    ("retention review", ("audit logger", "retention clerk", "review board", "compliance runner"), ("audit trail", "retention rule", "purge request", "legal hold", "access record", "review packet"), ("careful", "explicit", "periodic", "immutable"), ("record", "verify", "review", "limit", "schedule", "preserve", "compare", "drain")),
    ("capacity planning", ("cache manager", "capacity planner", "eviction worker", "metrics collector"), ("working set", "cache window", "memory budget", "eviction list", "load average", "warm pool"), ("steady", "bounded", "adaptive", "conservative"), ("track", "measure", "limit", "move", "schedule", "preserve", "compare", "drain")),
)
SENTENCES = (
    "The {a1} {v1} the {o1} while the {a2} {v2} the {o2}.",
    "Before the {o1} changes, the {a1} {v2} every {o2} and records a short note.",
    "If the {o2} stalls, the {a2} {v3} the {o1} and leaves the {o3} untouched.",
    "One {adj1} review of the {o3} lets the {a1} {v4} the {o1} without repeating the {o2}.",
    "The {a2} usually {v5} the {o3} after the {a1} {v6} the {adj2} {o1}.",
    "One {adj3} review of the {o2} keeps the {o3} current and makes the next {o4} easier to audit.",
)
FIXTURE_SPECS = (("short", "A", 4000, 0), ("medium", "B", 32000, 1), ("concurrent_0", "C", 4000, 2),
                 ("concurrent_1", "D", 4000, 3), ("concurrent_2", "E", 4000, 4), ("concurrent_3", "F", 4000, 5))

class BenchmarkError(Exception):
    """An intentionally credential-free diagnostic."""

def validate_reasoning_effort(value):
    if value not in REASONING_EFFORTS:
        raise BenchmarkError("reasoning effort must be one of " + ", ".join(REASONING_EFFORTS))
    return value

def _requested_reasoning_effort(client, args):
    effort = getattr(args, "reasoning_effort", None)
    if effort is None:
        effort = getattr(client, "reasoning_effort", DEFAULT_REASONING_EFFORT)
    return validate_reasoning_effort(effort)

def _third(word):
    if word.endswith(("ch", "sh", "s", "x", "z")):
        return word + "es"
    return word[:-1] + "ies" if word.endswith("y") and word[-2] not in "aeiou" else word + "s"

def _sentence(rng, topic):
    _, actors, objects, adjectives, verbs = topic
    a1, a2 = rng.sample(actors, 2)
    o1, o2, o3, o4 = rng.sample(objects, 4)
    adj = [rng.choice(adjectives) for _ in range(3)]
    verb = [rng.choice(verbs) for _ in range(6)]
    return rng.choice(SENTENCES).format(a1=a1, a2=a2, o1=o1, o2=o2, o3=o3, o4=o4,
        adj1=adj[0], adj2=adj[1], adj3=adj[2], v1=_third(verb[0]), v2=_third(verb[1]),
        v3=_third(verb[2]), v4=verb[3], v5=_third(verb[4]), v6=_third(verb[5]))

def _content(target, letter, instruction, seed):
    rng = random.Random(seed)
    lines = ["Engineering note set %s." % letter,
             "These notes cover archive ingestion, index maintenance, replica repair, retention, and capacity planning.",
             "", INSTRUCTIONS[instruction], ""]
    total = sum(len(line) + 1 for line in lines)
    record = 1
    while total < target:
        topic = rng.choice(TOPICS)
        lines.append("Record %d: %s." % (record, topic[0]))
        total += len(lines[-1]) + 1
        for _ in range(rng.randint(4, 6)):
            sentence = _sentence(rng, topic)
            lines.append(sentence)
            total += len(sentence) + 1
            if total >= target:
                break
        lines.append("")
        total += 1
        record += 1
    return "\n".join(lines).strip() + "\n"

def _entry(name, content):
    return {"name": name, "content": content, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "characters": len(content), "words": len(content.split()),
            "approx_tokens_estimate": max(1, len(content) // 4),
            "approx_tokens_method": "characters//4 before server usage; server usage.prompt_tokens is authoritative"}

def build_fixtures():
    entries = {name: _entry(name, _content(target, letter, instruction, FIXTURE_SEED + index * 101))
               for index, (name, letter, target, instruction) in enumerate(FIXTURE_SPECS)}
    return {"short": entries["short"], "medium": entries["medium"],
            "concurrent": [entries["concurrent_%d" % index] for index in range(4)]}

def _stored(entry):
    return {key: entry[key] for key in FIELDS}

def fixture_bytes(fixtures):
    document = {"fixture_version": FIXTURE_VERSION, "generator": "benchmark-inkling",
                "note": "Frozen offline fixtures. Approximate token counts are not model tokenizer counts.",
                "fixtures": {"short": _stored(fixtures["short"]), "medium": _stored(fixtures["medium"]),
                             "concurrent": [_stored(entry) for entry in fixtures["concurrent"]]}}
    return (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")

def write_prompt_file(path, fixtures=None):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(fixture_bytes(build_fixtures() if fixtures is None else fixtures))
    except FileExistsError:
        raise BenchmarkError("prompt file already exists") from None
    except OSError:
        raise BenchmarkError("unable to write prompt file") from None

def _load_entry(stored, name):
    if not isinstance(stored, dict) or stored.get("name") != name or not isinstance(stored.get("content"), str):
        raise BenchmarkError("prompt file has an invalid fixture")
    entry = _entry(name, stored["content"])
    if any(stored.get(key) != entry[key] for key in FIELDS[2:]):
        raise BenchmarkError("prompt file fixture hash or metadata mismatch")
    return entry

def read_prompt_file(path):
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_PROMPT_FILE_BYTES + 1)
    except OSError:
        raise BenchmarkError("unable to read prompt file") from None
    if len(raw) > MAX_PROMPT_FILE_BYTES:
        raise BenchmarkError("prompt file is too large")
    try:
        document = json.loads(raw)
    except (ValueError, UnicodeError):
        raise BenchmarkError("prompt file is not valid JSON") from None
    table = document.get("fixtures") if isinstance(document, dict) else None
    if not isinstance(document, dict) or document.get("fixture_version") != FIXTURE_VERSION \
            or not isinstance(table, dict) or not isinstance(table.get("concurrent"), list) \
            or len(table["concurrent"]) != 4:
        raise BenchmarkError("prompt file has an unsupported fixture set")
    fixtures = {name: _load_entry(table.get(name), name) for name in ("short", "medium")}
    fixtures["concurrent"] = [_load_entry(entry, "concurrent_%d" % index)
                              for index, entry in enumerate(table["concurrent"])]
    return fixtures, hashlib.sha256(raw).hexdigest()

def validate_base_url(value):
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise BenchmarkError(BAD_URL)
    try:
        parsed = parse.urlsplit(value)
        parsed.port
    except ValueError:
        raise BenchmarkError(BAD_URL) from None
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or "@" in parsed.netloc or parsed.query or parsed.fragment):
        raise BenchmarkError(BAD_URL)
    if parsed.scheme == "http" and parsed.hostname != "localhost":
        try:
            loopback = ipaddress.ip_address(parsed.hostname).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise BenchmarkError(BAD_URL)
    return value.rstrip("/")

def load_api_key(environ=None):
    environ = os.environ if environ is None else environ
    if "API_KEY" not in environ:
        return None
    value = environ["API_KEY"]
    if value == "":
        return None
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise BenchmarkError("API_KEY must be a single-line string")
    return value

class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class Client:
    def __init__(self, base_url, api_key, timeout, reasoning_effort=DEFAULT_REASONING_EFFORT):
        self.base_url = validate_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = validate_reasoning_effort(reasoning_effort)
        self.url = self.base_url + "/chat/completions"

    def open(self, payload):
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        req = request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", "Accept": "text/event-stream",
            "User-Agent": "inkling-short-screen/1.0"})
        if self.api_key is not None:
            req.add_unredirected_header("Authorization", "Bearer " + self.api_key)
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
        try:
            return opener.open(req, timeout=self.timeout)
        except error.HTTPError as exc:
            status = exc.code
            try:
                exc.close()
            except Exception:
                pass
            raise BenchmarkError("HTTP request failed (status %s)" % status) from None
        except Exception:
            raise BenchmarkError("HTTP request failed") from None

def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value) and value >= 0 else None

def _count(value):
    return value if type(value) is int and value >= 0 else None

def _usage(event):
    usage = event.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if type(prompt) is not int or type(completion) is not int or prompt < 0 or completion < 0:
        return None
    result = {"prompt_tokens": prompt, "completion_tokens": completion}
    total = usage.get("total_tokens")
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if type(total) is int and total >= 0:
        result["total_tokens"] = total
    if type(reasoning) is int and reasoning >= 0:
        result["reasoning_tokens"] = reasoning
    return result

def _semantic(event):
    for choice in event.get("choices") or []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if isinstance(delta, dict) and any(isinstance(delta.get(key), str) and delta[key]
                                           for key in ("content", "reasoning_content", "reasoning")):
            return True
    return False

def _consume(response, clock):
    first = last = end = usage = timings = None
    done = False
    total = 0
    while True:
        try:
            line = response.readline(MAX_EVENT_BYTES + 1)
        except Exception:
            raise BenchmarkError("stream read failed") from None
        if not line:
            break
        total += len(line)
        if total > MAX_STREAM_BYTES:
            raise BenchmarkError("stream exceeded the size limit")
        if len(line) > MAX_EVENT_BYTES:
            raise BenchmarkError("stream event exceeded the size limit")
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        now = clock()
        if raw == b"[DONE]":
            done, end = True, now
            break
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError):
            raise BenchmarkError("stream event is not valid JSON") from None
        if not isinstance(event, dict):
            raise BenchmarkError("stream event is not an object")
        usage = _usage(event) or usage
        found = event.get("timings")
        if not isinstance(found, dict):
            choices = event.get("choices")
            found = choices[0].get("timings") if isinstance(choices, list) and choices \
                and isinstance(choices[0], dict) else None
        if isinstance(found, dict): timings = {**(timings or {}), **found}
        if _semantic(event):
            first = now if first is None else first
            last = now
    if not done:
        raise BenchmarkError("stream ended before [DONE]")
    if usage is None:
        raise BenchmarkError("stream did not report complete usage")
    if first is None:
        raise BenchmarkError("stream produced no semantic content or reasoning")
    return {"usage": usage, "first": first, "last": last, "end": end, "timings": timings or {}}

def measure_request(client, model, fixture, max_tokens, seed, clock=time.monotonic,
                    reasoning_effort=None):
    if reasoning_effort is None:
        reasoning_effort = getattr(client, "reasoning_effort", DEFAULT_REASONING_EFFORT)
    reasoning_effort = validate_reasoning_effort(reasoning_effort)
    payload = {"model": model, "messages": [{"role": "user", "content": fixture["content"]}],
               "max_tokens": max_tokens, "temperature": 0, "seed": seed, "stream": True,
               "stream_options": {"include_usage": True}, "cache_prompt": False,
               "reasoning_effort": reasoning_effort,
               "chat_template_kwargs": {"reasoning_effort": reasoning_effort}}
    start = clock()
    response = client.open(payload)
    try:
        parsed = _consume(response, clock)
    finally:
        try:
            response.close()
        except Exception:
            pass
    usage, timings = parsed["usage"], parsed["timings"]
    prompt_ms, predicted_ms = _number(timings.get("prompt_ms")), _number(timings.get("predicted_ms"))
    prefill_tokens, predicted_tokens = _count(timings.get("prompt_n")), _count(timings.get("predicted_n"))
    prefill = prefill_tokens * 1000.0 / prompt_ms if prefill_tokens is not None and prompt_ms else None
    decode = predicted_tokens * 1000.0 / predicted_ms if predicted_tokens is not None and predicted_ms else None
    fallback_prefill = usage["prompt_tokens"] * 1000.0 / prompt_ms \
        if prefill is None and prompt_ms else None
    fallback_decode = usage["completion_tokens"] * 1000.0 / predicted_ms \
        if decode is None and predicted_ms else None
    window = parsed["last"] - parsed["first"]
    estimate = usage["completion_tokens"] / window \
        if decode is None and fallback_decode is None and window > 0 else None
    source = "server_timings_predicted_n" if decode is not None else \
        "usage_completion_tokens_with_server_predicted_ms" if fallback_decode is not None else \
        "semantic_event_window_estimate" if estimate is not None else None
    record = {"fixture": fixture["name"], "fixture_sha256": fixture["sha256"], "seed": seed,
              "prompt_tokens_estimated": fixture["approx_tokens_estimate"], "usage": usage,
              "completion_token_scope": COMPLETION_SCOPE,
              "time_to_first_semantic_seconds": parsed["first"] - start,
              "last_semantic_seconds": parsed["last"] - start, "semantic_window_seconds": window,
              "request_wall_seconds": parsed["end"] - start,
              "server_prompt_ms": prompt_ms, "server_predicted_ms": predicted_ms,
              "server_prefill_tokens": prefill_tokens, "server_predicted_tokens": predicted_tokens,
              "server_prefill_tps": prefill, "server_decode_tps": decode,
              "server_prefill_tps_source": "timings.prompt_n" if prefill is not None else None,
              "server_decode_tps_source": "timings.predicted_n" if decode is not None else None,
              "usage_prefill_tps": fallback_prefill, "usage_decode_tps": fallback_decode,
              "usage_prefill_tps_source": "usage.prompt_tokens" if fallback_prefill is not None else None,
              "usage_decode_tps_source": "usage.completion_tokens_with_server_predicted_ms"
                                         if fallback_decode is not None else None,
              "estimated_decode_tps": estimate, "decode_tps_source": source,
              "estimated_decode_tps_note": ESTIMATE_NOTE}
    return record, (start, parsed["first"], parsed["last"], parsed["end"])

def parallel_metrics(records, timings):
    comp = [record.get("usage", {}).get("completion_tokens") for record in records]
    total = sum(comp) if all(type(value) is int and value >= 0 for value in comp) else None
    starts, firsts, lasts, ends = (list(group) for group in zip(*timings))
    batch_wall = max(ends) - min(starts)
    overlap = max(0.0, min(lasts) - max(firsts)) if all(value is not None for value in firsts + lasts) else None
    return {"requests": len(records), "batch_wall_seconds": batch_wall, "total_completion_tokens": total,
            "request_wall_aggregate_tps": total / batch_wall if total is not None and batch_wall > 0 else None,
            "request_wall_aggregate_tps_scope": AGG_SCOPE,
            "overlap_seconds": overlap, "overlap_definition": OVERLAP_DEF,
            "active_window_aggregate_tps": None,
            "active_window_aggregate_tps_unavailable_reason":
                "semantic event timing does not provide actual token counters between the first and last events"}

def _median(values):
    valid = [value for value in values if _number(value) is not None]
    return (statistics.median(valid), len(valid)) if valid else (None, 0)

def summarize(records):
    values = {"median_time_to_first_semantic_seconds": ([r.get("time_to_first_semantic_seconds") for r in records],
                                                        "time_to_first_semantic_sample_count"),
              "median_request_wall_seconds": ([r.get("request_wall_seconds") for r in records],
                                              "request_wall_sample_count"),
              "median_server_decode_tps": ([r.get("server_decode_tps") for r in records],
                                           "server_decode_sample_count"),
              "median_usage_decode_tps": ([r.get("usage_decode_tps") for r in records],
                                          "usage_decode_sample_count"),
              "median_estimated_decode_tps": ([r.get("estimated_decode_tps") for r in records],
                                              "estimated_decode_sample_count"),
              "median_prompt_tokens": ([r.get("usage", {}).get("prompt_tokens") for r in records],
                                       "prompt_token_sample_count"),
              "median_completion_tokens": ([r.get("usage", {}).get("completion_tokens") for r in records],
                                           "completion_token_sample_count")}
    summary = {"sample_count": len(records)}
    for median_key, (candidates, count_key) in values.items():
        summary[median_key], summary[count_key] = _median(candidates)
    return summary

def _run_concurrent(client, fixtures, args, clock, reasoning_effort=None):
    if reasoning_effort is None:
        reasoning_effort = _requested_reasoning_effort(client, args)
    barrier = threading.Barrier(4)

    def worker(index):
        barrier.wait(timeout=args.timeout)
        record, timing = measure_request(client, args.model, fixtures["concurrent"][index],
                                         args.output_tokens, SEED_BASE + index, clock,
                                         reasoning_effort=reasoning_effort)
        return dict(record, phase="concurrent", index=index), timing

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [future.result() for future in [pool.submit(worker, index) for index in range(4)]]
    records = [record for record, _ in results]
    metrics = parallel_metrics(records, [timing for _, timing in results])
    metrics.update(rounds=1, samples=records, summary=summarize(records))
    return metrics

def run_screen(client, fixtures, args, clock=time.monotonic, report=None):
    reasoning_effort = _requested_reasoning_effort(client, args)
    short = []
    for index in range(args.samples):
        record, _ = measure_request(client, args.model, fixtures["short"], args.output_tokens,
                                    SEED_BASE + index, clock, reasoning_effort=reasoning_effort)
        short.append(dict(record, phase="short", index=index))
    short_result = {"samples_requested": args.samples, "samples": short, "summary": summarize(short)}
    if report is not None:
        report["short"] = short_result
    medium_record, _ = measure_request(client, args.model, fixtures["medium"], args.output_tokens,
                                       SEED_BASE, clock, reasoning_effort=reasoning_effort)
    medium = [dict(medium_record, phase="medium", index=0)]
    medium_result = {"samples_requested": 1, "samples": medium, "summary": summarize(medium)}
    if report is not None:
        report["medium"] = medium_result
    concurrent = _run_concurrent(client, fixtures, args, clock, reasoning_effort)
    if report is not None:
        report["concurrent"] = concurrent
    return short_result, medium_result, concurrent

def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1", help="OpenAI-compatible endpoint")
    parser.add_argument("--model", default="inkling-2-mini", help="served model id")
    parser.add_argument("--label", help="safe identifier recorded in the report")
    parser.add_argument("--output", help="new JSON report path; existing paths are refused")
    parser.add_argument("--samples", type=int, default=2, help="sequential short samples")
    parser.add_argument("--output-tokens", type=int, default=256, help="max_tokens per request")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=DEFAULT_REASONING_EFFORT,
                        help="reasoning effort forwarded in both request payload fields")
    parser.add_argument("--timeout", type=float, default=300, help="bounded per-request read timeout")
    parser.add_argument("--prompt-file", help="frozen fixtures JSON from --write-prompts")
    parser.add_argument("--write-prompts", metavar="PATH", help="write frozen fixtures offline and exit")
    args = parser.parse_args(argv)
    if args.write_prompts and args.prompt_file:
        parser.error("--write-prompts cannot be combined with --prompt-file")
    if not args.write_prompts:
        if not args.label or not args.output:
            parser.error("--label and --output are required unless --write-prompts is used")
        if args.samples < 1 or args.output_tokens < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("--samples and --output-tokens must be positive; --timeout must be positive and finite")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.label):
            parser.error("--label must be a safe identifier")
        if not args.model or any(ord(char) < 32 or ord(char) == 127 for char in args.model):
            parser.error("--model must be a non-empty single-line name")
    return args

def _fixture_summary(fixtures):
    def one(entry):
        return {key: entry[key] for key in FIELDS[2:]}
    return {"short": one(fixtures["short"]), "medium": one(fixtures["medium"]),
            "concurrent": [one(entry) for entry in fixtures["concurrent"]]}

def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except FileExistsError:
        raise BenchmarkError("output path already exists") from None
    except (OSError, ValueError):
        raise BenchmarkError("unable to write report") from None

def main(argv=None):
    args = arguments(argv)
    if args.write_prompts:
        try:
            write_prompt_file(args.write_prompts)
        except BenchmarkError:
            print("FAIL: unable to write frozen prompt fixtures")
            return 1
        print("WROTE: frozen short-screen prompt fixtures")
        return 0
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        print("FAIL: output path already exists")
        return 1
    report = {"schema_version": 1, "tool": "benchmark-inkling", "screen_only": True, "qualification": False,
              "screen_only_note": "short deterministic screen with small sample counts; medians are descriptive "
                                  "and are not a qualification or SLA",
              "label": args.label, "model": args.model, "base_url": None, "prompt_source": None,
              "requested_reasoning_effort": args.reasoning_effort,
              "fixtures": None, "short": None, "medium": None, "concurrent": None, "passed": False,
              "settings": {"max_tokens": args.output_tokens, "temperature": 0, "seed_base": SEED_BASE,
                           "reasoning_effort": args.reasoning_effort,
                           "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
                           "stream": True, "stream_options": {"include_usage": True},
                           "cache_prompt": False, "timeout_seconds": args.timeout,
                           "completion_token_scope": COMPLETION_SCOPE}}
    try:
        if args.prompt_file:
            fixtures, file_hash = read_prompt_file(args.prompt_file)
            report["prompt_source"] = {"source": "file", "file_sha256": file_hash}
        else:
            fixtures = build_fixtures()
            report["prompt_source"] = {"source": "generated", "fixture_version": FIXTURE_VERSION}
        report["fixtures"] = _fixture_summary(fixtures)
        report["base_url"] = validate_base_url(args.base_url)
        client = Client(report["base_url"], load_api_key(), args.timeout, args.reasoning_effort)
        run_screen(client, fixtures, args, report=report)
        report["passed"] = True
        status = 0
    except BenchmarkError as exc:
        report["error"] = str(exc)
        status = 1
    except Exception:
        report["error"] = "unexpected benchmark failure"
        status = 1
    try:
        _write_report(args.output, report)
    except BenchmarkError:
        print("FAIL: unable to save report")
        return 1
    print("PASS: short screen complete" if status == 0 else "FAIL: short screen failed")
    return status

if __name__ == "__main__":
    raise SystemExit(main())
