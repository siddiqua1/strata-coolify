#!/usr/bin/env python3
"""Measure a running Qwen4 Strata endpoint: c1 decode, cold prefill, one needle.

Engine-agnostic, stdlib only, and the same fixed panel the hill-climb used, so
an A/B can compare a Loop run against a stock run on identical text.  Token
counts come from the server's own ``usage``, never from streamed chunks.

    API_KEY=... python3 bench-loop.py --label e27-loop-t3 \
        --base-url http://127.0.0.1:18081/v1 --reps 6 \
        --output experiments/qwen4-strata/results/e27-loop-t3.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.request

PROMPT = ("Write a Python implementation of an LRU cache with O(1) get and put, "
          "with docstrings and tests.")
NEEDLE_KEY = "orchid-7f3c91"
FILLER = ("The harbour record lists the tide, the wind, and the number of boats "
          "that left before dawn. Nothing in it is unusual, and the archivist "
          "copied it without comment. ")


def post(url, bearer, body, stream):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {bearer}",
                 **({"Accept": "text/event-stream"} if stream else {})})
    return urllib.request.urlopen(request, timeout=1800)


def stream_once(base, bearer, body):
    """(ttft_s, decode_s, content, reasoning, usage) for one streamed completion.

    The Qwen4 template emits ``reasoning_content`` before ``content``, so both
    count as generated tokens (the server's ``completion_tokens`` does the
    same).  ``stream_options.include_usage`` makes the last event carry the
    server's own counts.
    """
    started = time.perf_counter()
    first = None
    content, reasoning, usage = [], [], {}
    body = dict(body, stream_options={"include_usage": True})
    with post(base + "/chat/completions", bearer, body, True) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece_c = delta.get("content") or ""
            piece_r = delta.get("reasoning_content") or ""
            if piece_c or piece_r:
                if first is None:
                    first = time.perf_counter()
                content.append(piece_c)
                reasoning.append(piece_r)
    ended = time.perf_counter()
    if first is None:
        raise RuntimeError("no streamed content")
    return (first - started, ended - first, "".join(content), "".join(reasoning), usage)


def completion(base, bearer, body):
    """Non-streamed completion: (elapsed_s, content, reasoning, usage)."""
    started = time.perf_counter()
    message = {}
    with post(base + "/chat/completions", bearer, dict(body, stream=False), False) as response:
        payload = json.loads(response.read())
    message = (payload.get("choices") or [{}])[0].get("message") or {}
    return (time.perf_counter() - started, message.get("content") or "",
            message.get("reasoning_content") or "", payload.get("usage") or {})


def context_document(tokens):
    """A document of roughly *tokens* tokens with the key in the middle."""
    words = max(1, int(tokens * 0.74))
    filler = FILLER.split()
    body = [filler[i % len(filler)] for i in range(words)]
    mid = len(body) // 2
    body[mid:mid] = [f"The reference key is {NEEDLE_KEY}."]
    return " ".join(body)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--label", required=True)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--reply-tokens", type=int, default=256)
    parser.add_argument("--prefill-lengths", default="4096,32768")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    bearer = os.environ.get("API_KEY") or ""
    if not bearer:
        print("bench-loop: API_KEY is not set", file=sys.stderr)
        return 2
    base = args.base_url.rstrip("/")
    model = args.model
    rng = random.Random(20261205)
    record = {"label": args.label, "base_url": base, "model": model,
              "reps": args.reps, "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # c1 decode: fixed panel, greedy, one warm-up discarded.
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": args.reply_tokens, "temperature": 0, "stream": True}
    # One non-streamed reference gives the token count when the server does not
    # echo usage in the stream; greedy output length is stable, so it applies.
    _, reference_text, _, reference_usage = completion(
        base, bearer, dict(body, stream=False))
    record["reference_usage"] = reference_usage
    reference_tokens = int((reference_usage or {}).get("completion_tokens") or 0) or None
    samples, texts = [], []
    for index in range(args.reps + 1):
        ttft, decode, text, reasoning, usage = stream_once(base, bearer, body)
        if index == 0:
            record["usage_example"] = usage
            continue
        completion_tokens = int((usage or {}).get("completion_tokens") or 0) or reference_tokens
        if completion_tokens and completion_tokens > 1:
            rate = (completion_tokens - 1) / max(decode, 1e-9)
        else:
            rate = None
        samples.append({"ttft_s": round(ttft, 4),
                        "decode_s": round(decode, 4),
                        "completion_tokens": completion_tokens,
                        "decode_tok_s": None if rate is None else round(rate, 2)})
        texts.append(text)
    rates = [s["decode_tok_s"] for s in samples if s["decode_tok_s"]]
    record["c1"] = {"samples": samples,
                    "median_decode_tok_s": round(statistics.median(rates), 2) if rates else None,
                    "median_ttft_s": round(statistics.median([s["ttft_s"] for s in samples]), 4),
                    "distinct_outputs": len({t.strip() for t in texts})}

    # Cold prefill: a unique nonce guarantees no prefix-cache hit.
    prefill = []
    for length in [int(x) for x in args.prefill_lengths.split(",") if x.strip()]:
        nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(10))
        document = f"Session {nonce}. " + context_document(length)
        query = ({"model": model,
                  "messages": [{"role": "user",
                                "content": document + "\n\nReply with only the reference key."}],
                  "max_tokens": 32, "temperature": 0, "stream": True})
        ttft, decode, text, reasoning, usage = stream_once(base, bearer, query)
        prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
        prefill.append({"target_tokens": length, "prompt_tokens": prompt_tokens,
                        "ttft_s": round(ttft, 3),
                        "prefill_tok_s": round(prompt_tokens / ttft, 1) if ttft else None,
                        "answer": (text or reasoning).strip()[:96]})
    record["prefill"] = prefill

    # One needle at the shortest prefill length (2x checks: key present).
    found = [entry for entry in prefill if NEEDLE_KEY in entry["answer"]]
    record["needle"] = {"key": NEEDLE_KEY,
                        "documents": len(prefill),
                        "found": len(found),
                        "exact": len(found) == len(prefill)}

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({k: record[k] for k in ("label", "c1", "needle")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
