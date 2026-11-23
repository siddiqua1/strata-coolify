#!/usr/bin/env python3
"""Cross-test: Strata engine vs the qualified llama.cpp deployment.

Measures, on identical prompts, real streaming TTFT and decode rates at one
and two concurrent streams, then walks the context window up while recording
VRAM. Writes JSON so results are auditable rather than transcribed by hand.

    python3 experiments/inkling/cross-test-strata.py --base-url http://127.0.0.1:18081/v1
"""
import argparse
import concurrent.futures
import json
import random
import time
import urllib.request
from pathlib import Path

VRAM = Path('/sys/class/drm/card1/device/mem_info_vram_used')


def vram_gib():
    return round(int(VRAM.read_text()) / 2 ** 30, 3)


def make_prompt(tokens, seed):
    """A deterministic, needle-carrying filler document of roughly `tokens`."""
    rng = random.Random(seed)
    needle = 'NEEDLE-%032x' % rng.getrandbits(128)
    head = ('Record the token below. It is the only value you must return.\n'
            'EXACT NEEDLE: "' + needle + '"\nEND NEEDLE\n\n<archive>\n')
    tail = ('\n</archive>\nReturn ONLY a JSON array containing the exact needle value above.\n')
    lines, size = [], 0
    while size < tokens * 2.55:
        line = 'record-%08d-%016x: ordinary archive entry.\n' % (len(lines), rng.getrandbits(64))
        lines.append(line)
        size += len(line)
    return head + ''.join(lines) + tail, needle


def stream(prompt, max_tokens, model, timeout):
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
                       'stream_options': {'include_usage': True}}).encode()
    req = urllib.request.Request(args.base_url + '/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json',
                                          'Accept': 'text/event-stream'})
    start = time.monotonic()
    first = None
    frames = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            value = json.loads(data)
            if isinstance(value.get('usage'), dict):
                usage = value['usage']
            for choice in value.get('choices', []):
                delta = choice.get('delta', {})
                if first is None and isinstance(delta, dict) and any(
                        isinstance(delta.get(k), str) and delta[k] for k in ('content', 'reasoning_content')):
                    first = time.monotonic() - start
            frames += 1
    total = time.monotonic() - start
    completion = (usage or {}).get('completion_tokens')
    decode = None
    if first is not None and completion and total > first:
        decode = completion / (total - first)
    return {'ttft_seconds': first, 'wall_seconds': total, 'sse_frames': frames,
            'completion_tokens': completion, 'decode_tokens_per_second': decode,
            'usage': usage}


def main():
    global args
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:18081/v1')
    parser.add_argument('--model', default='inkling-2-mini-sq-10')
    parser.add_argument('--output', required=True)
    parser.add_argument('--timeout', type=float, default=21600)
    parser.add_argument('--max-gen', type=int, default=128)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit('refusing to overwrite an existing cross-test')
    report = {'base_url': args.base_url, 'model': args.model, 'stages': []}

    def stage(name, **kw):
        row = {'stage': name, **kw, 'vram_gib': vram_gib()}
        report['stages'].append(row)
        print(json.dumps(row), flush=True)

    # 1. Single stream, short prompt: the cleanest decode number.
    prompt, needle = make_prompt(2048, 1)
    stage('single-2k', **stream(prompt, args.max_gen, args.model, args.timeout))

    # 2. Two concurrent streams of the same length.
    prompts = [make_prompt(2048, seed)[0] for seed in (2, 3)]
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: stream(p, args.max_gen, args.model, args.timeout), prompts))
    wall = time.monotonic() - started
    stage('dual-2k', batch_wall_seconds=wall,
          streams=[{'ttft_seconds': r['ttft_seconds'], 'completion_tokens': r['completion_tokens'],
                    'decode_tokens_per_second': r['decode_tokens_per_second']} for r in results],
          aggregate_decode_tokens_per_second=(
              sum(r['completion_tokens'] for r in results) / wall
              if all(r['completion_tokens'] for r in results) else None))

    # 3. Context ladder: prefill cost and VRAM as the window fills.
    for tokens in (32768, 65536, 131072, 262144):
        prompt, needle = make_prompt(tokens, 100 + tokens)
        try:
            result = stream(prompt, 64, args.model, args.timeout)
        except Exception as exc:  # a refused allocation is a result, not a crash
            stage(f'context-{tokens}', failed=True, error=type(exc).__name__)
            break
        stage(f'context-{tokens}', needle=needle, **result)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
