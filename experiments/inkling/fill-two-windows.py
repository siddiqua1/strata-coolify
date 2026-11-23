#!/usr/bin/env python3
"""Fill both Strata windows concurrently and report prefill/decode/needle."""
import concurrent.futures
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

URL = 'http://127.0.0.1:18081/v1/chat/completions'
MODEL = 'inkling-2-mini-sq-10'
VRAM = Path('/sys/class/drm/card1/device/mem_info_vram_used')


def vram():
    return round(int(VRAM.read_text()) / 2 ** 30, 2)


def make(tokens, seed):
    rng = random.Random(seed)
    needle = 'NEEDLE-%032x' % rng.getrandbits(128)
    head = 'Read the archive.\nEXACT NEEDLE: "' + needle + '"\nEND NEEDLE\n<archive>\n'
    tail = '\n</archive>\nReturn ONLY a JSON array with the exact needle value.\n'
    lines, size = [], 0
    while size < tokens * 2.55:
        line = 'record-%08d-%016x: ordinary archive entry.\n' % (len(lines), rng.getrandbits(64))
        lines.append(line)
        size += len(line)
    return head + ''.join(lines) + tail, needle


def run(seed, tokens):
    prompt, needle = make(tokens, seed)
    body = json.dumps({'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}],
                       'max_tokens': 48, 'temperature': 0, 'stream': True,
                       'stream_options': {'include_usage': True}}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    start = time.monotonic()
    first = None
    usage = None
    text = []
    try:
        with urllib.request.urlopen(req, timeout=5400) as response:
            for raw in response:
                line = raw.decode().strip()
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
                    if first is None and any(isinstance(delta.get(k), str) and delta[k]
                                             for k in ('content', 'reasoning_content')):
                        first = time.monotonic() - start
                    if isinstance(delta.get('content'), str):
                        text.append(delta['content'])
        total = time.monotonic() - start
        prompt_tokens = (usage or {}).get('prompt_tokens') or 0
        completion = (usage or {}).get('completion_tokens') or 0
        return {'ok': True, 'prompt_tokens': prompt_tokens, 'ttft_s': round(first or -1, 1),
                'prefill_tps': round(prompt_tokens / (first or 1), 1),
                'decode_tps': round(completion / max(total - (first or 0), 0.01), 1),
                'needle_ok': needle in ''.join(text), 'vram_gib': vram()}
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}:{getattr(exc, "code", "")}',
                'wall_s': round(time.monotonic() - start, 1), 'vram_gib': vram()}


if __name__ == '__main__':
    tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda s: run(s, tokens), (21, 22)))
    print('BATCH_WALL', round(time.monotonic() - start, 1))
    for index, result in enumerate(results):
        print('SLOT', index, json.dumps(result))
