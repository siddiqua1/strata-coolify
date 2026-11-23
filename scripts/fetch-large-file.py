#!/usr/bin/env python3
"""Parallel, resumable, checksum-verified download for large single files.

A single HTTPS connection to a CDN is often throttled per-connection, while
many ranged connections are not. This fetches fixed-size ranges concurrently
into a preallocated file, then verifies the whole-file SHA256 before publishing.

    python3 scripts/fetch-large-file.py URL OUT --sha256 HEX [--bytes N]

Exit codes: 0 verified, 1 failed (partial file preserved for resume).
"""
import argparse
import concurrent.futures
import hashlib
import os
import sys
import threading
import time
import urllib.error
import urllib.request

BUFFER = 1 << 20
UA = 'inkling-qualification/1.0'


def remote_size(url, opener):
    req = urllib.request.Request(url, headers={'Range': 'bytes=0-0', 'User-Agent': UA})
    with opener(req, timeout=60) as response:
        content_range = response.headers.get('Content-Range', '')
        response.read(1)
    if response.status != 206 or '/' not in content_range:
        raise SystemExit('server does not advertise ranges; refusing a blind parallel fetch')
    return int(content_range.rsplit('/', 1)[1])


def fetch(url, path, size, chunk, workers, opener, log, prefix=0):
    """Fetch [prefix, size). Bytes before `prefix` are trusted only because the
    caller proved them contiguous (a single sequential download that was cut
    short); the final whole-file SHA256 re-checks every byte anyway."""
    lock = threading.Lock()
    done = [0]

    def worker(start):
        end = min(start + chunk, size) - 1
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={
                    'Range': f'bytes={start}-{end}', 'User-Agent': UA,
                    'Accept-Encoding': 'identity'})
                with opener(req, timeout=120) as response:
                    if response.status != 206:
                        raise RuntimeError(f'unexpected status {response.status}')
                    expected = f'bytes {start}-{end}/{size}'
                    if response.headers.get('Content-Range') != expected:
                        raise RuntimeError('server returned a different range')
                    position = start
                    with open(path, 'r+b') as handle:
                        while position <= end:
                            data = response.read(min(BUFFER, end - position + 1))
                            if not data:
                                raise RuntimeError('truncated range body')
                            handle.seek(position)
                            handle.write(data)
                            position += len(data)
                            with lock:
                                done[0] += len(data)
                    return
            except (urllib.error.URLError, OSError, RuntimeError) as exc:
                if attempt == 3:
                    raise
                log(f'range {start}: {type(exc).__name__}; retrying')
                time.sleep(2 ** attempt)

    ranges = list(range(prefix, size, chunk))
    with open(path, 'r+b') as handle:
        handle.truncate(size)
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, start) for start in ranges]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
                elapsed = time.monotonic() - started
                rate = done[0] / elapsed / 1e6 if elapsed else 0
                log(f'{done[0] / 1e6:.0f}/{size / 1e6:.0f} MB at {rate:.1f} MB/s')
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def verify(path, size, sha256):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while data := handle.read(BUFFER * 8):
            digest.update(data)
    if os.path.getsize(path) != size or digest.hexdigest() != sha256:
        raise SystemExit('SHA256 mismatch; partial file preserved, nothing published')
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('output')
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--bytes', type=int)
    parser.add_argument('--chunk-mib', type=int, default=16)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume-prefix', type=int, default=0,
                        help='bytes already contiguous on disk from a cut-off sequential fetch')
    args = parser.parse_args()
    opener = urllib.request.urlopen
    size = args.bytes or remote_size(args.url, opener)
    path = args.output + '.part'
    print(f'{size} bytes -> {path}', flush=True)
    prefix = args.resume_prefix
    if prefix:
        if not os.path.exists(path) or os.path.getsize(path) != prefix:
            raise SystemExit('resume prefix does not match the partial file on disk')
        print(f'resuming after {prefix} contiguous bytes', flush=True)
    fetch(args.url, path, size, args.chunk_mib << 20, args.workers, opener, print, prefix)
    digest = verify(path, size, args.sha256)
    os.replace(path, args.output)
    directory = os.path.dirname(os.path.abspath(args.output))
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f'verified {digest}; published {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
