#!/usr/bin/env python3
"""Verified, resumable Linux range downloader. Never run alongside an untracked writer.

The canonical filename stays absent until verification. A .parallel.part file is
usable only with its matching JSONL journal; its apparent length proves nothing.
Only an explicitly identified curl may be stopped, after a write-permission probe.
"""
import argparse
import concurrent.futures
import ctypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import select
import signal
import socket
import stat
import threading
import time
import urllib.error
import urllib.request


MODELS = {
    'q3': {
        'filename': 'Inkling-2-Mini-UD-Q3_K_XL.gguf',
        'size': 13631778016,
        'sha256': 'f72f396d1b479b14d76346df80baa449c8b1f399653bff38fa4764b359a40048',
        'url': 'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/'
               'ae9327c5fbc7333116ba32eee78bb5d2bbefae4f/Inkling-2-Mini-UD-Q3_K_XL.gguf',
    },
}
BUFFER = 1024 * 1024


class DownloadError(Exception):
    pass


def checked_path(path, directory):
    """Check the absolute, resolved intent immediately before filesystem mutation."""
    path, directory = Path(path), Path(directory)
    if (not path.is_absolute() or path.parent != directory or path.is_symlink()
            or path.resolve() != path or directory.resolve(strict=True) != directory):
        raise DownloadError('unsafe or symlink path')
    return path


def rename_absent(source, destination, directory, source_fd=None):
    """Linux atomic no-clobber rename (a precheck alone would have a TOCTOU race)."""
    source = checked_path(source, directory)
    destination = checked_path(destination, directory)
    if source_fd is not None and not os.path.samestat(
            os.fstat(source_fd), source.stat(follow_symlinks=False)):
        raise DownloadError('source path no longer matches the opened file')
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                       ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        raise OSError(ctypes.get_errno(), 'no-clobber rename failed')
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def open_regular(path, flags, directory):
    checked_path(path, directory)
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise DownloadError('expected regular file')
    return fd


def curl_matches(args, target, url):
    """Recognize only a small, download-only curl grammar; unknown forms fail closed.

    Never infer writer identity from argv membership: the target could instead be
    an upload source or referer, and the URL could be an option's argument.
    """
    args = list(args)
    if args and args[-1] == b'':
        args.pop()  # /proc cmdline has one trailing NUL, not an empty argument.
    if not args or os.path.basename(args[0]) != b'curl':
        return False
    outputs, urls = [], []
    index = 1
    flags = {b'--fail', b'--location', b'--silent', b'--show-error'}
    while index < len(args):
        token = args[index]
        index += 1
        if token == url.encode():
            urls.append(token)
            continue
        if token in flags or (token.startswith(b'-') and len(token) > 1
                              and all(char in b'fLsS' for char in token[1:])):
            continue
        if token == b'--':
            urls.extend(args[index:])
            break
        option, separator, value = token.partition(b'=')
        if token in (b'-o', b'--output', b'--retry', b'-C', b'--continue-at'):
            if index == len(args):
                return False
            option, value = token, args[index]
            index += 1
        elif token.startswith(b'-o') and len(token) > 2:
            option, value = b'-o', token[2:]
        elif not separator or option not in (b'--output', b'--retry', b'--continue-at'):
            return False
        if option in (b'-o', b'--output'):
            outputs.append(value)
        elif option == b'--retry':
            if not value.isdigit():
                return False
        elif option in (b'-C', b'--continue-at'):
            if value != b'-' and not value.isdigit():
                return False
    return outputs == [os.fsencode(target)] and urls == [url.encode()]


def discover_curl(target, url, proc_root=Path('/proc')):
    """Inspect curl argv only, and require one unambiguous exact target/URL match."""
    matches = []
    for process in proc_root.iterdir():
        if not process.name.isdecimal():
            continue
        try:
            if (process / 'comm').read_text().strip() != 'curl':
                continue
            args = (process / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue  # A process may exit while /proc is being enumerated.
        if curl_matches(args, target, url):
            matches.append(int(process.name))
    if len(matches) != 1:
        raise DownloadError('curl discovery requires exactly one matching writer; '
                            f'found {len(matches)}')
    return matches[0]


def stop_curl(pid, target, url):
    """Pin identity before inspection, signal via pidfd, and wait at most 5 seconds."""
    if pid <= 0:
        raise DownloadError('invalid curl PID')
    pidfd = os.pidfd_open(pid)
    try:
        args = Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\0')
        if not curl_matches(args, target, url):
            raise DownloadError('PID is not curl with the exact target and public URL')
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        if not select.select([pidfd], [], [], 5)[0]:
            raise DownloadError('curl did not exit within 5 seconds; no SIGKILL sent')
    finally:
        os.close(pidfd)


def boundaries(prefix, size, chunk):
    return [[start, min(start + chunk, size) - 1]
            for start in range(prefix, size, chunk)]


def load_journal(path, model, chunk, part_size):
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or not isinstance(rows[0], dict):
        raise DownloadError('missing journal header')
    header = rows[0]
    prefix = header.get('prefix')
    if type(prefix) is not int or not 0 <= prefix <= model['size']:
        raise DownloadError('invalid journal prefix')
    expected = {'version': 1, 'size': model['size'], 'sha256': model['sha256'],
                'prefix': prefix, 'chunk': chunk,
                'ranges': boundaries(prefix, model['size'], chunk)}
    if (header != expected or part_size < prefix or part_size > model['size']
            or any(type(header.get(key)) is not int for key in ('version', 'size', 'chunk'))
            or any(type(n) is not int for pair in header.get('ranges', []) for n in pair)):
        raise DownloadError('conflicting journal or part size')
    completed = set()
    for row in rows[1:]:
        if not isinstance(row, dict) or set(row) != {'complete'}:
            raise DownloadError('invalid journal record')
        pair = row['complete']
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(n) is not int for n in pair)
                or pair not in expected['ranges'] or tuple(pair) in completed
                or pair[1] >= part_size):
            raise DownloadError('invalid completed range')
        completed.add(tuple(pair))
    return header, completed


def fetch_chunk(fd, model, start, end, opener=urllib.request.urlopen):
    request = urllib.request.Request(model['url'], headers={
        'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
    for attempt in range(3):
        try:
            with opener(request, timeout=60) as response:
                if (response.status != 206 or response.headers.get('Content-Range')
                        != f'bytes {start}-{end}/{model["size"]}'
                        or response.headers.get('Content-Encoding', 'identity') != 'identity'):
                    raise DownloadError('server did not honor the exact byte range')
                position = start
                while position <= end:
                    data = response.read(min(BUFFER, end - position + 1))
                    if not data:
                        raise DownloadError('truncated range body')
                    if len(data) > end - position + 1:
                        raise DownloadError('oversized range body')
                    view = memoryview(data)
                    while view:
                        count = os.pwrite(fd, view, position)
                        if count <= 0:
                            raise DownloadError('short payload write')
                        position += count
                        view = view[count:]
                if response.read(1):
                    raise DownloadError('oversized range body')
            return
        except urllib.error.HTTPError as exc:
            exc.close()
            if not 500 <= exc.code <= 599 or attempt == 2:
                raise DownloadError(f'HTTP {exc.code}; stopping without further retries') from None
        except http.client.HTTPException:
            raise DownloadError('invalid or truncated HTTP response') from None
        except (urllib.error.URLError, socket.timeout, ConnectionError) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if not isinstance(reason, (OSError, socket.timeout)) or attempt == 2:
                raise DownloadError('network range request failed') from None
        time.sleep(2 ** attempt)


def verify_payload(fd, model):
    before = os.fstat(fd)
    digest = hashlib.sha256()
    with os.fdopen(os.dup(fd), 'rb') as stream:
        stream.seek(0)
        while data := stream.read(BUFFER):
            digest.update(data)
    after = os.fstat(fd)
    if (before.st_size != model['size'] or after.st_size != model['size']
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
            or digest.hexdigest() != model['sha256']):
        raise DownloadError('SHA256 mismatch or file changed during verification; files preserved')


def verify_existing(final, model, directory, log):
    """An existing canonical model is success only after readonly verification."""
    fd = open_regular(final, os.O_RDONLY, directory)
    try:
        verify_payload(fd, model)
        checked_path(final, directory)
        if not os.path.samestat(os.fstat(fd), final.stat(follow_symlinks=False)):
            raise DownloadError('canonical file changed during verification')
    finally:
        os.close(fd)
    log('SHA256 verified; existing canonical model preserved')


def download(model, directory, workers=8, chunk=64 * 2**20, stop_pid=None,
             opener=urllib.request.urlopen, log=print, stop_current_curl=False):
    if stop_pid is not None and stop_current_curl:
        raise DownloadError('explicit PID and curl discovery are mutually exclusive')
    if workers < 1 or chunk < 1:
        raise DownloadError('workers and chunk size must be positive')
    directory = Path(directory).absolute()
    if directory.is_symlink() or directory.resolve(strict=True) != directory:
        raise DownloadError('directory must be a resolved, non-symlink path')
    name = model['filename']
    if Path(name).name != name or name in ('', '.', '..'):
        raise DownloadError('invalid model filename')
    final = directory / name
    part = directory / (name + '.parallel.part')
    journal = directory / (name + '.parallel.jsonl')
    for path in (final, part, journal):
        checked_path(path, directory)
    if final.exists() and final.stat().st_size == model['size']:
        verify_existing(final, model, directory, log)
        return
    fd = journal_fd = None
    try:
        if final.exists():
            if part.exists() or journal.exists():
                raise DownloadError('canonical partial conflicts with existing parallel state')
            if stop_pid is None and not stop_current_curl:
                raise DownloadError('canonical partial requires an explicit curl PID or '
                                    '--stop-current-curl for safe handoff')
            # This r+b-equivalent open must precede ALL process inspection/signals.
            fd = open_regular(final, os.O_RDWR, directory)
            if os.fstat(fd).st_size == model['size']:
                verify_existing(final, model, directory, log)
                return
            if os.fstat(fd).st_size > model['size']:
                raise DownloadError('canonical file exceeds expected size')
            if stop_current_curl:
                stop_pid = discover_curl(final, model['url'])
            stop_curl(stop_pid, final, model['url'])
            prefix = os.fstat(fd).st_size  # curl may have grown during handoff
            if prefix == model['size']:
                verify_existing(final, model, directory, log)
                return
            if prefix > model['size']:
                raise DownloadError('canonical file exceeds expected size')
            rename_absent(final, part, directory, fd)
        elif part.exists():
            if stop_pid is not None or stop_current_curl:
                raise DownloadError('cannot hand off curl without its canonical target')
            if not journal.exists():
                raise DownloadError('part without journal; manual recovery required')
            fd = open_regular(part, os.O_RDWR, directory)
        else:
            if stop_pid is not None or stop_current_curl or journal.exists():
                raise DownloadError('PID or journal without its canonical/part file')
            fd = open_regular(part, os.O_RDWR | os.O_CREAT | os.O_EXCL, directory)
            prefix = 0
        if journal.exists():
            header, completed = load_journal(journal, model, chunk, os.fstat(fd).st_size)
            journal_fd = open_regular(journal, os.O_WRONLY | os.O_APPEND, directory)
        else:
            header = {'version': 1, 'size': model['size'], 'sha256': model['sha256'],
                      'prefix': prefix, 'chunk': chunk,
                      'ranges': boundaries(prefix, model['size'], chunk)}
            completed = set()
            journal_fd = open_regular(journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL, directory)
            write_record(journal_fd, header)
        lock = threading.Lock()
        failed = threading.Event()

        def worker(pair):
            if failed.is_set():
                return
            start, end = pair
            try:
                fetch_chunk(fd, model, start, end, opener)
                # A durable completed record must never get ahead of durable payload.
                with lock:
                    os.fsync(fd)
                    write_record(journal_fd, {'complete': pair})
                    log(f'completed bytes {start}-{end} of {model["size"]}')
            except BaseException:
                failed.set()  # In particular, queued work must not hammer after HTTP 429.
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, pair) for pair in header['ranges']
                       if tuple(pair) not in completed]
            try:
                for future in concurrent.futures.as_completed(futures):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        os.fsync(fd)
        verify_payload(fd, model)
        rename_absent(part, final, directory, fd)
        log('SHA256 verified; model atomically published')
    finally:
        for opened in (journal_fd, fd):
            if opened is not None:
                os.close(opened)


def write_record(fd, row):
    data = memoryview((json.dumps(row, separators=(',', ':')) + '\n').encode())
    while data:
        count = os.write(fd, data)
        if count <= 0:
            raise DownloadError('short journal write')
        data = data[count:]
    os.fsync(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='q3')
    parser.add_argument('--directory', default='/mnt/hdd/models/inkling-2-mini')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--chunk-mib', type=int, default=64)
    handoff = parser.add_mutually_exclusive_group()
    handoff.add_argument('--stop-curl-pid', type=int)
    handoff.add_argument('--stop-current-curl', action='store_true',
                         help='after permission probe, discover one exact curl writer in /proc')
    args = parser.parse_args(argv)
    try:
        download(MODELS[args.model], args.directory, args.workers,
                 args.chunk_mib * 2**20, args.stop_curl_pid,
                 stop_current_curl=args.stop_current_curl)
    except DownloadError as exc:
        # These messages are constructed internally without URLs, headers or bodies.
        print(f'Download stopped: {exc}; existing files preserved.')
        return 1
    except (OSError, ValueError, AttributeError) as exc:
        # Do not echo external exception details that may contain signed URLs.
        print(f'Download stopped ({type(exc).__name__}); existing files preserved. '
              'Check permissions, PID, range support, journal and checksum.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
