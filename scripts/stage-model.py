#!/usr/bin/env python3
"""Stage one verified model file without overwriting anything.

Usage: stage-model.py --source ABS --destination ABS --sha256 HEX [--dry-run]
The source is read only; the copy is hashed, fsynced, and published by no-clobber link.
Exit 0 staged, 1 failed, 2 bad arguments.
"""
import argparse, hashlib, math, os, stat, sys, tempfile
from contextlib import suppress

COPY_CHUNK, TEMP_PREFIX, FILE_MODE = 8 << 20, '.stage-model-', 0o600

class UsageError(Exception): pass
class StageError(Exception): pass

def fail(message): print(f'error: {message}', file=sys.stderr)

def check_extension(path, label):
    if os.path.splitext(path)[1].lower() not in ('.strata', '.gguf'): raise UsageError(
        f'{label} must use a model extension (.strata or .gguf)')

def parse_reserve(value):
    if not math.isfinite(value) or value < 0: raise UsageError(
        '--reserve-gib must be finite and non-negative')
    return int(value * (1 << 30))

def source_key(info): return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

def source_unchanged(path, fd, key):
    try: return key == source_key(os.fstat(fd)) == source_key(os.stat(path))
    except OSError: return False

def free_bytes(path):
    """Free bytes on the filesystem holding the nearest existing ancestor."""
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe: break
        probe = parent
    if not os.path.isdir(probe): raise StageError(f'not a directory: {probe!r}')
    info = os.statvfs(probe)
    return info.f_bavail * info.f_frsize

def validate(args):
    source, destination = os.fspath(args.source), os.fspath(args.destination)
    for label, path in (('--source', source), ('--destination', destination)):
        if not os.path.isabs(path):
            raise UsageError(f'{label} must be an absolute path')
        check_extension(path, label)
    if len(args.sha256) != 64 or not set(args.sha256) <= set('0123456789abcdef'):
        raise UsageError('--sha256 must be exactly 64 lowercase hexadecimal characters')
    reserve = parse_reserve(args.reserve_gib)
    try:
        source_info = os.stat(source)
    except FileNotFoundError:
        raise UsageError(f'source does not exist: {source!r}')
    except OSError as exc:
        raise UsageError(f'cannot stat source: {exc.strerror or exc}')
    if not stat.S_ISREG(source_info.st_mode):
        raise UsageError(f'source is not a regular file: {source!r}')
    try:
        destination_info = os.lstat(destination)
    except FileNotFoundError:
        destination_info = None
    if destination_info is not None:
        if stat.S_ISLNK(destination_info.st_mode):
            raise UsageError(f'destination is a symlink; refusing: {destination!r}')
        if not stat.S_ISREG(destination_info.st_mode):
            raise UsageError(f'destination exists and is not a regular file: {destination!r}')
        if os.path.samefile(source, destination):
            raise UsageError('source and destination are the same file')
    return source_info, reserve

def inspect_destination(path):
    """Return (stat, digest) for an existing regular destination, else None."""
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UsageError(f'destination exists and is not a regular file: {path!r}')
        digest = hashlib.sha256()
        while data := os.read(fd, COPY_CHUNK):
            digest.update(data)
        return info, digest.hexdigest()
    finally:
        os.close(fd)

def create_temp(parent):
    fd, path = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix='.tmp', dir=parent)
    try:
        os.fchmod(fd, FILE_MODE)
    except OSError:
        os.close(fd)
        os.unlink(path)
        raise
    return fd, path

def copy_stream(source_fd, temp_fd):
    digest = hashlib.sha256()
    copied = 0
    with os.fdopen(temp_fd, 'wb', closefd=False) as handle:
        while data := os.read(source_fd, COPY_CHUNK):
            handle.write(data)
            digest.update(data)
            copied += len(data)
    return copied, digest.hexdigest()

def cleanup_temp(path, parent, info):
    """Unlink only the temporary file we created in this destination parent."""
    if info is None: return
    intended = os.path.join(os.path.realpath(parent), os.path.basename(path))
    if os.path.realpath(path) != intended: return
    try:
        current = os.lstat(path)
        if (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino) and stat.S_ISREG(
                current.st_mode):
            os.unlink(path)
    except OSError:
        pass

def require_space(parent, need, reserve):
    free = free_bytes(parent)
    if free < need: raise StageError(f'insufficient free space: need={need} free={free} reserve={reserve}')
    return free

def stage(args, source_info, reserve):
    source, destination = os.fspath(args.source), os.fspath(args.destination)
    parent = os.path.dirname(destination)
    if args.dry_run:
        free = require_space(parent, source_info.st_size + reserve, reserve)
        print(f'dry-run: would stage bytes={source_info.st_size} sha256={args.sha256} '
              f'from {args.source!r} to {destination!r} free={free} reserve={reserve}')
        return 0
    existing = inspect_destination(destination)
    if existing is not None:
        info, digest = existing
        if digest == args.sha256:
            print(f'already staged bytes={info.st_size} sha256={digest} at {destination!r}')
            return 0
        raise StageError('destination already exists with a different digest; refusing to overwrite')
    require_space(parent, source_info.st_size + reserve, reserve)
    key = source_key(source_info)
    source_fd = temp_fd = None
    temp_path = temp_info = None
    try:
        source_fd = os.open(source, os.O_RDONLY)
        if not source_unchanged(source, source_fd, key):
            raise StageError('source changed before copy; nothing published')
        os.makedirs(parent, exist_ok=True)
        temp_fd, temp_path = create_temp(parent)
        temp_info = os.fstat(temp_fd)
        copied, digest = copy_stream(source_fd, temp_fd)
        if not source_unchanged(source, source_fd, key):
            raise StageError('source changed during copy; nothing published')
        if copied != source_info.st_size or digest != args.sha256:
            raise StageError('checksum or size mismatch; nothing published')
        os.fsync(temp_fd)
        os.close(temp_fd)
        temp_fd = None
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            raise StageError('destination appeared during copy; refusing to overwrite it')
        print(f'staged bytes={source_info.st_size} sha256={digest} at {destination!r} '
              '(source retained)')
        return 0
    finally:
        for fd in filter(lambda item: item is not None, (temp_fd, source_fd)):
            with suppress(OSError):
                os.close(fd)
        if temp_path is not None:
            cleanup_temp(temp_path, parent, temp_info)

def main(argv=None):
    parser = argparse.ArgumentParser(description='Safely stage one model file.')
    parser.add_argument('--source', required=True, help='absolute source model path')
    parser.add_argument('--destination', required=True, help='absolute destination model path')
    parser.add_argument('--sha256', required=True, help='64 lowercase hex SHA-256 digest')
    parser.add_argument('--reserve-gib', type=float, default=20.0,
                        help='free GiB to leave after the copy (default: 20)')
    parser.add_argument('--dry-run', action='store_true', help='check without writing')
    args = parser.parse_args(argv)
    try:
        source_info, reserve = validate(args)
        return stage(args, source_info, reserve)
    except (UsageError, StageError) as exc:
        fail(str(exc)); return 2 if isinstance(exc, UsageError) else 1
    except KeyboardInterrupt:
        fail('interrupted; nothing published'); return 1
    except OSError as exc:
        fail(exc.strerror or str(exc)); return 1
    except Exception as exc:
        fail(f'{type(exc).__name__}: {exc}'); return 1

if __name__ == '__main__':
    sys.exit(main())
