"""Safety tests for staging one model file; every fixture is temp-owned."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'stage-model.py'
SPEC = importlib.util.spec_from_file_location('stage_model', SCRIPT)
sm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sm)

PAYLOAD = b'strata fixture payload\n'
DIGEST = '6c7ee4921b00876ecb4b3f02aeb0992a0caa23e32c8e9bd042d05f80a8bf196c'
OTHER = b'other model bytes\n'
OTHER_DIGEST = '49de646cb2a52cb676f6a5afcf37ee17bab04c1547f96d24cf2f44a710e63e28'
DEFAULT_RESERVE = 20 * (1 << 30)
BIG_FREE = 1 << 40
SOURCE_NAME = 'Inkling-2-Mini-SQ-10.strata'


class StageModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_dir = self.root / 'hdd-cache'
        self.destination_dir = self.root / 'nvme-models'

    def source(self, payload=PAYLOAD, name=SOURCE_NAME):
        self.source_dir.mkdir(parents=True, exist_ok=True)
        path = self.source_dir / name
        path.write_bytes(payload)
        os.chmod(path, 0o640)
        return path

    def destination(self, name=SOURCE_NAME):
        return self.destination_dir / name

    @staticmethod
    def snapshot(path):
        info = path.stat()
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                stat.S_IMODE(info.st_mode), path.read_bytes())

    def assert_no_temp(self, parent=None):
        parent = parent or self.destination_dir
        if parent.exists():
            self.assertEqual(
                sorted(p.name for p in parent.iterdir() if p.name.startswith('.stage-model-')), [])

    def invoke(self, source, destination, *, digest=DIGEST, reserve=None, dry_run=False,
               free=BIG_FREE, free_side_effect=None, hash_guard=False, extra_patches=()):
        argv = ['--source', os.fspath(source), '--destination', os.fspath(destination),
                '--sha256', digest]
        if reserve is not None:
            argv += ['--reserve-gib', str(reserve)]
        if dry_run:
            argv.append('--dry-run')
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                sm, 'free_bytes', side_effect=free_side_effect or (lambda _path: free)))
            if hash_guard:
                stack.enter_context(mock.patch.object(
                    sm.hashlib, 'sha256', side_effect=AssertionError('hash was used')))
            for patcher in extra_patches:
                stack.enter_context(patcher)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = sm.main(argv)
                except SystemExit as exc:
                    code = int(exc.code) if exc.code is not None else 0
        return code, out.getvalue(), err.getvalue()

    def test_copies_bytes_and_digest_to_exclusive_0600_destination(self):
        source = self.source()
        destination = self.destination()
        before = self.snapshot(source)

        code, out, err = self.invoke(source, destination)

        self.assertEqual(code, 0, err)
        self.assertEqual(destination.read_bytes(), PAYLOAD)
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
        self.assertEqual(self.snapshot(source), before)
        self.assertIn('staged', out)
        self.assertIn(DIGEST, out)
        self.assertIn(str(destination), out)
        self.assertIn(f'bytes={len(PAYLOAD)}', out)
        self.assertEqual(err, '')
        self.assert_no_temp()

    def test_gguf_extension_is_supported(self):
        source = self.source(name='Mini.gguf')
        destination = self.destination(name='Mini.gguf')

        code, _, err = self.invoke(source, destination)

        self.assertEqual(code, 0, err)
        self.assertEqual(destination.read_bytes(), PAYLOAD)
        self.assert_no_temp()

    def test_already_staged_matching_destination_is_untouched_without_free_space(self):
        source = self.source()
        self.destination_dir.mkdir()
        destination = self.destination()
        destination.write_bytes(PAYLOAD)
        os.chmod(destination, 0o644)
        before_destination = self.snapshot(destination)
        before_source = self.snapshot(source)

        code, out, err = self.invoke(source, destination, free=0)

        self.assertEqual(code, 0, err)
        self.assertIn('already staged', out)
        self.assertIn(DIGEST, out)
        self.assertEqual(self.snapshot(destination), before_destination)
        self.assertEqual(self.snapshot(source), before_source)
        self.assert_no_temp()

    def test_existing_destination_with_different_digest_is_refused(self):
        source = self.source()
        self.destination_dir.mkdir()
        destination = self.destination()
        destination.write_bytes(OTHER)
        before_source = self.snapshot(source)

        code, _, err = self.invoke(source, destination)

        self.assertEqual(code, 1)
        self.assertIn('different digest', err)
        self.assertNotIn('Traceback', err)
        self.assertEqual(destination.read_bytes(), OTHER)
        self.assertEqual(self.snapshot(source), before_source)
        self.assert_no_temp()

    def test_destination_symlinks_are_rejected(self):
        source = self.source()
        self.destination_dir.mkdir()
        target = self.destination_dir / 'target.strata'
        target.write_bytes(OTHER)
        for name, link_target in (('existing.strata', target),
                                  ('broken.strata', self.destination_dir / 'missing.strata')):
            with self.subTest(name=name):
                destination = self.destination_dir / name
                destination.symlink_to(link_target)
                code, _, err = self.invoke(source, destination)
                self.assertEqual(code, 2)
                self.assertIn('symlink', err)
                self.assertNotIn('Traceback', err)
                self.assertTrue(destination.is_symlink())
                self.assertEqual(target.read_bytes(), OTHER)
                self.assert_no_temp()

    def test_source_symlink_to_real_model_is_accepted(self):
        real = self.source()
        alias = self.source_dir / 'alias.strata'
        alias.symlink_to(real)
        destination = self.destination()
        before = self.snapshot(real)

        code, _, err = self.invoke(alias, destination)

        self.assertEqual(code, 0, err)
        self.assertEqual(destination.read_bytes(), PAYLOAD)
        self.assertTrue(alias.is_symlink())
        self.assertEqual(self.snapshot(real), before)
        self.assert_no_temp()

    def test_source_and_destination_same_file_is_rejected(self):
        real = self.source()
        alias = self.source_dir / 'alias.strata'
        alias.symlink_to(real)
        before = self.snapshot(real)
        self.destination_dir.mkdir()
        hardlink = self.destination_dir / 'hardlink.strata'
        os.link(real, hardlink)

        for label, source_path, destination_path in (
                ('same path', real, real),
                ('symlink alias', alias, real),
                ('hardlink', real, hardlink)):
            with self.subTest(label=label):
                code, _, err = self.invoke(source_path, destination_path)
                self.assertEqual(code, 2)
                self.assertIn('same file', err)
                self.assertNotIn('Traceback', err)
                self.assertEqual(self.snapshot(real), before)
                self.assert_no_temp()

    def test_nonregular_or_missing_source_is_rejected(self):
        directory_source = self.source_dir / 'directory.strata'
        directory_source.mkdir(parents=True)
        for label, source_path in (
                ('directory', directory_source),
                ('missing', self.source_dir / 'missing.strata')):
            with self.subTest(label=label):
                code, _, err = self.invoke(source_path, self.destination())
                self.assertEqual(code, 2)
                self.assertIn('source', err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(self.destination().exists())
                self.assert_no_temp()

    def test_invalid_digest_is_an_argument_error(self):
        source = self.source()
        for digest in ('a' * 63, 'A' * 64, 'g' * 64, '', 'a' * 65):
            with self.subTest(digest=digest[:8]):
                code, _, err = self.invoke(source, self.destination(), digest=digest)
                self.assertEqual(code, 2)
                self.assertIn('sha256', err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(self.destination().exists())
                self.assert_no_temp()

    def test_invalid_reserve_is_an_argument_error(self):
        source = self.source()
        for reserve in ('nan', 'inf', '-inf', '-1', '-0.5'):
            with self.subTest(reserve=reserve):
                code, _, err = self.invoke(source, self.destination(), reserve=reserve)
                self.assertEqual(code, 2)
                self.assertIn('reserve', err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(self.destination().exists())
                self.assert_no_temp()

    def test_only_model_extensions_are_accepted(self):
        bad_source = self.source(name='model.bin')
        bad_destination = self.destination(name='model.bin')
        source = self.source()
        for label, source_path, destination_path in (
                ('source', bad_source, self.destination()),
                ('destination', source, bad_destination)):
            with self.subTest(label=label):
                code, _, err = self.invoke(source_path, destination_path)
                self.assertEqual(code, 2)
                self.assertIn('extension', err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(destination_path.exists())
                self.assert_no_temp()

    def test_relative_paths_are_rejected(self):
        source = self.source()
        for label, source_path, destination_path in (
                ('source', 'relative/model.strata', self.destination()),
                ('destination', source, 'relative/model.strata')):
            with self.subTest(label=label):
                code, _, err = self.invoke(source_path, destination_path)
                self.assertEqual(code, 2)
                self.assertIn('absolute', err)
                self.assertNotIn('Traceback', err)
                self.assert_no_temp()

    def test_free_space_gate_blocks_before_destination_parent_creation(self):
        source = self.source()
        destination = self.destination_dir / 'nested' / SOURCE_NAME
        before = self.snapshot(source)

        code, _, err = self.invoke(
            source, destination, free=len(PAYLOAD) + DEFAULT_RESERVE - 1)

        self.assertEqual(code, 1)
        self.assertIn('insufficient', err)
        self.assertNotIn('Traceback', err)
        self.assertFalse(self.destination_dir.exists())
        self.assertEqual(self.snapshot(source), before)
        self.assert_no_temp()

    def test_free_space_exact_requirement_is_enough(self):
        source = self.source()
        destination = self.destination()

        code, _, err = self.invoke(
            source, destination, free=len(PAYLOAD) + DEFAULT_RESERVE)

        self.assertEqual(code, 0, err)
        self.assertEqual(destination.read_bytes(), PAYLOAD)
        self.assert_no_temp()

    def test_dry_run_reports_bytes_free_reserve_and_writes_nothing(self):
        source = self.source()
        destination = self.destination_dir / 'nested' / SOURCE_NAME
        before = self.snapshot(source)
        probed = []

        def free_probe(path):
            probed.append(path)
            return BIG_FREE

        code, out, err = self.invoke(
            source, destination, dry_run=True, hash_guard=True,
            free_side_effect=free_probe)

        self.assertEqual(code, 0, err)
        self.assertIn('dry-run', out)
        self.assertIn(f'bytes={len(PAYLOAD)}', out)
        self.assertIn(f'free={BIG_FREE}', out)
        self.assertIn(f'reserve={DEFAULT_RESERVE}', out)
        self.assertIn(DIGEST, out)
        self.assertIn(str(source), out)
        self.assertIn(str(destination), out)
        self.assertEqual(probed, [str(destination.parent)])
        self.assertFalse(self.destination_dir.exists())
        self.assertEqual(self.snapshot(source), before)
        self.assert_no_temp()

    def test_free_space_probe_uses_nearest_existing_ancestor(self):
        target_parent = self.root / 'new' / 'deeper'
        fake_usage = mock.Mock(f_frsize=4096, f_bavail=100)
        with mock.patch.object(sm.os, 'statvfs', return_value=fake_usage) as statvfs:
            available = sm.free_bytes(os.fspath(target_parent))
        self.assertEqual(available, 100 * 4096)
        self.assertEqual(statvfs.call_args.args, (str(self.root),))

    def test_dry_run_low_space_fails_without_writes(self):
        source = self.source()
        destination = self.destination_dir / 'nested' / SOURCE_NAME

        code, _, err = self.invoke(
            source, destination, dry_run=True,
            free=len(PAYLOAD) + DEFAULT_RESERVE - 1)

        self.assertEqual(code, 1)
        self.assertIn('insufficient', err)
        self.assertNotIn('Traceback', err)
        self.assertFalse(self.destination_dir.exists())
        self.assert_no_temp()

    def test_fsync_failure_cleans_only_own_temp_and_preserves_decoys(self):
        source = self.source()
        self.destination_dir.mkdir()
        decoy = self.destination_dir / '.stage-model-decoy'
        decoy.write_bytes(b'not ours')
        keep = self.destination_dir / 'keep.txt'
        keep.write_bytes(b'keep')
        before_source = self.snapshot(source)
        for label, error in (('oserror', OSError('disk full')),
                             ('interrupt', KeyboardInterrupt())):
            with self.subTest(label=label):
                destination = self.destination_dir / f'failed-{label}.strata'
                code, _, err = self.invoke(
                    source, destination,
                    extra_patches=[mock.patch.object(sm.os, 'fsync', side_effect=error)])
                self.assertEqual(code, 1)
                self.assertIn('error:', err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(destination.exists())
                self.assertEqual(decoy.read_bytes(), b'not ours')
                self.assertEqual(keep.read_bytes(), b'keep')
                self.assertEqual(self.snapshot(source), before_source)
                self.assertEqual(
                    sorted(p.name for p in self.destination_dir.iterdir()),
                    ['.stage-model-decoy', 'keep.txt'])

    def test_checksum_mismatch_leaves_no_published_destination(self):
        source = self.source()
        destination = self.destination()
        before = self.snapshot(source)

        code, _, err = self.invoke(source, destination, digest=OTHER_DIGEST)

        self.assertEqual(code, 1)
        self.assertIn('checksum', err)
        self.assertNotIn('Traceback', err)
        self.assertFalse(destination.exists())
        self.assertEqual(self.snapshot(source), before)
        self.assert_no_temp()

    def test_source_growth_during_copy_leaves_no_destination(self):
        source = self.source()
        destination = self.destination()
        original = sm.copy_stream

        def copy_then_grow(source_fd, temp_fd):
            result = original(source_fd, temp_fd)
            with open(source, 'ab') as handle:
                handle.write(b'grew')
            return result

        code, _, err = self.invoke(
            source, destination,
            extra_patches=[mock.patch.object(sm, 'copy_stream', side_effect=copy_then_grow)])

        self.assertEqual(code, 1)
        self.assertIn('source changed', err)
        self.assertNotIn('Traceback', err)
        self.assertFalse(destination.exists())
        self.assertEqual(source.read_bytes(), PAYLOAD + b'grew')
        self.assert_no_temp()

    def test_source_inode_replacement_during_copy_leaves_no_destination(self):
        source = self.source()
        destination = self.destination()
        original = sm.copy_stream
        before = source.stat()

        def copy_then_replace(source_fd, temp_fd):
            result = original(source_fd, temp_fd)
            replacement = self.source_dir / 'replacement.strata'
            replacement.write_bytes(PAYLOAD)
            os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(replacement, source)
            return result

        code, _, err = self.invoke(
            source, destination,
            extra_patches=[mock.patch.object(sm, 'copy_stream', side_effect=copy_then_replace)])

        self.assertEqual(code, 1)
        self.assertIn('source changed', err)
        self.assertNotIn('Traceback', err)
        self.assertFalse(destination.exists())
        self.assertEqual(source.read_bytes(), PAYLOAD)
        self.assert_no_temp()

    def test_concurrent_destination_creation_is_preserved(self):
        source = self.source()
        self.destination_dir.mkdir()
        destination = self.destination()
        competitor = b'concurrent writer\n'
        original = sm.copy_stream
        before = self.snapshot(source)

        def copy_then_publish(source_fd, temp_fd):
            result = original(source_fd, temp_fd)
            destination.write_bytes(competitor)
            return result

        code, _, err = self.invoke(
            source, destination,
            extra_patches=[mock.patch.object(sm, 'copy_stream', side_effect=copy_then_publish)])

        self.assertEqual(code, 1)
        self.assertIn('destination appeared', err)
        self.assertNotIn('Traceback', err)
        self.assertEqual(destination.read_bytes(), competitor)
        self.assertEqual(self.snapshot(source), before)
        self.assert_no_temp()

    def test_existing_nonregular_destination_is_rejected(self):
        source = self.source()
        self.destination_dir.mkdir()
        destination = self.destination_dir / 'directory.strata'
        destination.mkdir()

        code, _, err = self.invoke(source, destination)

        self.assertEqual(code, 2)
        self.assertIn('regular', err)
        self.assertNotIn('Traceback', err)
        self.assertTrue(destination.is_dir())
        self.assert_no_temp()

    def test_cli_process_reports_invalid_digest_as_exit_2(self):
        source = self.source()
        destination = self.destination()
        result = subprocess.run(
            [sys.executable, str(SCRIPT), '--source', str(source),
             '--destination', str(destination), '--sha256', 'A' * 64],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)

        self.assertEqual(result.returncode, 2)
        self.assertIn('error:', result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
