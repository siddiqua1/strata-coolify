"""Downloader safety tests: mocked HTTP only, temporary files, no real signals."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

SPEC = importlib.util.spec_from_file_location(
    'download_inkling', Path(__file__).resolve().parents[1] / 'scripts' / 'download-inkling.py')
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)


class Response(io.BytesIO):
    def __init__(self, body, status, content_range):
        super().__init__(body)
        self.status = status
        self.headers = {'Content-Range': content_range}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.body = b'0123456789abcdefghijklmnopqrstuvwxyz'
        self.model = {'filename': 'model.gguf', 'size': len(self.body),
                      'sha256': hashlib.sha256(self.body).hexdigest(),
                      'url': 'https://example.invalid/model.gguf'}
        self.final = self.root / 'model.gguf'
        self.part = self.root / 'model.gguf.parallel.part'
        self.journal = self.root / 'model.gguf.parallel.jsonl'
        self.requests = []
        self.request_lock = threading.Lock()

    def opener(self, request, timeout):
        value = request.get_header('Range').removeprefix('bytes=')
        start, end = map(int, value.split('-'))
        with self.request_lock:
            self.requests.append((start, end))
        self.assertFalse(self.final.exists(), 'canonical filename exposed during download')
        self.assertEqual(request.get_header('Accept-encoding'), 'identity')
        return Response(self.body[start:end + 1], 206,
                        f'bytes {start}-{end}/{len(self.body)}')

    def run_download(self, **kwargs):
        options = {'chunk': 8, 'workers': 3, 'opener': self.opener, 'log': lambda _: None}
        options.update(kwargs)
        d.download(self.model, self.root, **options)

    def seed_journal(self, prefix=0, completed=(), chunk=8):
        header = {'version': 1, 'size': len(self.body), 'sha256': self.model['sha256'],
                  'prefix': prefix, 'chunk': chunk,
                  'ranges': d.boundaries(prefix, len(self.body), chunk)}
        self.journal.write_text('\n'.join(json.dumps(row) for row in
                                        [header, *({'complete': list(p)} for p in completed)]) + '\n')

    def test_correct_atomic_publish(self):
        self.run_download()
        self.assertEqual(self.final.read_bytes(), self.body)
        self.assertFalse(self.part.exists())
        self.assertTrue(self.journal.exists())
        self.assertEqual(sorted(self.requests),
                         [tuple(p) for p in d.boundaries(0, len(self.body), 8)])

    def test_existing_prefix_preserved(self):
        self.final.write_bytes(self.body[:11])
        with mock.patch.object(d, 'stop_curl'):
            self.run_download(stop_pid=123)
        self.assertEqual(self.final.read_bytes(), self.body)
        self.assertTrue(all(start >= 11 for start, _ in self.requests))
        header = json.loads(self.journal.read_text().splitlines()[0])
        self.assertEqual(header['prefix'], 11)

    def test_canonical_partial_without_explicit_pid_is_untouched(self):
        self.final.write_bytes(self.body[:9])
        with self.assertRaisesRegex(d.DownloadError, 'explicit curl PID'), \
                mock.patch.object(d, 'stop_curl') as stop:
            self.run_download()
        stop.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.body[:9])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_replaced_canonical_inode_after_handoff_is_not_moved(self):
        self.final.write_bytes(self.body[:9])
        replacement = self.root / 'replacement'
        replacement.write_bytes(b'unexpected')

        def stopped(*args):
            # Mock a competing actor changing the path, with checked absolute targets.
            d.rename_absent(self.final, self.root / 'original', self.root)
            d.rename_absent(replacement, self.final, self.root)

        with mock.patch.object(d, 'stop_curl', side_effect=stopped):
            with self.assertRaisesRegex(d.DownloadError, 'no longer matches'):
                self.run_download(stop_pid=123)
        self.assertEqual(self.final.read_bytes(), b'unexpected')
        self.assertEqual((self.root / 'original').read_bytes(), self.body[:9])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_permission_failure_precedes_pid_stop(self):
        self.final.write_bytes(self.body[:9])
        with mock.patch.object(d, 'open_regular', side_effect=PermissionError), \
                mock.patch.object(d, 'stop_curl') as stop:
            with self.assertRaises(PermissionError):
                self.run_download(stop_pid=123)
        stop.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.body[:9])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_permission_failure_does_not_discover_or_stop(self):
        self.final.write_bytes(self.body[:9])
        with mock.patch.object(d, 'open_regular', side_effect=PermissionError), \
                mock.patch.object(d, 'discover_curl') as discover, \
                mock.patch.object(d, 'stop_curl') as stop:
            with self.assertRaises(PermissionError):
                self.run_download(stop_current_curl=True)
        discover.assert_not_called()
        stop.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.body[:9])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_discovery_follows_permission_probe_and_uses_checked_pid_stop(self):
        self.final.write_bytes(self.body[:9])
        real_open = d.open_regular
        calls = []

        def opened(*args):
            calls.append('open')
            return real_open(*args)

        def discovered(*args):
            self.assertEqual(calls, ['open'])
            calls.append('discover')
            return 123

        def stopped(*args):
            self.assertEqual(calls, ['open', 'discover'])
            self.assertEqual(args, (123, self.final, self.model['url']))

        with mock.patch.object(d, 'open_regular', side_effect=opened), \
                mock.patch.object(d, 'discover_curl', side_effect=discovered), \
                mock.patch.object(d, 'stop_curl', side_effect=stopped):
            self.run_download(stop_current_curl=True)
        self.assertEqual(self.final.read_bytes(), self.body)

    def test_discovery_refusal_leaves_original_untouched(self):
        self.final.write_bytes(self.body[:9])
        with mock.patch.object(d, 'discover_curl', side_effect=d.DownloadError('ambiguous')), \
                mock.patch.object(d, 'stop_curl') as stop:
            with self.assertRaises(d.DownloadError):
                self.run_download(stop_current_curl=True)
        stop.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.body[:9])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_already_full_discovery_flag_does_not_scan(self):
        self.final.write_bytes(self.body)
        with mock.patch.object(d, 'discover_curl') as discover, \
                mock.patch.object(d, 'stop_curl') as stop:
            self.run_download(stop_current_curl=True)
        discover.assert_not_called()
        stop.assert_not_called()
        self.assertFalse(self.requests)

    def test_valid_full_model_reverified_readonly_without_signals_or_download(self):
        self.final.write_bytes(self.body)
        self.final.chmod(0o400)
        before = self.final.stat()
        for options in ({}, {'stop_pid': 123}, {'stop_current_curl': True}):
            with self.subTest(options=options), \
                    mock.patch.object(d, 'open_regular', wraps=d.open_regular) as opened, \
                    mock.patch.object(d.hashlib, 'sha256', wraps=hashlib.sha256) as checksum, \
                    mock.patch.object(d, 'discover_curl') as discover, \
                    mock.patch.object(d, 'stop_curl') as stop, \
                    mock.patch.object(d, 'fetch_chunk') as fetch:
                messages = []
                self.run_download(log=messages.append, **options)
                opened.assert_called_once_with(self.final, os.O_RDONLY, self.root)
                checksum.assert_called_once_with()
                discover.assert_not_called()
                stop.assert_not_called()
                fetch.assert_not_called()
                self.assertIn('SHA256 verified; existing canonical model preserved', messages)
        after = self.final.stat()
        self.assertEqual((after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                         (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns))
        self.assertEqual(self.final.read_bytes(), self.body)
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_corrupt_full_model_cli_returns_failure_even_with_handoff_flags(self):
        corrupt = b'x' * len(self.body)
        self.final.write_bytes(corrupt)
        for flags in ([], ['--stop-curl-pid', '123'], ['--stop-current-curl']):
            with self.subTest(flags=flags), \
                    mock.patch.object(d, 'MODELS', {'q3': self.model}), \
                    mock.patch.object(d, 'discover_curl') as discover, \
                    mock.patch.object(d, 'stop_curl') as stop, \
                    mock.patch.object(d, 'fetch_chunk') as fetch, \
                    mock.patch('sys.stdout', new=io.StringIO()) as output:
                self.assertEqual(d.main(['--directory', str(self.root), *flags]), 1)
                self.assertIn('SHA256 mismatch', output.getvalue())
                discover.assert_not_called()
                stop.assert_not_called()
                fetch.assert_not_called()
        self.assertEqual(self.final.read_bytes(), corrupt)
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_valid_full_model_cli_returns_verified_success(self):
        self.final.write_bytes(self.body)
        with mock.patch.object(d, 'MODELS', {'q3': self.model}), \
                mock.patch('sys.stdout', new=io.StringIO()) as output:
            self.assertEqual(d.main(['--directory', str(self.root)]), 0)
        self.assertIn('SHA256 verified', output.getvalue())

    def test_handoff_opens_before_stop_and_keeps_grown_prefix(self):
        self.final.write_bytes(self.body[:5])
        real_open = d.open_regular
        calls = []

        def opened(*args):
            calls.append('open')
            return real_open(*args)

        def stopped(*args):
            self.assertEqual(calls, ['open'])
            with self.final.open('ab') as stream:
                stream.write(self.body[5:12])
            calls.append('stop')

        with mock.patch.object(d, 'open_regular', side_effect=opened), \
                mock.patch.object(d, 'stop_curl', side_effect=stopped):
            self.run_download(stop_pid=123)
        self.assertEqual(min(start for start, _ in self.requests), 12)
        self.assertEqual(self.final.read_bytes(), self.body)

    def test_pid_refusal_leaves_canonical_untouched(self):
        self.final.write_bytes(self.body[:7])
        with mock.patch.object(d, 'stop_curl', side_effect=d.DownloadError('unrelated')):
            with self.assertRaises(d.DownloadError):
                self.run_download(stop_pid=123)
        self.assertEqual(self.final.read_bytes(), self.body[:7])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.journal.exists())

    def test_range_status_total_boundaries_and_truncation_rejected(self):
        cases = [(200, 'bytes 0-7/36', self.body[:8]),
                 (206, 'bytes 0-7/37', self.body[:8]),
                 (206, 'bytes 1-8/36', self.body[:8]),
                 (206, 'bytes 0-7/36', self.body[:7]),
                 (206, 'bytes 0-7/36', self.body[:9])]
        for status, content_range, body in cases:
            with self.subTest(status=status, content_range=content_range, length=len(body)):
                fd = os.open(self.root / 'range-test', os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    with self.assertRaises(d.DownloadError):
                        d.fetch_chunk(fd, self.model, 0, 7,
                                      lambda *a, **k: Response(body, status, content_range))
                finally:
                    os.close(fd)

    def test_checksum_failure_preserves_part_no_publish(self):
        self.model['sha256'] = '0' * 64
        with self.assertRaisesRegex(d.DownloadError, 'SHA256 mismatch'):
            self.run_download()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.part.read_bytes(), self.body)
        self.assertTrue(self.journal.exists())

    def test_resume_does_not_trust_full_sparse_length(self):
        with self.part.open('wb') as stream:
            stream.write(self.body[:8])
            stream.truncate(len(self.body))
        self.seed_journal(completed=[(0, 7)])
        self.run_download()
        self.assertEqual(self.final.read_bytes(), self.body)
        self.assertNotIn((0, 7), self.requests)
        self.assertIn((8, 15), self.requests)
        self.assertEqual(len(self.requests), 4)

    def test_failed_chunks_not_recorded_and_can_resume(self):
        self.final.write_bytes(self.body[:3])
        with self.assertRaises(d.DownloadError), mock.patch.object(d, 'stop_curl'):
            self.run_download(workers=1, stop_pid=123,
                              opener=lambda *a, **k: Response(b'', 200, ''))
        self.assertFalse(self.final.exists())
        rows = self.journal.read_text().splitlines()
        self.assertEqual(len(rows), 1)
        self.run_download()
        self.assertEqual(self.final.read_bytes(), self.body)
        self.assertEqual(min(start for start, _ in self.requests), 3)

    def test_symlinks_rejected_for_each_state_path(self):
        for path in (self.final, self.part, self.journal):
            with self.subTest(path=path.name):
                # Each case has its own temporary directory, without deleting state.
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    (root / path.name).symlink_to(root / 'absent')
                    with self.assertRaises(d.DownloadError), \
                            mock.patch.object(d, 'stop_curl') as stop:
                        d.download(self.model, root, stop_pid=123, opener=self.opener)
                    stop.assert_not_called()

    def test_bad_or_conflicting_journal_rejected_before_network(self):
        self.part.write_bytes(self.body)
        bad_rows = ['not json\n', '{}\n']
        for content in bad_rows:
            self.journal.write_text(content)
            with self.assertRaises((d.DownloadError, ValueError)):
                self.run_download()
        self.seed_journal()
        header = json.loads(self.journal.read_text())
        for key, value in [('size', 999), ('sha256', 'bad'), ('prefix', -1),
                           ('ranges', [[0, 999]]), ('chunk', 99)]:
            with self.subTest(key=key):
                self.journal.write_text(json.dumps(dict(header, **{key: value})) + '\n')
                with self.assertRaises(d.DownloadError):
                    self.run_download()
        for records in [[{'complete': [1, 7]}], [{'complete': [0, 7]}] * 2,
                        [{'complete': [0, True]}], [{'unexpected': 1}]]:
            self.journal.write_text('\n'.join(json.dumps(row) for row in [header, *records]) + '\n')
            with self.assertRaises(d.DownloadError):
                self.run_download()
        self.assertFalse(self.requests)
        self.assertFalse(self.final.exists())

    def test_conflicting_states_and_orphan_part_preserved(self):
        self.part.write_bytes(b'prefix')
        with self.assertRaises(d.DownloadError):
            self.run_download()
        self.final.write_bytes(b'canonical')
        with self.assertRaises(d.DownloadError):
            self.run_download()
        self.assertEqual(self.part.read_bytes(), b'prefix')
        self.assertEqual(self.final.read_bytes(), b'canonical')

    def test_429_never_retried_and_5xx_retries_bounded(self):
        fd = os.open(self.root / 'retry-test', os.O_RDWR | os.O_CREAT, 0o600)
        try:
            for code, count in [(429, 1), (503, 3)]:
                opener = mock.Mock(side_effect=urllib.error.HTTPError(
                    self.model['url'], code, 'test', {}, None))
                with mock.patch.object(d.time, 'sleep'), self.assertRaises(d.DownloadError):
                    d.fetch_chunk(fd, self.model, 0, 7, opener)
                self.assertEqual(opener.call_count, count)
        finally:
            os.close(fd)

    def test_429_stops_queued_chunks_without_hammering(self):
        opener = mock.Mock(side_effect=urllib.error.HTTPError(
            self.model['url'], 429, 'test', {}, None))
        with self.assertRaises(d.DownloadError):
            self.run_download(workers=1, opener=opener)
        self.assertEqual(opener.call_count, 1)
        self.assertFalse(self.final.exists())

    def test_socket_retry_then_success(self):
        opener = mock.Mock(side_effect=[TimeoutError(), self.opener(
            d.urllib.request.Request(self.model['url'], headers={
                'Range': 'bytes=0-7', 'Accept-Encoding': 'identity'}), 60)])
        fd = os.open(self.root / 'socket-test', os.O_RDWR | os.O_CREAT, 0o600)
        try:
            with mock.patch.object(d.time, 'sleep') as sleep:
                d.fetch_chunk(fd, self.model, 0, 7, opener)
            self.assertEqual(opener.call_count, 2)
            sleep.assert_called_once_with(1)
        finally:
            os.close(fd)

    def test_reads_are_bounded_to_one_mib(self):
        payload = b'x' * (d.BUFFER + 99)
        model = dict(self.model, size=len(payload))
        reads = []

        class BoundedResponse(Response):
            def read(self, count=-1):
                reads.append(count)
                return super().read(count)

        fd = os.open(self.root / 'buffer-test', os.O_RDWR | os.O_CREAT, 0o600)
        try:
            d.fetch_chunk(fd, model, 0, len(payload) - 1,
                          lambda *a, **k: BoundedResponse(
                              payload, 206, f'bytes 0-{len(payload) - 1}/{len(payload)}'))
        finally:
            os.close(fd)
        self.assertEqual(reads, [d.BUFFER, 99, 1])

    def test_atomic_rename_never_clobbers_new_destination(self):
        self.part.write_bytes(b'new')
        self.final.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            d.rename_absent(self.part, self.final, self.root)
        self.assertEqual(self.final.read_bytes(), b'existing')
        self.assertEqual(self.part.read_bytes(), b'new')


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.proc = Path(self.tmp.name)
        self.target = Path('/tmp/model')
        self.url = 'https://example.invalid/m'

    def process(self, pid, comm='curl', args=None):
        process = self.proc / str(pid)
        process.mkdir()
        (process / 'comm').write_text(comm + '\n')
        if args is not None:
            (process / 'cmdline').write_bytes(b'\0'.join(args) + b'\0')
        return process

    def matching(self, pid):
        return self.process(pid, args=[b'/usr/bin/curl', b'-o', b'/tmp/model', self.url.encode()])

    def test_unique_exact_writer_comm_checked_before_argv(self):
        self.matching(123)
        self.process(456, comm='python', args=[b'curl', b'/tmp/model', self.url.encode()])
        self.process(789, args=[b'curl', b'/tmp/other', self.url.encode()])
        self.process(900, args=[b'curl', b'/tmp/model', b'https://example.invalid/other'])
        self.process(901, args=[b'python', b'/tmp/model', self.url.encode()])
        (self.proc / 'self').mkdir()
        read = Path.read_bytes
        inspected = []

        def read_args(path):
            inspected.append(path.parent.name)
            return read(path)

        with mock.patch.object(d.Path, 'read_bytes', read_args):
            self.assertEqual(d.discover_curl(self.target, self.url, self.proc), 123)
        self.assertNotIn('456', inspected)
        self.assertNotIn('self', inspected)

    def test_zero_and_multiple_matches_refused(self):
        with self.assertRaisesRegex(d.DownloadError, 'found 0'):
            d.discover_curl(self.target, self.url, self.proc)
        self.matching(123)
        self.matching(456)
        with self.assertRaisesRegex(d.DownloadError, 'found 2'):
            d.discover_curl(self.target, self.url, self.proc)

    def test_exited_process_during_discovery_is_ignored(self):
        self.matching(123)
        self.process(456)  # Missing cmdline models exit after reading comm.
        self.assertEqual(d.discover_curl(self.target, self.url, self.proc), 123)

    def test_cli_flags_mutually_exclusive_and_discovery_forwarded(self):
        with mock.patch.object(d, 'download') as download:
            self.assertEqual(d.main(['--stop-current-curl']), 0)
        self.assertTrue(download.call_args.kwargs['stop_current_curl'])
        with mock.patch.object(d, 'download') as download, \
                mock.patch('sys.stderr', new=io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                d.main(['--stop-current-curl', '--stop-curl-pid', '123'])
        self.assertEqual(result.exception.code, 2)
        download.assert_not_called()


class PidTests(unittest.TestCase):
    def test_unrelated_pid_refused_without_signal(self):
        for args in [b'python\0/tmp/model\0https://example.invalid/m\0',
                     b'curl\0/tmp/other\0https://example.invalid/m\0',
                     b'curl\0/tmp/model\0https://example.invalid/other\0']:
            with self.subTest(args=args), \
                    mock.patch.object(d.os, 'pidfd_open', return_value=10), \
                    mock.patch.object(d.Path, 'read_bytes', return_value=args), \
                    mock.patch.object(d.os, 'close') as close, \
                    mock.patch.object(d.signal, 'pidfd_send_signal') as send:
                with self.assertRaises(d.DownloadError):
                    d.stop_curl(123, Path('/tmp/model'), 'https://example.invalid/m')
                send.assert_not_called()
                close.assert_called_once_with(10)

    def test_ambiguous_or_non_download_curl_is_never_signaled(self):
        target = b'/tmp/model'
        url = b'https://example.invalid/m'
        cases = [
            [b'--upload-file', target, url],
            [b'--referer', target, b'-o', b'/tmp/different', url],
            [b'--config', b'/tmp/curl.conf', b'-o', target, url],
            [b'-K/tmp/curl.conf', b'-o', target, url],
            [b'-o', target, b'-o', b'/tmp/different', url],
            [b'-o', target, b'--output=' + target, url],
            [b'-o', target, url, b'https://example.invalid/other'],
            [b'-o', target, b'--next', url],
            [b'--header', url, b'-o', target, b'https://example.invalid/other'],
            [b'-o', target, b'--unknown', url],
        ]
        for options in cases:
            with self.subTest(options=options), \
                    mock.patch.object(d.os, 'pidfd_open', return_value=10), \
                    mock.patch.object(d.Path, 'read_bytes', return_value=(
                        b'\0'.join([b'/usr/bin/curl', *options]) + b'\0')), \
                    mock.patch.object(d.os, 'close') as close, \
                    mock.patch.object(d.signal, 'pidfd_send_signal') as send, \
                    mock.patch.object(d.select, 'select', return_value=([10], [], [])) as wait:
                with self.assertRaises(d.DownloadError):
                    d.stop_curl(123, Path('/tmp/model'), url.decode())
                send.assert_not_called()
                wait.assert_not_called()
                close.assert_called_once_with(10)

    def test_known_single_download_output_forms_use_pidfd_term(self):
        target = b'/tmp/model'
        url = b'https://example.invalid/m'
        cases = [
            [b'-fL', b'--retry', b'3', b'-C', b'-', b'-o', target, url],
            [b'-o', target, url],
            [b'-o' + target, url],
            [b'--output', target, url],
            [b'--output=' + target, url],
            [b'--fail', b'--location', b'--retry=3', b'--continue-at=-',
             b'--output=' + target, url],
        ]
        for options in cases:
            with self.subTest(options=options), \
                    mock.patch.object(d.os, 'pidfd_open', return_value=10), \
                    mock.patch.object(d.Path, 'read_bytes', return_value=(
                        b'\0'.join([b'/usr/bin/curl', *options]) + b'\0')), \
                    mock.patch.object(d.os, 'close') as close, \
                    mock.patch.object(d.signal, 'pidfd_send_signal') as send, \
                    mock.patch.object(d.select, 'select', return_value=([10], [], [])) as wait:
                d.stop_curl(123, Path('/tmp/model'), url.decode())
                send.assert_called_once_with(10, d.signal.SIGTERM)
                wait.assert_called_once_with([10], [], [], 5)
                close.assert_called_once_with(10)

    def test_pidfd_term_and_blocking_wait_only(self):
        with mock.patch.object(d.os, 'pidfd_open', return_value=10) as opened, \
                mock.patch.object(d.Path, 'read_bytes', return_value=(
                    b'/usr/bin/curl\0-o\0/tmp/model\0https://example.invalid/m\0')), \
                mock.patch.object(d.os, 'close'), \
                mock.patch.object(d.signal, 'pidfd_send_signal') as send, \
                mock.patch.object(d.select, 'select', return_value=([10], [], [])) as wait:
            d.stop_curl(123, Path('/tmp/model'), 'https://example.invalid/m')
        opened.assert_called_once_with(123)
        send.assert_called_once_with(10, d.signal.SIGTERM)
        wait.assert_called_once_with([10], [], [], 5)

    def test_timeout_never_escalates_to_kill(self):
        with mock.patch.object(d.os, 'pidfd_open', return_value=10), \
                mock.patch.object(d.Path, 'read_bytes', return_value=(
                    b'curl\0-o\0/tmp/model\0https://example.invalid/m\0')), \
                mock.patch.object(d.os, 'close'), \
                mock.patch.object(d.signal, 'pidfd_send_signal') as send, \
                mock.patch.object(d.select, 'select', return_value=([], [], [])):
            with self.assertRaisesRegex(d.DownloadError, 'no SIGKILL'):
                d.stop_curl(123, Path('/tmp/model'), 'https://example.invalid/m')
        send.assert_called_once_with(10, d.signal.SIGTERM)


if __name__ == '__main__':
    unittest.main()
