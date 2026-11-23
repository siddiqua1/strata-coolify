"""Memory-guard tests; no Docker daemon or real memory pressure required."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    'watch_inkling', Path(__file__).resolve().parents[1] / 'scripts' / 'watch-inkling.py')
w = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w)


class GuardTests(unittest.TestCase):
    def run_guard(self, state, vram=0, available=4 * 2**30, extra=(), stop_signal=None,
                  kill_error=None):
        cid = 'a' * 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vram_path = root / 'vram'
            vram_path.write_text(str(vram))
            calls = []

            def run(command, **kwargs):
                calls.append(command)
                if command[:3] == ['docker', 'kill', '--signal=SIGTERM']:
                    if kill_error is not None:
                        raise kill_error
                    return subprocess.CompletedProcess(command, 0, '')
                return subprocess.CompletedProcess(command, 0, cid + '\n')

            handlers = {}

            def sleep(_):
                if stop_signal is not None:
                    handlers[stop_signal](stop_signal, None)

            with mock.patch.object(w.subprocess, 'run', side_effect=run), \
                    mock.patch.object(w, 'container_state', return_value=state), \
                    mock.patch.object(w, 'host_available', return_value=available), \
                    mock.patch.object(w.time, 'sleep', side_effect=sleep), \
                    mock.patch.object(w.signal, 'signal', side_effect=handlers.__setitem__), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = w.main(['--container', 'test-server', '--output', str(root / 'memory.jsonl'),
                               '--vram-path', str(vram_path), *extra])
            rows = [json.loads(row) for row in (root / 'memory.jsonl').read_text().splitlines()]
        return code, calls, rows

    def test_until_ready_returns_without_stopping_healthy_server(self):
        code, calls, rows = self.run_guard(
            {'Running': True, 'Health': {'Status': 'healthy'}}, extra=['--until-ready'])
        self.assertEqual(code, 0)
        self.assertFalse(any(call[1] == 'kill' for call in calls))
        self.assertFalse(rows[0]['breach'])

    def test_17_gib_is_not_a_hard_default_limit(self):
        code, _, rows = self.run_guard(
            {'Running': True, 'Health': {'Status': 'healthy'}},
            vram=int(17.3 * 2**30), extra=['--until-ready'])
        self.assertEqual(code, 0)
        self.assertFalse(rows[0]['breach'])

    def test_vram_breach_requests_sigterm_only_for_resolved_container(self):
        code, calls, rows = self.run_guard({'Running': True}, vram=19 * 2**30)
        self.assertEqual(code, 2)
        self.assertTrue(rows[0]['breach'])
        self.assertIn(['docker', 'kill', '--signal=SIGTERM', 'a' * 64], calls)
        self.assertFalse(any('SIGKILL' in item for call in calls for item in call))

    def test_failed_sigterm_is_unverified_without_retry_or_replacement(self):
        cid = 'a' * 64
        kill = ['docker', 'kill', '--signal=SIGTERM', cid]
        secret = 'credential-must-not-appear'
        for error in (subprocess.CalledProcessError(1, kill, stderr=secret), OSError(secret)):
            with self.subTest(error=type(error).__name__), \
                    mock.patch('builtins.print') as diagnostic:
                code, calls, rows = self.run_guard(
                    {'Running': True}, vram=19 * 2**30, kill_error=error)
                self.assertEqual(code, 3)
                self.assertTrue(rows[0]['breach'])
                self.assertEqual(calls, [
                    ['docker', 'inspect', '--format', '{{.Id}}', 'test-server'], kill])
                self.assertIn('unverified', diagnostic.call_args.args[0].lower())
                self.assertNotIn(secret, str(diagnostic.call_args_list))

    def test_host_pressure_uses_same_graceful_request(self):
        code, calls, rows = self.run_guard({'Running': True}, available=2 * 2**30)
        self.assertEqual(code, 2)
        self.assertTrue(rows[0]['breach'])
        self.assertEqual(calls[-1][2], '--signal=SIGTERM')

    def test_stopped_nonzero_exit_not_mistaken_for_readiness(self):
        code, _, _ = self.run_guard({'Running': False, 'ExitCode': 137}, extra=['--until-ready'])
        self.assertEqual(code, 3)

    def test_until_ready_clean_exit_without_health_is_unverified(self):
        with mock.patch('builtins.print') as diagnostic:
            code, calls, _ = self.run_guard(
                {'Running': False, 'ExitCode': 0}, extra=['--until-ready'])
        self.assertEqual(code, 3)
        self.assertIn('unverified', diagnostic.call_args.args[0].lower())
        self.assertFalse(any(call[1] == 'kill' for call in calls))

    def test_until_ready_interrupted_before_health_is_unverified(self):
        for stop_signal in (w.signal.SIGTERM, w.signal.SIGINT):
            with self.subTest(signal=stop_signal), mock.patch('builtins.print') as diagnostic:
                code, calls, _ = self.run_guard(
                    {'Running': True, 'Health': {'Status': 'starting'}},
                    extra=['--until-ready'], stop_signal=stop_signal)
                self.assertEqual(code, 3)
                self.assertIn('unverified', diagnostic.call_args.args[0].lower())
                self.assertFalse(any(call[1] == 'kill' for call in calls))

    def test_ordinary_monitor_interruption_remains_successful(self):
        for stop_signal in (w.signal.SIGTERM, w.signal.SIGINT):
            with self.subTest(signal=stop_signal):
                code, calls, _ = self.run_guard(
                    {'Running': True, 'Health': {'Status': 'starting'}}, stop_signal=stop_signal)
                self.assertEqual(code, 0)
                self.assertFalse(any(call[1] == 'kill' for call in calls))

    def test_clean_exit_ends_monitoring(self):
        code, _, _ = self.run_guard({'Running': False, 'ExitCode': 0})
        self.assertEqual(code, 0)

    def test_removed_target_is_unverified_without_following_replacement(self):
        cid = '218c' + 'a' * 60
        resolve = ['docker', 'inspect', '--format', '{{.Id}}', 'test-server']
        inspect = ['docker', 'inspect', '--format', '{{json .State}}', cid]
        secret = 'credential-must-not-appear'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vram_path = root / 'vram'
            vram_path.write_text('0')
            output = io.StringIO()
            with mock.patch.object(w.subprocess, 'run', side_effect=[
                    subprocess.CompletedProcess(resolve, 0, cid + '\n'),
                    subprocess.CompletedProcess(inspect, 0, '{"Running": true}'),
                    subprocess.CalledProcessError(1, inspect, output=secret, stderr=secret),
            ]) as run, mock.patch.object(w, 'host_available', return_value=4 * 2**30), \
                    mock.patch.object(w.time, 'monotonic', side_effect=[0, 2]), \
                    mock.patch.object(w.time, 'sleep'), mock.patch.object(w.signal, 'signal'), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                code = w.main(['--container', 'test-server', '--output', str(root / 'memory.jsonl'),
                               '--vram-path', str(vram_path)])
            self.assertEqual(code, 3)
            self.assertIn('unverified', output.getvalue().lower())
            self.assertNotIn(secret, output.getvalue())
            self.assertNotIn('stopped', output.getvalue().lower())
            self.assertEqual([call.args[0] for call in run.call_args_list],
                             [resolve, inspect, inspect])

    def test_resolution_errors_are_unverified_without_signaling(self):
        resolve = ['docker', 'inspect', '--format', '{{.Id}}', 'test-server']
        secret = 'credential-must-not-appear'
        for result in (subprocess.CalledProcessError(1, resolve, stderr=secret),
                       OSError(secret),
                       subprocess.CompletedProcess(resolve, 0, secret)):
            with self.subTest(result=type(result).__name__), \
                    mock.patch.object(w.subprocess, 'run', side_effect=[result]) as run:
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    code = w.main(['--container', 'test-server', '--output', 'unused.jsonl'])
                self.assertEqual(code, 3)
                self.assertIn('unverified', output.getvalue().lower())
                self.assertNotIn(secret, output.getvalue())
                self.assertEqual([call.args[0] for call in run.call_args_list], [resolve])


if __name__ == '__main__':
    unittest.main()
