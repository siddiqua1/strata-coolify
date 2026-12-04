"""Contract tests for the pinned Strata Inkling HTTP serving image.

These tests parse files and use temporary fixtures only. They never start
Docker, touch a GPU, load the model, read a credential file, or contact a
network. The literal ``/models`` host path in the recipe is configuration
text; this module never stats or reads it.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
RECIPE_DIR = ROOT / 'recipes' / 'archlinux' / 'inkling-strata-fast'
RECIPE = RECIPE_DIR / 'compose.yaml'
DOCKERFILE = ROOT / 'Dockerfile.inkling-strata'
INKLING_DOCKERFILE = ROOT / 'Dockerfile.inkling'

BASELINE_TARGET = ROOT / 'recipes' / 'archlinux' / 'inkling' / 'coolify.json'
PENDING_QUALIFICATION = 'initial-64k-qualified-pending-deployment'
LIVE_QUALIFICATION = 'live-initial-64k-qualified'
QUALIFICATION_STATUSES = frozenset({PENDING_QUALIFICATION, LIVE_QUALIFICATION,
                                    'agent-split-qualified-pending-deployment',
                                    'live-agent-split-qualified'})
EXPECTED_SHARED_POLICY = {
    'schema_version': 1,
    'engine': 'strata-inkling',
    'context_mode': 'shared-paged',
    'max_context': 163840,
    'parallel': 4,
    'kv_token_budget': 360448,
    'short_context': 65536,
    'long_slot': 0,
    'slot_limits': (163840, 65536, 65536, 65536),
    'strict_device': True,
    'preallocated': True,
    'native_patch': 'bounded-kv-v1',
    'model_alias': 'inkling-2-mini',
}

ENGINE_URL = (
    'https://github.com/Niko1221/Strata/releases/download/v0.2.23/'
    'strata-inkling-0.1.70-linux-x86_64-hip-rx7900.tar.gz'
)
ENGINE_SHA256 = (
    'ba3fc159e086dbf98aa89aaa15231623ebb605a48fae0f1b7a6594f970057bd2'
)
CONTROL_URL = (
    'https://github.com/Niko1221/Strata/releases/download/v0.2.23/'
    'strata-control-0.1.70-linux-x86_64.tar.gz'
)
CONTROL_SHA256 = (
    'f38d85bd5bd19393808e2bd0c7867e34c4fed968065371d77f37c11c451eeb6a'
)
TOKENIZER_COMMIT = '04996a1e2c45009b6a04f2af126cb6bdb2ba3587'
TOKENIZER_URL = (
    'https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/'
    f'{TOKENIZER_COMMIT}/tokenizer.json'
)
TOKENIZER_SHA256 = (
    '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'
)

BOUNDED_TAG = 'inkling-candidate:strata-0.1.70-bounded-kv1'
ROCM_IMAGE = ('rocm/dev-ubuntu-24.04:7.2.4-complete@sha256:'
              '92f309c51b52cef8762867848f1529dee821624f23cd5df38455e819538f762f')
STRATA_COMMIT = '4560d03793482ef367294cfbd86a4df8d5679e72'
STRATA_SOURCE_SHA256 = (
    '218fbc70f96f74e404d4597647d5d9405b7ce8f40590965bee11d7d915888d9f'
)
ENGINE_VERSION = '0.1.70'
NATIVE_MARKER = 'kv_budget_patch=1'

EXPECTED_ARGS = [
    '--native', '/models/Inkling-2-Mini-SQ-10.strata',
    '--max-context', '262144',
    '--parallel', '4',
    '--kv', 'fp8',
    '--draft', 'off',
    '--vram-experts-gb', '8.6',
    '--ram-experts-gb', '0',
    '--cpu-threads', '6',
    '--gpus', '1',
]

EXPECTED_CONFIG = {
    'exe': '/opt/strata-engine/strata-inkling',
    'args': EXPECTED_ARGS,
    'cwd': '/opt/strata-engine',
    'tokenizer': '/run/strata/tokenizer',
    'model_name': 'inkling-2-mini',
    'arch': 'inkling2_loop',
    'backend': 'hip',
    'parallel': 4,
    'lib_dirs': ['/opt/strata-engine'],
    'host': '0.0.0.0',
    'port': 8080,
    'fit_max_tokens': True,
    'reasoning_effort': 'none',
    'user_args': ['--ram-experts-gb', '0'],
}

EXPECTED_ENVIRONMENT = {
    'API_KEY': '${API_KEY:?set API_KEY}',
    'ROCR_VISIBLE_DEVICES': '0',
    'MODEL_FILE': 'Inkling-2-Mini-SQ-10.strata',
    'MODEL_ALIAS': 'inkling-2-mini',
    'MAX_CONTEXT': '163840',
    'PARALLEL': '4',
    'KV_CACHE_TYPE': 'fp8',
    'DRAFT_MODE': 'off',
    'GPU_EXPERTS_GIB': '8.6',
    'CPU_EXPERTS_GIB': '0',
    'CPU_THREADS': '6',
    'STRATA_KV_TOKEN_BUDGET': '360448',
    'STRATA_KV_SHORT_CONTEXT': '65536',
    'STRATA_KV_LONG_SLOT': '0',
    'STRATA_KV_STRICT_DEVICE': '1',
    'STRATA_KV_PREALLOCATE': '1',
    'STRATA_COALESCE_PREFILL': '0',
    'STRATA_PARALLEL_SOLO': '0',
}


def load_script(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LauncherConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_script('serve_inkling_strata', 'serve-inkling-strata.py')

    def env(self, **overrides):
        env = {'API_KEY': 'fixture-bearer-not-a-real-secret'}
        env.update(overrides)
        return env

    def test_default_config_is_the_pinned_candidate(self):
        config = self.launcher.build_config(self.env(), Path('/run/strata'))
        self.assertEqual(config, EXPECTED_CONFIG)
        self.assertNotIn('--serve', config['args'])
        self.assertNotIn('--gpu', config['args'])
        self.assertNotIn('--vram-reserve-mib', config['args'])
        self.assertIs(config['fit_max_tokens'], True)
        self.assertFalse(any('1048576' in str(value) for value in config.values())
                         or '1048576' in json.dumps(config))
        self.assertNotIn('api_key', config)

    def test_policy_invariant_is_one_long_and_three_short_slots(self):
        config = self.launcher.build_config(self.env(), Path('/run/strata'))
        args = dict(zip(config['args'][::2], config['args'][1::2]))
        self.assertEqual(args['--max-context'], '262144')
        self.assertEqual(args['--parallel'], '4')
        self.assertEqual(args['--gpus'], '1')
        self.assertEqual(config['parallel'], 4)
        # --max-context is the long slot's per-slot context; the short slots
        # and the shared budget live in the STRATA_KV_* policy environment.
        self.assertNotIn('TOTAL_CONTEXT', config)
        self.assertNotIn('total_context', config)

    def test_other_splits_of_the_qualified_budget_are_accepted(self):
        for max_context, short in (('163840', '65536'), ('90112', '90112')):
            with self.subTest(max_context=max_context):
                config = self.launcher.build_config(
                    self.env(MAX_CONTEXT=max_context, STRATA_KV_SHORT_CONTEXT=short),
                    Path('/run/strata'))
                args = dict(zip(config['args'][::2], config['args'][1::2]))
                self.assertEqual(args['--max-context'], max_context)

    def test_policy_incompatible_configuration_is_rejected(self):
        cases = {
            'short max context': {'MAX_CONTEXT': '32768'},
            'two slots': {'PARALLEL': '2'},
            'budget from another shape': {'STRATA_KV_TOKEN_BUDGET': '262144'},
            'short window changed': {'STRATA_KV_SHORT_CONTEXT': '16384'},
            'short longer than long': {'MAX_CONTEXT': '65536', 'STRATA_KV_SHORT_CONTEXT': '98304'},
            'larger total budget': {'MAX_CONTEXT': '262144', 'STRATA_KV_TOKEN_BUDGET': '458752'},
            'long slot is not zero': {'STRATA_KV_LONG_SLOT': '1'},
        }
        for name, env in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(self.launcher.ConfigError):
                    self.launcher.build_config(self.env(**env), Path('/run/strata'))

    def test_policy_environment_values_are_validated(self):
        cases = {
            'STRATA_KV_TOKEN_BUDGET': ['0', '-1', '360447', 'sensitive-budget'],
            'STRATA_KV_SHORT_CONTEXT': ['0', '-1', '32767', 'sensitive-short'],
            'STRATA_KV_LONG_SLOT': ['-1', '4', 'sensitive-slot'],
            'STRATA_KV_STRICT_DEVICE': ['2', 'true', 'sensitive-strict'],
            'STRATA_KV_PREALLOCATE': ['2', 'false', 'sensitive-preallocate'],
            'STRATA_COALESCE_PREFILL': ['1', 'true', 'sensitive-coalesce'],
            'STRATA_PARALLEL_SOLO': ['1', 'true', 'sensitive-solo'],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(variable=name, value=value):
                    with self.assertRaises(self.launcher.ConfigError) as caught:
                        self.launcher.build_config(self.env(**{name: value}),
                                                   Path('/run/strata'))
                    if 'sensitive' in value:
                        self.assertNotIn('sensitive', str(caught.exception))

    def test_non_policy_overrides_are_reflected_without_losing_pins(self):
        config = self.launcher.build_config(
            self.env(
                MODEL_FILE='other-strata-10.strata',
                MODEL_ALIAS='inkling-lab',
                GPU_EXPERTS_GIB='4.5',
                CPU_EXPERTS_GIB='1',
                CPU_THREADS='3',
            ),
            Path('/run/strata'),
        )
        self.assertEqual(config['args'][1], '/models/other-strata-10.strata')
        self.assertEqual(config['model_name'], 'inkling-lab')
        self.assertEqual(config['args'][11], '4.5')
        self.assertEqual(config['args'][13], '1')
        self.assertEqual(config['args'][15], '3')

    def test_thinking_default_is_none_without_fake_request_fields(self):
        config = self.launcher.build_config(self.env(), Path('/run/strata'))
        self.assertEqual(config['reasoning_effort'], 'none')
        self.assertNotIn('enable_thinking', config)
        self.assertNotIn('--reasoning-effort', config['args'])
        self.assertNotIn('--enable-thinking', config['args'])
        # v0.2.23's engine_args drops --ram-experts-gb 0 unless it is a
        # recognized user override; keep the candidate's CPU-expert zero.
        self.assertEqual(config['user_args'], ['--ram-experts-gb', '0'])

    def test_nonzero_cpu_experts_do_not_need_the_ram_zero_override(self):
        config = self.launcher.build_config(
            self.env(CPU_EXPERTS_GIB='1'), Path('/run/strata'))
        self.assertNotIn('user_args', config)

    def test_secret_never_enters_config_or_errors(self):
        secret = 'fixture-bearer-sensitive-value'
        config = self.launcher.build_config(self.env(API_KEY=secret), Path('/run/strata'))
        self.assertNotIn(secret, json.dumps(config))
        self.assertNotIn('STRATA_API_KEY', config)

    def test_malformed_environment_fails_redacted(self):
        cases = {
            'MAX_CONTEXT': ['0', '-1', '1.5', 'sensitive-max'],
            'PARALLEL': ['0', '65', 'four', 'sensitive-parallel'],
            'GPU_EXPERTS_GIB': ['0', '-1', 'nan', 'inf', 'sensitive-gpu'],
            'CPU_EXPERTS_GIB': ['-1', 'nan', 'inf', 'sensitive-cpu'],
            'CPU_THREADS': ['0', '-1', '1.5', 'sensitive-threads'],
            'KV_CACHE_TYPE': ['k8v4', 'fp16', 'sensitive-kv'],
            'DRAFT_MODE': ['auto', 'dspark', 'sensitive-draft'],
            'MODEL_FILE': ['../escape.strata', '/abs.strata', 'a/b.strata',
                           '..', '.hidden', 'sensitive/model'],
            'MODEL_ALIAS': ['', 'two words', 'line\nbreak', 'sensitive alias'],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(variable=name, value=value):
                    with self.assertRaises(self.launcher.ConfigError) as caught:
                        self.launcher.build_config(self.env(**{name: value}),
                                                   Path('/run/strata'))
                    if 'sensitive' in value:
                        self.assertNotIn('sensitive', str(caught.exception))

    def test_api_key_is_required_and_malformed_keys_are_redacted(self):
        with self.assertRaises(self.launcher.ConfigError) as caught:
            self.launcher.api_key_from_env({})
        self.assertIn('API_KEY', str(caught.exception))

        for value in ('', '   ', 'line\nbreak', 'line\rbreak', 'nul\x00key'):
            with self.subTest(value=value):
                with self.assertRaises(self.launcher.ConfigError) as caught:
                    self.launcher.api_key_from_env({'API_KEY': value})
                if value:
                    self.assertNotIn(value, str(caught.exception))

    def test_rocr_visibility_is_validated_and_defaults_to_gpu_zero(self):
        self.assertEqual(self.launcher.rocr_visible_devices({}), '0')
        self.assertEqual(self.launcher.rocr_visible_devices(
            {'ROCR_VISIBLE_DEVICES': '0'}), '0')
        with self.assertRaises(self.launcher.ConfigError):
            self.launcher.rocr_visible_devices({'ROCR_VISIBLE_DEVICES': '0;rm -rf /'})


class LauncherMainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_script('serve_inkling_strata_main', 'serve-inkling-strata.py')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / 'models'
        self.models.mkdir()
        (self.models / 'Inkling-2-Mini-SQ-10.strata').write_bytes(b'fixture')
        self.run_dir = self.root / 'run'
        self.config_path = self.run_dir / 'server.json'
        self.adapter = self.root / 'inkling_strata_runtime.py'
        self.adapter.write_text('# fixture adapter\n')
        self.exec_calls = []

        def fake_prepare(run_dir, model_path):
            (Path(run_dir) / 'tokenizer').mkdir(parents=True, exist_ok=True)
            return Path(run_dir) / 'tokenizer'

        def fake_exec(argv, env):
            self.exec_calls.append((argv, env))

        self.prepare = mock.Mock(side_effect=fake_prepare)
        self.exec = mock.Mock(side_effect=fake_exec)
        self.patches = [
            mock.patch.object(self.launcher, 'MODELS_DIR', self.models),
            mock.patch.object(self.launcher, 'RUN_DIR', self.run_dir),
            mock.patch.object(self.launcher, 'RUNTIME_ADAPTER', self.adapter),
            mock.patch.object(self.launcher, 'prepare_tokenizer', self.prepare),
            mock.patch.object(self.launcher, 'exec_server', self.exec),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, argv, env):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.launcher.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_serve_flag_writes_private_config_and_launches_official_server(self):
        key = 'fixture-bearer-not-a-real-secret'
        code, out, err = self.run_main(['--serve'], {'API_KEY': key})
        self.assertEqual(code, 0, err)
        self.assertTrue(self.config_path.is_file())
        self.assertEqual(stat.S_IMODE(self.config_path.stat().st_mode), 0o600)
        config = json.loads(self.config_path.read_text())
        expected = {**EXPECTED_CONFIG,
                    'tokenizer': str(self.run_dir / 'tokenizer'),
                    'args': list(EXPECTED_CONFIG['args'])}
        expected['args'][1] = str(self.models / 'Inkling-2-Mini-SQ-10.strata')
        self.assertEqual(config, expected)
        self.assertNotIn(key, self.config_path.read_text())

        self.prepare.assert_called_once_with(self.run_dir,
                                             self.models / 'Inkling-2-Mini-SQ-10.strata')
        self.exec.assert_called_once()
        argv, env = self.exec_calls[0]
        self.assertEqual(argv, [
            '/opt/strata-control/python/bin/python3',
            str(self.adapter),
            '--engine', 'strata',
            '--config', str(self.config_path),
            '--host', '0.0.0.0',
            '--port', '8080',
        ])
        self.assertNotIn('-m', argv)
        self.assertFalse(any('serve.server' in arg for arg in argv))
        self.assertNotIn(key, json.dumps(argv))
        self.assertNotIn('--api-key', argv)
        self.assertEqual(env['STRATA_API_KEY'], key)
        self.assertNotIn('API_KEY', env)
        self.assertEqual(env['ROCR_VISIBLE_DEVICES'], '0')
        self.assertEqual(env['STRATA_KV_TOKEN_BUDGET'], '360448')
        self.assertEqual(env['STRATA_KV_SHORT_CONTEXT'], '32768')
        self.assertEqual(env['STRATA_KV_LONG_SLOT'], '0')
        self.assertEqual(env['STRATA_KV_STRICT_DEVICE'], '1')
        self.assertEqual(env['STRATA_KV_PREALLOCATE'], '1')
        self.assertEqual(env['STRATA_COALESCE_PREFILL'], '0')
        self.assertEqual(env['STRATA_PARALLEL_SOLO'], '0')
        self.assertNotIn(key, out + err)

    def test_serve_is_required(self):
        code, out, err = self.run_main([], {'API_KEY': 'fixture-key'})
        self.assertEqual(code, 2)
        self.assertIn('--serve', err)
        self.exec.assert_not_called()
        self.assertFalse(self.config_path.exists())

    def test_missing_api_key_fails_without_launch_or_config(self):
        code, out, err = self.run_main(['--serve'], {})
        self.assertEqual(code, 2)
        self.assertIn('API_KEY', err)
        self.exec.assert_not_called()
        self.prepare.assert_not_called()
        self.assertFalse(self.config_path.exists())

    def test_malformed_environment_fails_redacted_and_writes_no_config(self):
        marker = 'sensitive-max-context'
        code, out, err = self.run_main(
            ['--serve'], {'API_KEY': 'fixture-key', 'MAX_CONTEXT': marker})
        self.assertEqual(code, 2)
        self.assertNotIn(marker, out + err)
        self.exec.assert_not_called()
        self.assertFalse(self.config_path.exists())


class TokenizerPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_script('serve_inkling_strata_tokenizer',
                                   'serve-inkling-strata.py')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / 'run'
        self.run_dir.mkdir()
        self.model = self.root / 'model.strata'
        self.model.write_bytes(b'fixture')
        self.baked = self.root / 'baked-tokenizer.json'
        self.baked.write_text('{"baked": true}')
        self.patch_baked = mock.patch.object(self.launcher, 'BAKED_TOKENIZER', self.baked)
        self.patch_baked.start()
        self.addCleanup(self.patch_baked.stop)

    def complete_target(self):
        target = self.run_dir / 'tokenizer'
        target.mkdir()
        for name in ('vocab.json', 'merges.txt', 'token_type.json',
                     'tokenizer.json', 'chat_template.jinja'):
            (target / name).write_text(f'fixture-{name}')
        return target

    def exporter(self, *, exported_tokenizer=None):
        calls = []

        def export(model_path, target):
            calls.append((model_path, target))
            (target / 'chat_template.jinja').write_text('template-from-engine')
            if exported_tokenizer is not None:
                (target / 'tokenizer.hf.json').write_text(exported_tokenizer)

        return export, calls

    def converter(self):
        calls = []

        def convert(target):
            calls.append(target)
            for name, content in (
                ('vocab.json', '{}'),
                ('merges.txt', 'merges'),
                ('token_type.json', '[]'),
                ('tokenizer.json', '{"pre":"o200k"}'),
            ):
                (target / name).write_text(content)
            (target / 'chat_template.jinja').write_text('converted-template')

        return convert, calls

    def test_exports_template_copies_baked_tokenizer_and_converts(self):
        export, export_calls = self.exporter()
        convert, convert_calls = self.converter()
        target = self.launcher.prepare_tokenizer(
            self.run_dir, self.model, exporter=export, converter=convert)
        self.assertEqual(target, self.run_dir / 'tokenizer')
        self.assertEqual(export_calls, [(self.model, target)])
        self.assertEqual(convert_calls, [target])
        self.assertEqual((target / 'tokenizer.hf.json').read_text(), '{"baked": true}')
        for name in ('vocab.json', 'merges.txt', 'token_type.json',
                     'tokenizer.json', 'chat_template.jinja'):
            self.assertTrue((target / name).is_file(), name)

    def test_existing_exported_tokenizer_is_not_overwritten(self):
        export, _ = self.exporter(exported_tokenizer='exported-tokenizer')
        convert, _ = self.converter()
        target = self.launcher.prepare_tokenizer(
            self.run_dir, self.model, exporter=export, converter=convert)
        self.assertEqual((target / 'tokenizer.hf.json').read_text(),
                         'exported-tokenizer')

    def test_complete_existing_tokenizer_is_reused_without_running_anything(self):
        target = self.complete_target()
        (target / 'sentinel').write_text('keep-me')
        export = mock.Mock()
        convert = mock.Mock()
        self.assertEqual(self.launcher.prepare_tokenizer(
            self.run_dir, self.model, exporter=export, converter=convert), target)
        export.assert_not_called()
        convert.assert_not_called()
        self.assertEqual((target / 'sentinel').read_text(), 'keep-me')

    def test_incomplete_existing_tokenizer_is_refused_without_overwrite(self):
        target = self.run_dir / 'tokenizer'
        target.mkdir()
        (target / 'chat_template.jinja').write_text('keep-this-template')
        export = mock.Mock()
        convert = mock.Mock()
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.prepare_tokenizer(
                self.run_dir, self.model, exporter=export, converter=convert)
        export.assert_not_called()
        convert.assert_not_called()
        self.assertEqual((target / 'chat_template.jinja').read_text(),
                         'keep-this-template')
        self.assertFalse((target / 'vocab.json').exists())

    def test_failed_export_removes_only_the_new_target(self):
        def export(model_path, target):
            raise RuntimeError('synthetic export failure')

        with self.assertRaises(self.launcher.PrepError):
            self.launcher.prepare_tokenizer(
                self.run_dir, self.model, exporter=export, converter=mock.Mock())
        self.assertFalse((self.run_dir / 'tokenizer').exists())

    def test_missing_baked_tokenizer_fails_cleanly(self):
        self.baked.unlink()
        export, _ = self.exporter()
        convert = mock.Mock()
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.prepare_tokenizer(
                self.run_dir, self.model, exporter=export, converter=convert)
        convert.assert_not_called()
        self.assertFalse((self.run_dir / 'tokenizer').exists())


class HealthcheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.health = load_script('healthcheck_inkling_strata',
                                 'healthcheck-inkling-strata.py')

    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append((self.path, self.headers.get('Authorization')))
                status = self.server.statuses.get(self.path, 200)
                payload = self.server.payloads.get(self.path, {})
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.seen = []
        self.server.statuses = {}
        self.server.payloads = {}
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        origin = f'http://127.0.0.1:{self.server.server_address[1]}'
        self.models_url = origin + '/v1/models'
        self.health_url = origin + '/health'
        self.key = 'fixture-bearer-not-a-real-secret'

    def respond(self, *, models=None, health=None, statuses=None):
        self.server.statuses = dict(statuses or {})
        self.server.payloads = {
            '/v1/models': models if models is not None else {
                'object': 'list',
                'data': [{
                    'id': 'inkling-2-mini',
                    'status': {'value': 'loaded'},
                    'max_model_len': 262144,
                    'context_length': 262144,
                }],
            },
            '/health': health if health is not None else {
                'status': 'ok',
                'service': 'strata',
                'loaded': True,
                'max_context': 262144,
                'model': 'inkling-2-mini',
                'api_key': True,
            },
        }

    def test_authenticated_loaded_model_reports_ready(self):
        self.respond()
        payload = self.health.check_ready(
            self.models_url, self.health_url, self.key, 'inkling-2-mini', 262144)
        self.assertTrue(payload['loaded'])
        self.assertEqual(self.server.seen, [
            ('/v1/models', f'Bearer {self.key}'),
            ('/health', f'Bearer {self.key}'),
        ])

    def test_auth_failure_is_rejected_without_leaking_key(self):
        self.respond(statuses={'/v1/models': 401})
        with self.assertRaises(self.health.HealthError) as caught:
            self.health.check_ready(
                self.models_url, self.health_url, self.key,
                'inkling-2-mini', 262144)
        self.assertIn('401', str(caught.exception))
        self.assertNotIn(self.key, str(caught.exception))
        self.assertEqual(self.server.seen,
                         [('/v1/models', f'Bearer {self.key}')])

    def test_model_not_ready_is_rejected(self):
        cases = {
            'empty list': {'object': 'list', 'data': []},
            'unloaded': {'object': 'list', 'data': [{
                'id': 'inkling-2-mini', 'status': {'value': 'unloaded'},
                'max_model_len': 262144}]},
            'unknown context': {'object': 'list', 'data': [{
                'id': 'inkling-2-mini', 'status': {'value': 'loaded'}}]},
            'wrong context': {'object': 'list', 'data': [{
                'id': 'inkling-2-mini', 'status': {'value': 'loaded'},
                'max_model_len': 32768}]},
            'wrong alias': {'object': 'list', 'data': [{
                'id': 'other-model', 'status': {'value': 'loaded'},
                'max_model_len': 262144}]},
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                self.respond(models=payload)
                with self.assertRaises(self.health.HealthError):
                    self.health.check_ready(
                        self.models_url, self.health_url, self.key,
                        'inkling-2-mini', 262144)

    def test_official_health_must_report_loaded_true_and_positive_context(self):
        cases = {
            'unloaded': {'status': 'ok', 'service': 'strata',
                         'loaded': False, 'max_context': 262144,
                         'model': 'inkling-2-mini'},
            'zero context': {'status': 'ok', 'service': 'strata',
                             'loaded': True, 'max_context': 0,
                             'model': 'inkling-2-mini'},
            'missing context': {'status': 'ok', 'service': 'strata',
                                'loaded': True, 'model': 'inkling-2-mini'},
            'wrong context': {'status': 'ok', 'service': 'strata',
                              'loaded': True, 'max_context': 32768,
                              'model': 'inkling-2-mini'},
            'wrong model': {'status': 'ok', 'service': 'strata',
                            'loaded': True, 'max_context': 262144,
                            'model': 'other-model'},
        }
        for name, health in cases.items():
            with self.subTest(case=name):
                self.respond(health=health)
                with self.assertRaises(self.health.HealthError):
                    self.health.check_ready(
                        self.models_url, self.health_url, self.key,
                        'inkling-2-mini', 262144)

    def test_main_reads_key_from_environment_and_prints_no_secret(self):
        self.respond()
        env = {'API_KEY': self.key, 'MODEL_ALIAS': 'inkling-2-mini',
               'MAX_CONTEXT': '262144'}
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(self.health, 'MODELS_URL', self.models_url), \
                mock.patch.object(self.health, 'HEALTH_URL', self.health_url), \
                mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.health.main([])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertNotIn(self.key, stdout.getvalue() + stderr.getvalue())
        self.assertEqual(self.server.seen[-1][1], f'Bearer {self.key}')

    def test_main_missing_key_fails_without_request(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.health.main([])
        self.assertNotEqual(code, 0)
        self.assertIn('API_KEY', stderr.getvalue())
        self.assertEqual(self.server.seen, [])


class DockerfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOCKERFILE.read_text()
        cls.inkling = INKLING_DOCKERFILE.read_text()

    def test_base_image_uses_the_same_digest_as_inkling(self):
        digest = re.search(r'ubuntu:24\.04@(sha256:[0-9a-f]{64})', self.inkling)
        self.assertIsNotNone(digest)
        bases = re.findall(r'^FROM\s+ubuntu:24\.04@(sha256:[0-9a-f]{64})',
                           self.text, re.MULTILINE)
        self.assertTrue(bases)
        self.assertEqual(set(bases), {digest.group(1)})

    @staticmethod
    def engine_stage(text):
        start = text.index('ARG STRATA_ROCM_IMAGE=')
        if '# ---- standalone artifact' in text:
            end = text.index('# ---- standalone artifact')
        else:
            end = text.index('FROM ubuntu:24.04@sha256:9c7f200c07e3d4a03e7249d2c16bf66a51120fb876aa2242cf31451412543289 AS fetch')
        return text[start:end].rstrip()

    def test_main_and_engine_stages_are_byte_identical(self):
        self.assertEqual(self.engine_stage(self.text),
                         self.engine_stage(INKLING_DOCKERFILE.with_name(
                             'Dockerfile.inkling-strata-engine').read_text()))
        self.assertIn('-DSTRATA_INK_HIP_EXTRA_FLAGS=-fPIC', self.text)
        self.assertIn(r"printf '%s\n' ld-linux-x86-64.so.2 > /out/system-libs.raw",
                      self.text)

    def test_comgr_seed_is_self_copied_before_the_ldd_closure(self):
        # The real 0.1.70 build failed at "COMGR was not packaged into /out":
        # the queue held the SDK path, but the collector only copies the ldd
        # dependencies it discovers.  The seed must be installed as the
        # /out/libamd_comgr.so.3 self copy and queued as that copy.
        self.assertIn('/opt/rocm/lib/libamd_comgr.so.3', self.text)
        self.assertIn('/out/DYNAMIC.txt', self.text)
        self.assertIn(
            'install -m 0755 "$comgr" /out/libamd_comgr.so.3', self.text)
        self.assertIn(
            "patchelf --set-rpath '$ORIGIN' /out/libamd_comgr.so.3", self.text)
        self.assertIn(
            'queue="/out/strata-inkling /out/libamd_comgr.so.3"', self.text)
        self.assertNotIn('queue="/out/strata-inkling $comgr"', self.text)
        self.assertIn('test -f /out/libamd_comgr.so.3 || {', self.text)
        self.assertIn('LD_LIBRARY_PATH=/out ldd /out/libamd_comgr.so.3',
                      self.text)
        self.assertIn('test -f /opt/strata-engine/libamd_comgr.so.3',
                      self.text)
        self.assertIn('dynamic_entrypoints', self.text)
        self.assertIn('libamd_comgr.so.3', self.text)

    def test_comgr_is_dlopen_smoked_in_the_final_image(self):
        self.assertRegex(
            self.text,
            r"ctypes\.CDLL\('libamd_comgr\.so\.3'\)")

    def test_control_asset_is_still_sha_pinned(self):
        self.assertIn(CONTROL_URL, self.text)
        self.assertIn(CONTROL_SHA256, self.text)
        self.assertIn('/opt/strata-control', self.text)

    def test_bounded_engine_stage_is_pinned_and_replaces_stock_asset(self):
        self.assertIn(ROCM_IMAGE, self.text)
        self.assertIn('FROM ${STRATA_ROCM_IMAGE} AS strata-engine-build',
                      self.text)
        self.assertIn(STRATA_COMMIT, self.text)
        self.assertIn(STRATA_SOURCE_SHA256, self.text)
        self.assertIn(
            'COPY native/strata-kv-policy.hpp '
            '/src/engine/src/inkling2/ink_kv_budget.hpp', self.text)
        self.assertIn(
            'COPY patches/strata-0.1.70-bounded-kv.patch '
            '/tmp/strata-bounded-kv.patch', self.text)
        self.assertIn(f"grep -qx 'strata-inkling {ENGINE_VERSION} {NATIVE_MARKER}'",
                      self.text)
        self.assertIn(
            'COPY --from=strata-engine-build /out/ /opt/strata-engine/',
            self.text)
        self.assertNotIn('FROM scratch', self.text)
        self.assertNotIn('AS artifact', self.text)
        # The stock native release remains provenance only, never downloaded.
        active = '\n'.join(line for line in self.text.splitlines()
                            if not line.lstrip().startswith('#'))
        self.assertNotIn(ENGINE_URL, active)
        self.assertNotIn(
            'strata-inkling-0.1.70-linux-x86_64-hip-rx7900.tar.gz', active)
        self.assertIn(ENGINE_SHA256, self.text)

    def test_bounded_version_marker_is_checked_in_the_final_image(self):
        self.assertIn(
            '/opt/strata-engine/strata-inkling --version', self.text)
        self.assertIn(f'strata-inkling {ENGINE_VERSION} {NATIVE_MARKER}', self.text)

    def test_tokenizer_is_commit_and_sha_pinned(self):
        self.assertIn(TOKENIZER_URL, self.text)
        self.assertIn(TOKENIZER_SHA256, self.text)
        self.assertIn('strata-engine/Inkling-2-Mini-Strata', self.text)

    def test_private_python_and_official_server_are_smoke_checked(self):
        self.assertIn('/opt/strata-control/python/bin/python3', self.text)
        self.assertIn('import serve.server', self.text)
        self.assertIn('-m serve.server --help', self.text)
        self.assertIn('/opt/strata-engine/strata-inkling --help', self.text)
        self.assertIn(
            'LD_LIBRARY_PATH=/opt/strata-engine:/opt/strata-control/python/lib',
            self.text)

    def test_runtime_system_libraries_cover_the_bounded_engine(self):
        for package in (
            'libgomp1', 'libnuma1', 'libstdc++6', 'libdrm2',
            'libdrm-amdgpu1', 'libelf1t64', 'libzstd1', 'libpci3',
            'libtinfo6', 'libatomic1',
        ):
            with self.subTest(package=package):
                self.assertIn(package, self.text)

    def test_runtime_adapter_is_integrated_at_the_pinned_path(self):
        # The adapter itself belongs to the separate policy/overlay unit.
        self.assertIn(
            'COPY scripts/inkling_strata_runtime.py '
            '/usr/local/lib/inkling_strata_runtime.py', self.text)
        self.assertIn('py_compile', self.text)
        self.assertIn('/usr/local/lib/inkling_strata_runtime.py', self.text)

    def test_runtime_contract_and_no_legacy_retag(self):
        self.assertIn('EXPOSE 8080', self.text)
        self.assertIn('HEALTHCHECK', self.text)
        self.assertIn('/usr/local/lib/serve-inkling-strata.py', self.text)
        self.assertIn('/usr/local/bin/healthcheck-inkling-strata', self.text)
        self.assertIn(
            'ENTRYPOINT ["/opt/strata-control/python/bin/python3", '
            '"/usr/local/lib/serve-inkling-strata.py"]', self.text)
        self.assertIn('CMD ["--serve"]', self.text)
        self.assertNotIn('inkling-coolify:hip-e07', self.text)
        self.assertNotRegex(self.text, r'curl[^\n|]*\|\s*(?:ba)?sh\b')
        self.assertNotIn('pip install', self.text)
        self.assertNotIn('--api-key', self.text)


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compose = yaml.safe_load(RECIPE.read_text())
        cls.service = cls.compose['services']['inkling']

    def test_image_build_and_command_are_pinned(self):
        self.assertEqual(set(self.compose['services']), {'inkling'})
        self.assertEqual(self.service['image'], 'inkling-candidate:strata-0.1.70-bounded-kv4')
        self.assertEqual(self.service['pull_policy'], 'never')
        self.assertEqual(self.service['build']['context'], '../../..')
        self.assertEqual(self.service['build']['dockerfile'],
                         'Dockerfile.inkling-strata-agents')
        self.assertEqual(self.service['command'], ['--serve'])
        self.assertEqual(self.service['restart'], 'unless-stopped')
        self.assertEqual(self.service['stop_grace_period'], '5m')

    def test_devices_groups_and_resource_limits_are_the_candidate(self):
        self.assertEqual(self.service['devices'], ['/dev/kfd', '/dev/dri'])
        self.assertEqual(self.service['group_add'], ['985', '989'])
        self.assertEqual(self.service['shm_size'], '1gb')
        self.assertEqual(self.service['mem_limit'], '17g')
        self.assertEqual(self.service['memswap_limit'], '17g')
        self.assertEqual(self.service['cpu_shares'], 512)
        self.assertEqual(self.service['tmpfs'], ['/run:size=64m,mode=0700'])

    def test_ports_are_loopback_only_and_expose_the_service_port(self):
        self.assertEqual(self.service['ports'], ['127.0.0.1:18080:8080'])
        self.assertEqual(self.service['expose'], ['8080'])

    def test_explicit_entrypoint_and_probe_are_visible(self):
        self.assertEqual(self.service['entrypoint'], [
            '/opt/strata-control/python/bin/python3',
            '/usr/local/lib/serve-inkling-strata.py',
        ])
        self.assertEqual(self.service['command'], ['--serve'])
        healthcheck = self.service['healthcheck']
        self.assertEqual(healthcheck['test'], [
            'CMD',
            '/opt/strata-control/python/bin/python3',
            '/usr/local/bin/healthcheck-inkling-strata',
        ])
        self.assertEqual(healthcheck['interval'], '30s')
        self.assertEqual(healthcheck['timeout'], '10s')
        self.assertEqual(healthcheck['start_period'], '30m')
        self.assertEqual(healthcheck['retries'], 3)

    def test_non_secret_environment_is_all_literal(self):
        environment = self.service['environment']
        self.assertEqual(set(environment), set(EXPECTED_ENVIRONMENT))
        for name, expected in EXPECTED_ENVIRONMENT.items():
            with self.subTest(variable=name):
                self.assertEqual(str(environment[name]), expected)
                if name != 'API_KEY':
                    self.assertNotIn('${', str(environment[name]))
        self.assertTrue(environment['API_KEY'].startswith('${API_KEY'))
        self.assertNotIn('TOTAL_CONTEXT', environment)
        self.assertFalse(any('POLICY' in key for key in environment))

    def test_shared_paged_context_descriptor_is_declared(self):
        self.assertEqual(
            self.service['x-inkling-runtime'],
            {'engine': 'strata-inkling', 'context_mode': 'shared-paged'},
        )

    def test_model_mount_is_read_only_and_never_created(self):
        volumes = self.service['volumes']
        self.assertEqual(len(volumes), 1)
        volume = volumes[0]
        self.assertEqual(volume['type'], 'bind')
        self.assertEqual(volume['source'], '/home/ash/models/inkling-2-mini')
        self.assertEqual(volume['target'], '/models')
        self.assertTrue(volume['read_only'])
        self.assertFalse(volume['bind']['create_host_path'])

    def test_logging_is_bounded(self):
        logging = self.service['logging']
        self.assertEqual(logging['driver'], 'json-file')
        self.assertEqual(logging['options']['max-size'], '10m')
        self.assertEqual(logging['options']['max-file'], '3')

    @staticmethod
    def _load_projection():
        spec = importlib.util.spec_from_file_location(
            'deployment_recipe_guard', SCRIPTS / 'deployment_recipe.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def _read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def _assert_conditional_promotion_contract(self, recipe_dir, project, baseline):
        recipe_dir = Path(recipe_dir)
        target_path = recipe_dir / 'coolify.json'
        qualification_path = recipe_dir / 'qualification.json'
        if not target_path.is_file():
            # No target means no deployment.  A pending qualification file is
            # allowed as transition evidence while the target is being written;
            # any other qualification state without a target is inconsistent.
            if qualification_path.is_file():
                qualification = self._read_json(qualification_path)
                self.assertEqual(qualification.get('status'),
                                 PENDING_QUALIFICATION)
                self.assertIs(
                    qualification.get('full_256k_capacity_proved'), False)
            return

        self.assertTrue(qualification_path.is_file(),
                        'a Coolify target requires qualification.json')
        target = self._read_json(target_path)
        qualification = self._read_json(qualification_path)
        self.assertEqual(target.get('schema_version'), 1)
        for key in ('service_uuid', 'service_name', 'domain', 'local_url',
                    'container_name'):
            with self.subTest(field=key):
                self.assertEqual(target.get(key), baseline[key])

        self.assertIn(qualification.get('status'), QUALIFICATION_STATUSES)
        self.assertIs(qualification.get('full_256k_capacity_proved'), False)

        compose = yaml.safe_load(
            (recipe_dir / 'compose.yaml').read_text(encoding='utf-8'))
        service = compose['services'][target['service_name']]
        image = qualification.get('image')
        self.assertIsInstance(image, dict)
        self.assertEqual(image.get('tag'), service['image'])
        self.assertEqual(image.get('id'), target['image_id'])
        image_service = image.get('service', qualification.get('service'))
        if image_service is not None:
            self.assertEqual(image_service, target['service_name'])

        bundle = project.project('archlinux', recipe_dir.name)
        self.assertEqual(bundle['target'], target)
        projected = bundle['compose']['services'][target['service_name']]
        policy = project.shared_runtime_policy(projected)
        self.assertEqual(policy, EXPECTED_SHARED_POLICY)
        self.assertEqual(policy['slot_limits'], (163840, 65536, 65536, 65536))

    def test_coolify_target_and_qualification_are_conditional(self):
        baseline = self._read_json(BASELINE_TARGET)
        project = self._load_projection()
        self._assert_conditional_promotion_contract(
            RECIPE_DIR, project, baseline)

    def test_conditional_contract_accepts_target_fixture(self):
        baseline = self._read_json(BASELINE_TARGET)
        project = self._load_projection()
        compose = yaml.safe_load(RECIPE.read_text(encoding='utf-8'))
        service = compose['services']['inkling']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recipe_dir = root / 'recipes' / 'archlinux' / 'inkling-strata-fast'
            recipe_dir.mkdir(parents=True)
            (recipe_dir / 'compose.yaml').write_text(
                RECIPE.read_text(encoding='utf-8'), encoding='utf-8')
            target = dict(baseline)
            target['image_id'] = 'sha256:' + 'a' * 64
            (recipe_dir / 'coolify.json').write_text(
                json.dumps(target, indent=1) + '\n', encoding='utf-8')
            qualification = {
                'status': PENDING_QUALIFICATION,
                'full_256k_capacity_proved': False,
                'image': {
                    'tag': service['image'],
                    'id': target['image_id'],
                    'service': target['service_name'],
                },
            }
            (recipe_dir / 'qualification.json').write_text(
                json.dumps(qualification, indent=1) + '\n', encoding='utf-8')
            with mock.patch.object(project, 'ROOT', root):
                self._assert_conditional_promotion_contract(
                    recipe_dir, project, baseline)

    def test_pending_qualification_without_target_is_transition_evidence(self):
        baseline = self._read_json(BASELINE_TARGET)
        project = self._load_projection()
        with tempfile.TemporaryDirectory() as temporary:
            recipe_dir = Path(temporary) / 'recipes' / 'archlinux' / 'inkling-strata-fast'
            recipe_dir.mkdir(parents=True)
            (recipe_dir / 'qualification.json').write_text(json.dumps({
                'status': PENDING_QUALIFICATION,
                'full_256k_capacity_proved': False,
            }) + '\n', encoding='utf-8')
            self._assert_conditional_promotion_contract(
                recipe_dir, project, baseline)


class FilesAndScopeTests(unittest.TestCase):
    def test_expected_new_files_exist(self):
        for path in (
            ROOT / 'Dockerfile.inkling-strata',
            SCRIPTS / 'serve-inkling-strata.py',
            SCRIPTS / 'healthcheck-inkling-strata.py',
            RECIPE,
            ROOT / 'tests' / 'test_serve_inkling_strata.py',
        ):
            with self.subTest(path=path):
                self.assertTrue(path.is_file())

    def test_recipe_does_not_reference_an_old_candidate_tag(self):
        text = RECIPE.read_text()
        self.assertNotIn('inkling-coolify:hip-e07', text)
        self.assertNotIn('strata-0.1.66-serve', text)
        self.assertNotIn('strata-0.1.66-bounded-kv1', text)
        self.assertNotIn('1048576', text)


if __name__ == '__main__':
    unittest.main()
