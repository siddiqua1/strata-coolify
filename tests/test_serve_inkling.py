"""Launcher, canonical recipe, and restore-wrapper contract tests."""
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTER_EXPERTS = r'^blk\.([0-5]|1[89]|2[0-3])\.ffn_.*exps.*=CPU'


class ServeInklingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / 'models'
        self.models.mkdir()
        (self.models / 'fake.gguf').write_bytes(b'GGUF\0')
        self.keyfile = self.root / 'api-key'
        self.record = self.root / 'argv.json'
        server = self.root / 'fake-server'
        server.write_text(
            f'#!{sys.executable}\n'
            'import json, os, sys\n'
            'from pathlib import Path\n'
            'Path(os.environ["ARGV_RECORD"]).write_text(json.dumps({\n'
            '    "argv": sys.argv[1:], "api_key_present": "API_KEY" in os.environ}))\n'
        )
        server.chmod(0o700)
        # Change only absolute runtime paths; keep the actual shell logic intact.
        launcher = (ROOT / 'scripts' / 'serve-inkling.sh').read_text()
        for original, replacement in (
            ('/models', str(self.models)),
            ('/run/inkling-api-key', str(self.keyfile)),
            ('/opt/llama/llama-server', str(server)),
        ):
            launcher = launcher.replace(original, replacement)
        self.launcher = self.root / 'serve-inkling.sh'
        self.launcher.write_text(launcher)
        # Do not inherit credentials or launcher configuration from the host.
        self.env = {
            'PATH': os.defpath, 'API_KEY': 'fixture-bearer-not-a-real-secret',
            'MODEL_FILE': 'fake.gguf', 'MODEL_SIZE_BYTES': '5',
            'ARGV_RECORD': str(self.record),
        }

    def launch(self, extra=(), **environment):
        return subprocess.run(
            ['/bin/sh', str(self.launcher), *extra],
            env={**self.env, **environment}, capture_output=True, text=True,
            timeout=10,
        )

    def argv(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.record.read_text())['argv']

    def value(self, argv, flag):
        return argv[argv.index(flag) + 1]

    def test_gpu_loop_experts_uses_only_outer_cpu_override(self):
        argv = self.argv(self.launch(MOE_PLACEMENT='gpu-loop-experts'))
        self.assertNotIn('--cpu-moe', argv)
        self.assertEqual(self.value(argv, '--override-tensor'), OUTER_EXPERTS)
        self.assertEqual(self.value(argv, '--n-gpu-layers'), 'all')
        self.assertEqual(self.value(argv, '--moe-cache-mib'), '0')

    def assert_rejected(self, result, diagnostic):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(diagnostic, result.stderr)
        self.assertFalse(self.record.exists())
        self.assertNotIn(self.env['API_KEY'], result.stdout + result.stderr)

    def test_legacy_cpu_experts_remains_default(self):
        for environment in ({}, {'MOE_PLACEMENT': 'cpu-experts'}):
            with self.subTest(environment=environment):
                argv = self.argv(self.launch(**environment))
                self.assertEqual(argv.count('--cpu-moe'), 1)
                self.assertNotIn('--override-tensor', argv)
                self.assertEqual(self.value(argv, '--moe-cache-mib'), '6656')

    def test_context_four_slots_fit_and_sampling_defaults_unchanged(self):
        for mode in ('cpu-experts', 'gpu-loop-experts'):
            with self.subTest(mode=mode):
                argv = self.argv(self.launch(MOE_PLACEMENT=mode))
                expected = {
                    '--ctx-size': '1048576', '--parallel': '4', '--fit': 'off',
                    '--n-gpu-layers': 'all', '--load-mode': 'none',
                    '--cache-type-k': 'q4_0', '--cache-type-v': 'q4_0',
                    '--flash-attn': 'on', '--batch-size': '128', '--ubatch-size': '1',
                    '--cache-ram': '0', '--ctx-checkpoints': '1',
                    '--threads': '6', '--threads-batch': '8',
                    '--temp': '1.0', '--top-p': '1.0', '--top-k': '0', '--min-p': '0.0',
                }
                for flag, value in expected.items():
                    self.assertEqual(self.value(argv, flag), value)
                for flag in ('--no-kv-unified', '--no-context-shift', '--jinja',
                             '--metrics', '--slots'):
                    self.assertIn(flag, argv)

    def test_secret_is_keyfile_only(self):
        for mode in ('cpu-experts', 'gpu-loop-experts'):
            with self.subTest(mode=mode):
                result = self.launch(MOE_PLACEMENT=mode)
                argv = self.argv(result)
                self.assertEqual(self.value(argv, '--api-key-file'), str(self.keyfile))
                self.assertNotIn('--api-key', argv)
                self.assertFalse(json.loads(self.record.read_text())['api_key_present'])
                self.assertNotIn(self.env['API_KEY'], json.dumps(argv) + result.stdout + result.stderr)
                self.assertEqual(self.keyfile.read_text(), self.env['API_KEY'] + '\n')
                self.assertEqual(stat.S_IMODE(self.keyfile.stat().st_mode), 0o600)

    def test_extra_arguments_preserved(self):
        for mode in ('cpu-experts', 'gpu-loop-experts'):
            with self.subTest(mode=mode):
                argv = self.argv(self.launch(('-lv', '4'), MOE_PLACEMENT=mode))
                self.assertEqual(argv[-2:], ['-lv', '4'])

    def test_unknown_mode_fails_closed_without_echoing_value(self):
        invalid = 'not-a-mode-sensitive-value'
        result = self.launch(MOE_PLACEMENT=invalid)
        self.assert_rejected(result, 'Unknown MOE_PLACEMENT')
        self.assertNotIn(invalid, result.stdout + result.stderr)

    def test_gpu_loop_experts_rejects_nonzero_cache(self):
        for cache in ('1024', '1', '-1', 'invalid-sensitive-value'):
            with self.subTest(cache=cache):
                result = self.launch(MOE_PLACEMENT='gpu-loop-experts', MOE_CACHE_MIB=cache)
                self.assert_rejected(result, 'requires MOE_CACHE_MIB=0')
                self.assertNotIn(cache, result.stdout + result.stderr)

    def test_gpu_loop_experts_accepts_explicit_zero_cache(self):
        argv = self.argv(self.launch(MOE_PLACEMENT='gpu-loop-experts', MOE_CACHE_MIB='0'))
        self.assertEqual(self.value(argv, '--moe-cache-mib'), '0')

    def test_gpu_loop_experts_rejects_cpu_placement_environment(self):
        for variable in ('LLAMA_ARG_CPU_MOE', 'LLAMA_ARG_N_CPU_MOE'):
            for value in ('1', '0', '', 'sensitive-environment-value'):
                with self.subTest(variable=variable, value=value):
                    result = self.launch(MOE_PLACEMENT='gpu-loop-experts', **{variable: value})
                    self.assert_rejected(result, 'conflicts with LLAMA_ARG_CPU_MOE')
                    self.assertNotIn('sensitive-environment-value', result.stdout + result.stderr)

    def test_gpu_loop_experts_rejects_cpu_placement_extra_flags(self):
        for extra in (
            ('--cpu-moe',), ('--cpu-moe=1',), ('-cmoe',),
            ('--n-cpu-moe', '24'), ('--n-cpu-moe=24',), ('-ncmoe', '24'),
            ('--override-tensor', 'sensitive-regex=CPU'),
            ('--override-tensor=sensitive-regex=CPU',),
            ('-ot', 'sensitive-regex=CPU'), ('-ot=sensitive-regex=CPU',),
        ):
            with self.subTest(extra=extra):
                result = self.launch(extra, MOE_PLACEMENT='gpu-loop-experts')
                self.assert_rejected(result, 'conflicts with CPU')
                self.assertNotIn('sensitive-regex', result.stdout + result.stderr)

    def test_size_guard_still_rejects_incomplete_fixture(self):
        result = self.launch(MODEL_SIZE_BYTES='6')
        self.assert_rejected(result, 'Model size does not match')

    def test_missing_model_guard_still_rejects(self):
        result = self.launch(MODEL_FILE='missing.gguf')
        self.assert_rejected(result, 'Model is missing or unreadable')

    def test_canonical_recipe_pins_qualified_literal_configuration(self):
        recipe = ROOT / 'recipes' / 'archlinux' / 'inkling' / 'compose.yaml'
        compose = yaml.safe_load(recipe.read_text())
        service = compose['services']['inkling']

        self.assertEqual(service['image'], 'inkling-coolify:hip-e07')
        self.assertEqual(service['pull_policy'], 'never')
        self.assertEqual(service['ports'], ['127.0.0.1:18080:8080'])
        self.assertEqual(service['build']['context'], '../../..')

        environment = service['environment']
        qualified = {
            'MODEL_FILE': 'Inkling-2-Mini-UD-Q3_K_XL.gguf',
            'TOTAL_CONTEXT': '1048576',
            'PARALLEL': '4',
            'KV_K': 'q4_0',
            'KV_V': 'q4_0',
            'MOE_PLACEMENT': 'cpu-experts',
            'MOE_CACHE_MIB': '6656',
            'LLAMA_ARG_MOE_CACHE_CPU_SHARE': '0',
            'CTX_CHECKPOINTS': '1',
            'BATCH_SIZE': '128',
            'UBATCH_SIZE': '1',
            'THREADS': '6',
            'THREADS_BATCH': '8',
            'LOAD_MODE': 'none',
            'ROCR_VISIBLE_DEVICES': '0',
        }
        for name, expected in qualified.items():
            with self.subTest(variable=name):
                self.assertEqual(str(environment[name]), expected)
                self.assertNotIn('${', str(environment[name]))
        # The bearer stays an environment requirement, never a literal in the recipe.
        self.assertTrue(environment['API_KEY'].startswith('${API_KEY'))

    def test_canonical_strata_recipe_is_local_only(self):
        recipe = ROOT / 'recipes' / 'archlinux' / 'strata' / 'compose.yaml'
        compose = yaml.safe_load(recipe.read_text())
        service = compose['services']['strata']

        self.assertEqual(service['ports'], ['127.0.0.1:18081:8080'])
        self.assertFalse((recipe.parent / 'coolify.json').exists())


class RestoreRecipeWrapperTests(unittest.TestCase):
    def load_wrapper(self):
        self.projected = []
        fake = types.ModuleType('deployment_recipe')

        def project(machine, recipe):
            self.projected.append((machine, recipe))
            return {'machine': machine, 'recipe': recipe}

        fake.project = project
        original_path = list(sys.path)
        try:
            with mock.patch.dict(sys.modules, {'deployment_recipe': fake}):
                spec = importlib.util.spec_from_file_location(
                    'restore_inkling_recipe',
                    ROOT / 'scripts' / 'restore-inkling-recipe.py')
                wrapper = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(wrapper)
        finally:
            sys.path[:] = original_path
        return wrapper

    def test_default_timeout_and_dry_run_forwarding(self):
        wrapper = self.load_wrapper()
        with mock.patch.object(wrapper.subprocess, 'run') as run, \
                mock.patch.object(sys, 'argv',
                                  ['restore-inkling-recipe.py', '--dry-run']):
            run.return_value.returncode = 0
            self.assertEqual(wrapper.main(), 0)

        command = run.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[1], str(ROOT / 'scripts' / 'deploy-coolify.py'))
        self.assertTrue(command[2].endswith('inkling.json'))
        self.assertEqual(command[3:], ['--dry-run', '--timeout', '900'])
        self.assertEqual(run.call_args.kwargs['cwd'], ROOT)
        self.assertFalse(Path(command[2]).exists())
        self.assertEqual(self.projected, [('archlinux', 'inkling')])


if __name__ == '__main__':
    unittest.main()
