"""Contract tests for the local Inkling performance A/B recipes.

The tests parse YAML only. They never start Docker, inspect the literal host
paths, read credentials, or contact a network. Comments are ignored for the
parity test; separate checks keep the benchmark recipes' operating notes from
silently disappearing.
"""
import copy
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHLINUX = ROOT / 'recipes' / 'archlinux'
BASELINE_RECIPE = ARCHLINUX / 'inkling' / 'compose.yaml'
UB16_DIR = ARCHLINUX / 'inkling-ub16'
UB16_RECIPE = UB16_DIR / 'compose.yaml'
UB4_DIR = ARCHLINUX / 'inkling-ub4'
UB4_RECIPE = UB4_DIR / 'compose.yaml'
NATIVE_DIR = ARCHLINUX / 'inkling-strata-screen'
NATIVE_RECIPE = NATIVE_DIR / 'compose.yaml'
LLAMA_DIR = ARCHLINUX / 'inkling-llama-screen'
LLAMA_RECIPE = LLAMA_DIR / 'compose.yaml'

IMAGE = 'inkling-coolify:hip-e07'
IMAGE_ID = ('sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5'
            'cab69ed18c8e645')
ENGINE_SOURCE = (
    '/home/ash/.local/share/strata/components/shapes/inkling2/engine/'
    '0.1.66-linux-x86_64-hip-rx7900'
)
MODEL_SOURCE = '/home/ash/models/inkling-2-mini'
HDD_MODEL_SOURCE = '/mnt/hdd/models/inkling-2-mini'
BENCH_COMMAND = [
    '--bench',
    '--native',
    '/models/Inkling-2-Mini-SQ-10.strata',
    '--max-context',
    '32768',
    '--parallel',
    '1',
    '--kv',
    'fp8',
    '--prompt-len',
    '1024',
    '--gen',
    '256',
    '--vram-experts-gb',
    '8.6',
    '--ram-experts-gb',
    '0',
    '--vram-reserve-mib',
    '3072',
    '--cpu-threads',
    '6',
    '--draft',
    'off',
]
LLAMA_COMMAND = [
    '-m',
    '/models/Inkling-2-Mini-UD-Q3_K_XL.gguf',
    '-ngl',
    '99',
    '-ctk',
    'q4_0',
    '-ctv',
    'q4_0',
    '-fa',
    'on',
    '-lm',
    'none',
    '-b',
    '128',
    '-ub',
    '128',
    '-t',
    '6',
    '-p',
    '1024',
    '-n',
    '256',
    '-r',
    '3',
    '-o',
    'json',
]


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


class UbatchRecipeTests(unittest.TestCase):
    def setUp(self):
        self.baseline = read_yaml(BASELINE_RECIPE)
        self.ub16 = read_yaml(UB16_RECIPE)

    def test_ub16_is_canonical_recipe_with_only_ubatch_changed(self):
        expected = copy.deepcopy(self.baseline)
        expected['services']['inkling']['environment']['UBATCH_SIZE'] = '16'
        self.assertEqual(self.ub16, expected)

    def test_environment_diff_is_only_ubatch(self):
        baseline_environment = self.baseline['services']['inkling']['environment']
        ub16_environment = self.ub16['services']['inkling']['environment']
        differences = {
            key: (baseline_environment.get(key), ub16_environment.get(key))
            for key in set(baseline_environment) | set(ub16_environment)
            if baseline_environment.get(key) != ub16_environment.get(key)
        }
        self.assertEqual(differences, {'UBATCH_SIZE': ('1', '16')})

    def test_canonical_baseline_keeps_ubatch_one(self):
        environment = self.baseline['services']['inkling']['environment']
        self.assertEqual(environment['UBATCH_SIZE'], '1')

    def test_ub16_has_literal_values_and_no_coolify_target(self):
        for value in strings(self.ub16):
            if value == '${API_KEY:?set API_KEY}':
                continue
            self.assertNotIn('${', value)
        self.assertFalse((UB16_DIR / 'coolify.json').exists())

    def test_ub4_is_canonical_recipe_with_only_ubatch_changed(self):
        expected = copy.deepcopy(self.baseline)
        expected['services']['inkling']['environment']['UBATCH_SIZE'] = '4'
        self.assertEqual(read_yaml(UB4_RECIPE), expected)

    def test_ub4_has_literal_values_and_no_coolify_target(self):
        ub4 = read_yaml(UB4_RECIPE)
        for value in strings(ub4):
            if value == '${API_KEY:?set API_KEY}':
                continue
            self.assertNotIn('${', value)
        self.assertFalse((UB4_DIR / 'coolify.json').exists())


class NativeBenchmarkRecipeTests(unittest.TestCase):
    def setUp(self):
        self.compose = read_yaml(NATIVE_RECIPE)
        self.service = self.compose['services']['inkling-strata-screen']

    def test_recipe_declares_only_the_benchmark_service(self):
        self.assertEqual(set(self.compose), {'services'})
        self.assertEqual(set(self.compose['services']), {'inkling-strata-screen'})
        self.assertEqual(set(self.service), {
            'image', 'pull_policy', 'entrypoint', 'command', 'restart',
            'stop_grace_period', 'healthcheck', 'network_mode', 'devices',
            'group_add', 'shm_size', 'mem_limit', 'memswap_limit',
            'cpu_shares', 'environment', 'volumes',
        })

    def test_pinned_local_image_is_never_pulled_or_built(self):
        self.assertEqual(self.service['image'], IMAGE)
        self.assertEqual(self.service['pull_policy'], 'never')
        self.assertNotIn('build', self.service)
        self.assertIn(IMAGE_ID, NATIVE_RECIPE.read_text(encoding='utf-8'))

    def test_entrypoint_and_benchmark_options_are_literal(self):
        self.assertEqual(self.service['entrypoint'], ['/opt/strata/strata-inkling'])
        self.assertEqual(self.service['command'], BENCH_COMMAND)
        self.assertEqual(self.service['entrypoint'] + BENCH_COMMAND, [
            '/opt/strata/strata-inkling', *BENCH_COMMAND,
        ])

    def test_max_context_is_explicit_and_source_controlled(self):
        command = self.service['command']
        self.assertEqual(command.count('--max-context'), 1)
        index = command.index('--max-context')
        self.assertEqual(command[index:index + 2], ['--max-context', '32768'])
        self.assertEqual(command[command.index('--parallel') + 1], '1')

    def test_process_is_one_shot_and_has_no_healthcheck(self):
        self.assertEqual(self.service['restart'], 'no')
        self.assertEqual(self.service['stop_grace_period'], '30s')
        self.assertEqual(self.service['healthcheck'], {'disable': True})

    def test_benchmark_has_no_public_network_or_exposure(self):
        self.assertEqual(self.service['network_mode'], 'none')
        for key in ('ports', 'expose', 'networks', 'labels'):
            self.assertNotIn(key, self.service)

    def test_devices_and_groups_are_fixed_host_ids(self):
        self.assertEqual(self.service['devices'], ['/dev/kfd', '/dev/dri'])
        self.assertEqual(self.service['group_add'], ['985', '989'])

    def test_container_resources_match_the_baseline_backstop(self):
        self.assertEqual(self.service['mem_limit'], '17g')
        self.assertEqual(self.service['memswap_limit'], '17g')
        self.assertEqual(self.service['cpu_shares'], 512)
        self.assertEqual(self.service['shm_size'], '1gb')

    def test_environment_is_literal_and_has_no_api_key(self):
        self.assertEqual(self.service['environment'], {
            'ROCR_VISIBLE_DEVICES': '0',
            'LD_LIBRARY_PATH': '/opt/strata:/opt/llama',
        })
        self.assertNotIn('env_file', self.service)

    def test_engine_and_active_model_are_read_only_literal_binds(self):
        self.assertEqual(self.service['volumes'], [
            {
                'type': 'bind',
                'source': ENGINE_SOURCE,
                'target': '/opt/strata',
                'read_only': True,
                'bind': {'create_host_path': False},
            },
            {
                'type': 'bind',
                'source': MODEL_SOURCE,
                'target': '/models',
                'read_only': True,
                'bind': {'create_host_path': False},
            },
        ])

    def test_engine_version_and_model_path_are_pinned_in_the_command(self):
        self.assertIn(ENGINE_SOURCE, [volume['source']
                                      for volume in self.service['volumes']])
        self.assertIn('/models/Inkling-2-Mini-SQ-10.strata',
                      self.service['command'])

    def test_no_coolify_target_or_interpolation(self):
        self.assertFalse((NATIVE_DIR / 'coolify.json').exists())
        for value in strings(self.compose):
            self.assertNotIn('${', value)
            self.assertNotIn('$', value)

    def test_comments_state_scope_and_prerequisites(self):
        text = NATIVE_RECIPE.read_text(encoding='utf-8')
        lowered = ' '.join(text.lower().replace('#', ' ').split())
        for phrase in (
            'synthetic', 'microbenchmark', 'not a serving deployment',
            'not a qualification', 'stop', 'baseline', 'hdd',
            'stage-model.py', 'larger-context capability', '32,768',
            'every slot in full', 'raises the allocation', 'stdin/stdout',
            '2e87c08db18a', 'a34979f',
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, lowered)
        self.assertNotIn('32k', lowered)


class LlamaScreenRecipeTests(unittest.TestCase):
    def setUp(self):
        self.compose = read_yaml(LLAMA_RECIPE)
        self.service = self.compose['services']['inkling-llama-screen']

    def test_recipe_declares_only_the_screen_service(self):
        self.assertEqual(set(self.compose), {'services'})
        self.assertEqual(set(self.compose['services']), {'inkling-llama-screen'})
        self.assertEqual(set(self.service), {
            'image', 'pull_policy', 'entrypoint', 'command', 'restart',
            'stop_grace_period', 'healthcheck', 'network_mode', 'devices',
            'group_add', 'shm_size', 'mem_limit', 'memswap_limit',
            'cpu_shares', 'environment', 'volumes',
        })

    def test_pinned_local_image_is_never_pulled_or_built(self):
        self.assertEqual(self.service['image'], IMAGE)
        self.assertEqual(self.service['pull_policy'], 'never')
        self.assertNotIn('build', self.service)
        self.assertIn(IMAGE_ID, LLAMA_RECIPE.read_text(encoding='utf-8'))

    def test_llama_bench_entrypoint_and_exact_options(self):
        self.assertEqual(self.service['entrypoint'], ['/opt/llama/llama-bench'])
        self.assertEqual(self.service['command'], LLAMA_COMMAND)
        self.assertIn('/models/Inkling-2-Mini-UD-Q3_K_XL.gguf',
                      self.service['command'])

    def test_process_is_one_shot_and_has_no_healthcheck(self):
        self.assertEqual(self.service['restart'], 'no')
        self.assertEqual(self.service['stop_grace_period'], '30s')
        self.assertEqual(self.service['healthcheck'], {'disable': True})

    def test_screen_has_no_public_network_or_exposure(self):
        self.assertEqual(self.service['network_mode'], 'none')
        for key in ('ports', 'expose', 'networks', 'labels'):
            self.assertNotIn(key, self.service)

    def test_devices_and_groups_are_fixed_host_ids(self):
        self.assertEqual(self.service['devices'], ['/dev/kfd', '/dev/dri'])
        self.assertEqual(self.service['group_add'], ['985', '989'])

    def test_container_resources_match_the_native_benchmark(self):
        self.assertEqual(self.service['mem_limit'], '17g')
        self.assertEqual(self.service['memswap_limit'], '17g')
        self.assertEqual(self.service['cpu_shares'], 512)
        self.assertEqual(self.service['shm_size'], '1gb')

    def test_environment_is_rocm_only(self):
        self.assertEqual(self.service['environment'], {
            'ROCR_VISIBLE_DEVICES': '0',
        })
        self.assertNotIn('API_KEY', self.service['environment'])
        self.assertFalse(any(key.startswith('LLAMA_ARG')
                             for key in self.service['environment']))

    def test_model_is_the_read_only_hdd_bind(self):
        self.assertEqual(self.service['volumes'], [
            {
                'type': 'bind',
                'source': HDD_MODEL_SOURCE,
                'target': '/models',
                'read_only': True,
                'bind': {'create_host_path': False},
            },
        ])

    def test_no_engine_mount_no_coolify_target_and_literal_values(self):
        self.assertNotIn('/opt/strata', str(self.service))
        self.assertFalse((LLAMA_DIR / 'coolify.json').exists())
        for value in strings(self.compose):
            self.assertNotIn('${', value)
            self.assertNotIn('$', value)

    def test_comments_state_scope_and_differences(self):
        text = LLAMA_RECIPE.read_text(encoding='utf-8')
        lowered = ' '.join(text.lower().replace('#', ' ').split())
        for phrase in (
            'synthetic', 'all-gpu', 'short', 'not a serving deployment',
            'not a semantic', 'four 256k', 'same model bytes', 'placement',
            'microbatch', 'short context', 'no http endpoint',
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, lowered)


if __name__ == '__main__':
    unittest.main()
