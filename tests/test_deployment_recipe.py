"""Contract tests for machine recipes and deterministic Coolify projection.

The tests never start Docker, open a socket, or read credentials.  They treat
the projection as a pure function: recipe files in, one JSON bundle out.
"""
import copy
import importlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
try:
    deployment_recipe = importlib.import_module('deployment_recipe')
except Exception:  # The first red run deliberately starts without the module.
    deployment_recipe = None

MACHINE = 'archlinux'
RECIPE = 'inkling'
INKLING_DIR = ROOT / 'recipes' / MACHINE / RECIPE
STRATA_DIR = ROOT / 'recipes' / MACHINE / 'strata'
SNAPSHOT = ROOT / 'experiments' / 'inkling' / 'recipes' / 'qualified-llamacpp-hip-q3.json'
QUALIFICATION = INKLING_DIR / 'qualification.json'
API_KEY_PLACEHOLDER = r'^\$\{API_KEY(?::\?[^}]*)?\}$'

SHARED_DESCRIPTOR = {
    'engine': 'strata-inkling',
    'context_mode': 'shared-paged',
}
# The native SQ-10 serving candidate. These are recipe literals, not derived
# from TOTAL_CONTEXT, and they describe one long slot plus three short ones.
SHARED_ENVIRONMENT = {
    'MODEL_FILE': 'Inkling-2-Mini-SQ-10.strata',
    'MODEL_ALIAS': 'inkling-2-mini',
    'MAX_CONTEXT': '262144',
    'PARALLEL': '4',
    'KV_CACHE_TYPE': 'fp8',
    'DRAFT_MODE': 'off',
    'GPU_EXPERTS_GIB': '8.6',
    'CPU_EXPERTS_GIB': '0',
    'CPU_THREADS': '6',
    'STRATA_KV_TOKEN_BUDGET': '360448',
    'STRATA_KV_SHORT_CONTEXT': '32768',
    'STRATA_KV_LONG_SLOT': '0',
    'STRATA_KV_STRICT_DEVICE': '1',
    'STRATA_KV_PREALLOCATE': '1',
    'ROCR_VISIBLE_DEVICES': '0',
}


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def serialized(bundle):
    return json.dumps(bundle, indent=2, sort_keys=True) + '\n'


def canonical_target():
    return {
        'schema_version': 1,
        'service_uuid': '7apmlm8onj5j6qzy9gfrnrwr',
        'service_name': 'inkling',
        'container_name': 'inkling-7apmlm8onj5j6qzy9gfrnrwr',
        'domain': 'http://llm.ash-siddiqui.com',
        'local_url': 'http://127.0.0.1:18080',
        'image_id': 'sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5cab69ed18c8e645',
        'api_url': 'http://127.0.0.1:8000/api/v1',
    }


def write_recipe(root, compose, target):
    directory = Path(root) / 'recipes' / MACHINE / RECIPE
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'compose.yaml').write_text(
        yaml.safe_dump(compose, sort_keys=False), encoding='utf-8')
    if target is not None:
        (directory / 'coolify.json').write_text(
            json.dumps(target, indent=2) + '\n', encoding='utf-8')
    return directory


def shared_bundle(*, descriptor=SHARED_DESCRIPTOR, environment=None):
    """Project the legacy recipe, then make it a shared-paged fake bundle.

    The real Strata-fast recipe and its Coolify target belong to separate
    units.  These tests only need a bundle with the same schema, so they reuse
    the canonical target and replace the service's runtime description.
    """
    bundle = deployment_recipe.project(MACHINE, RECIPE)
    service = bundle['compose']['services']['inkling']
    service['x-inkling-runtime'] = copy.deepcopy(descriptor)
    settings = {'API_KEY': '${API_KEY:?set API_KEY}'}
    settings.update(SHARED_ENVIRONMENT if environment is None else environment)
    service['environment'] = settings
    return bundle


def load_cli_module():
    spec = importlib.util.spec_from_file_location(
        'project_coolify_under_test', SCRIPTS / 'project-coolify.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot load scripts/project-coolify.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeploymentRecipeTest(unittest.TestCase):
    def setUp(self):
        if deployment_recipe is None:
            self.fail('scripts/deployment_recipe.py is missing or not importable')

    def bundle(self):
        return deployment_recipe.project(MACHINE, RECIPE)

    def service(self, bundle):
        return bundle['compose']['services']['inkling']

    def run_cli(self, *arguments, cwd):
        environment = dict(os.environ)
        environment['API_KEY'] = 'cli-environment-secret-must-not-leak'
        return subprocess.run(
            [sys.executable, str(SCRIPTS / 'project-coolify.py'), *arguments],
            cwd=cwd, env=environment, capture_output=True, text=True, timeout=60)


class TargetMetadataTests(DeploymentRecipeTest):
    def test_coolify_target_is_exact_nonsecret_metadata(self):
        target = read_json(INKLING_DIR / 'coolify.json')
        self.assertEqual(set(target), {
            'schema_version', 'service_uuid', 'service_name', 'container_name',
            'domain', 'local_url', 'image_id', 'api_url',
        })
        self.assertIs(type(target['schema_version']), int)
        self.assertEqual(target['schema_version'], 1)
        self.assertEqual(target['service_uuid'], '7apmlm8onj5j6qzy9gfrnrwr')
        self.assertEqual(target['service_name'], 'inkling')
        self.assertEqual(target['container_name'],
                         'inkling-7apmlm8onj5j6qzy9gfrnrwr')
        self.assertEqual(target['domain'], 'http://llm.ash-siddiqui.com')
        self.assertEqual(target['local_url'], 'http://127.0.0.1:18080')
        self.assertEqual(target['api_url'], 'http://127.0.0.1:8000/api/v1')
        self.assertEqual(target['image_id'], read_json(SNAPSHOT)['image']['id'])
        origin = urlsplit(target['domain'])
        self.assertEqual((origin.scheme, origin.netloc), ('http', 'llm.ash-siddiqui.com'))
        self.assertEqual(origin.path, '')
        self.assertEqual(origin.query, '')
        self.assertEqual(origin.fragment, '')
        self.assertIsNone(origin.username)
        self.assertIsNone(origin.password)
        self.assertNotIn('token', json.dumps(target).lower())

    def test_projected_bundle_has_explicit_schema_and_route_origin(self):
        bundle = self.bundle()
        self.assertEqual(set(bundle), {
            'schema_version', 'machine', 'recipe', 'compose', 'target',
        })
        self.assertIs(type(bundle['schema_version']), int)
        self.assertEqual(bundle['schema_version'], 1)
        self.assertEqual(bundle['machine'], MACHINE)
        self.assertEqual(bundle['recipe'], RECIPE)
        self.assertEqual(bundle['target']['domain'],
                         'http://llm.ash-siddiqui.com')
        self.assertEqual(urlsplit(bundle['target']['domain']).path, '')


class ProjectionTests(DeploymentRecipeTest):
    def test_projection_is_deterministic_and_deep_copied(self):
        source = INKLING_DIR / 'compose.yaml'
        before = source.read_bytes()
        first = self.bundle()
        second = self.bundle()
        self.assertEqual(serialized(first), serialized(second))
        self.assertEqual(serialized(second), serialized(self.bundle()))
        first['compose']['services']['inkling']['environment']['MODEL_FILE'] = 'changed.gguf'
        self.assertEqual(
            second['compose']['services']['inkling']['environment']['MODEL_FILE'],
            'Inkling-2-Mini-UD-Q3_K_XL.gguf')
        self.assertEqual(source.read_bytes(), before)

    def test_projection_only_removes_build_and_top_level_name(self):
        local = read_yaml(INKLING_DIR / 'compose.yaml')
        expected = copy.deepcopy(local)
        expected['services']['inkling'].pop('build')
        expected.pop('name', None)
        self.assertEqual(self.bundle()['compose'], expected)

    def test_top_level_name_is_removed_from_a_temporary_recipe(self):
        compose = copy.deepcopy(read_yaml(INKLING_DIR / 'compose.yaml'))
        compose['name'] = 'inkling'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_recipe(root, compose, canonical_target())
            with mock.patch.object(deployment_recipe, 'ROOT', root):
                bundle = deployment_recipe.project(MACHINE, RECIPE)
        expected = copy.deepcopy(compose)
        expected.pop('name')
        expected['services']['inkling'].pop('build')
        self.assertEqual(bundle['compose'], expected)

    def test_qualified_serve_definition_is_preserved(self):
        snapshot = read_json(SNAPSHOT)
        local = read_yaml(INKLING_DIR / 'compose.yaml')
        service = local['services']['inkling']
        self.assertEqual(service['build'], {
            'context': '../../..', 'dockerfile': 'Dockerfile.inkling',
        })
        self.assertEqual(service['image'], snapshot['image']['tag'])
        self.assertEqual(service['pull_policy'], 'never')
        self.assertEqual(service['restart'], 'unless-stopped')
        self.assertEqual(service['stop_grace_period'], '5m')
        self.assertEqual(service['command'], ['-lv', '4'])
        self.assertEqual(service['ports'], ['127.0.0.1:18080:8080'])
        self.assertEqual(service['devices'], ['/dev/kfd', '/dev/dri'])
        self.assertEqual([str(value) for value in service['group_add']],
                         ['985', '989'])
        self.assertEqual(service['shm_size'], '1gb')
        self.assertEqual(service['mem_limit'], '17g')
        self.assertEqual(service['memswap_limit'], '17g')
        self.assertEqual(service['cpu_shares'], 512)
        self.assertEqual(service['expose'], ['8080'])
        self.assertEqual(service['tmpfs'], ['/run:size=1m,mode=0700'])
        self.assertEqual(service['logging'], {
            'driver': 'json-file',
            'options': {'max-size': '10m', 'max-file': '3'},
        })
        volume = service['volumes'][0]
        self.assertEqual(volume, {
            'type': 'bind',
            'source': '/mnt/hdd/models/inkling-2-mini',
            'target': '/models',
            'read_only': True,
            'bind': {'create_host_path': False},
        })
        environment = service['environment']
        self.assertEqual(
            {key: value for key, value in environment.items() if key != 'API_KEY'},
            snapshot['environment'])
        self.assertRegex(environment['API_KEY'], API_KEY_PLACEHOLDER)
        self.assertEqual(self.bundle()['target']['image_id'], snapshot['image']['id'])
        projected = self.service(self.bundle())
        self.assertNotIn('build', projected)
        for key in ('image', 'pull_policy', 'restart', 'stop_grace_period',
                    'command', 'ports', 'devices', 'group_add', 'shm_size',
                    'mem_limit', 'memswap_limit', 'cpu_shares', 'environment',
                    'volumes', 'tmpfs', 'expose', 'logging'):
            self.assertEqual(projected[key], service[key])

    def test_no_secret_expansion_even_when_api_key_is_in_the_environment(self):
        with mock.patch.dict(os.environ, {
            'API_KEY': 'environment-bearer-secret',
            'MODEL_FILE': 'leaked-from-environment.gguf',
            'TOTAL_CONTEXT': '1',
            'INKLING_MODEL_PATH': '/tmp/leaked-model-path',
        }, clear=False):
            bundle = self.bundle()
        text = serialized(bundle)
        self.assertNotIn('environment-bearer-secret', text)
        self.assertNotIn('leaked-from-environment.gguf', text)
        self.assertNotIn('/tmp/leaked-model-path', text)
        environment = self.service(bundle)['environment']
        self.assertRegex(environment['API_KEY'], API_KEY_PLACEHOLDER)
        self.assertEqual(environment['MODEL_FILE'],
                         'Inkling-2-Mini-UD-Q3_K_XL.gguf')
        self.assertEqual(environment['TOTAL_CONTEXT'], '1048576')

    def test_projection_does_not_use_network_or_docker(self):
        def fail(*args, **kwargs):
            raise AssertionError('projection attempted external access')

        with mock.patch.object(socket, 'socket', side_effect=fail), \
                mock.patch.object(socket, 'create_connection', side_effect=fail), \
                mock.patch.object(subprocess, 'run', side_effect=fail), \
                mock.patch.object(urllib.request, 'urlopen', side_effect=fail):
            bundle = self.bundle()
            validated = deployment_recipe.validate_bundle(bundle)
        self.assertEqual(validated['schema_version'], 1)


class SharedContextRecipeTests(DeploymentRecipeTest):
    """The optional shared-paged descriptor and its policy environment.

    The descriptor is metadata inside the existing Compose service; it adds no
    bundle keys or schema version.  Its policy values come from literal
    environment entries, because ``MAX_CONTEXT`` is a per-slot logical cap and
    the shared budget is not ``TOTAL_CONTEXT / PARALLEL``.
    """

    def service(self, bundle):
        return bundle['compose']['services']['inkling']

    def assert_rejected(self, bundle, fragment=None):
        with self.assertRaises(ValueError) as caught:
            deployment_recipe.validate_bundle(bundle)
        message = str(caught.exception)
        self.assertTrue(message.strip(), 'validation needs a diagnostic')
        if fragment is not None:
            self.assertIn(fragment, message)
        return message

    def test_descriptor_projects_unchanged_and_deterministically(self):
        compose = copy.deepcopy(read_yaml(INKLING_DIR / 'compose.yaml'))
        compose['services']['inkling']['x-inkling-runtime'] = copy.deepcopy(
            SHARED_DESCRIPTOR)
        compose['services']['inkling']['environment'] = {
            'API_KEY': '${API_KEY:?set API_KEY}', **SHARED_ENVIRONMENT,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_recipe(root, compose, canonical_target())
            with mock.patch.object(deployment_recipe, 'ROOT', root):
                first = deployment_recipe.project(MACHINE, RECIPE)
                second = deployment_recipe.project(MACHINE, RECIPE)
        self.assertEqual(serialized(first), serialized(second))
        service = self.service(first)
        self.assertEqual(service['x-inkling-runtime'], SHARED_DESCRIPTOR)
        self.assertNotIn('TOTAL_CONTEXT', service['environment'])
        # Projection still only removes build/name; the extension is literal.
        expected = copy.deepcopy(compose)
        expected['services']['inkling'].pop('build')
        self.assertEqual(first['compose'], expected)
        self.assertEqual(service['x-inkling-runtime'],
                         compose['services']['inkling']['x-inkling-runtime'])

    def test_shared_bundle_needs_no_total_context_and_exposes_policy(self):
        bundle = shared_bundle()
        validated = deployment_recipe.validate_bundle(bundle)
        service = self.service(validated)
        self.assertNotIn('TOTAL_CONTEXT', service['environment'])
        policy = deployment_recipe.shared_runtime_policy(service)
        self.assertEqual(policy['engine'], 'strata-inkling')
        self.assertEqual(policy['context_mode'], 'shared-paged')
        self.assertEqual(policy['max_context'], 262144)
        self.assertEqual(policy['parallel'], 4)
        self.assertEqual(policy['kv_token_budget'], 360448)
        self.assertEqual(policy['short_context'], 32768)
        self.assertEqual(policy['long_slot'], 0)
        self.assertEqual(policy['slot_limits'],
                         (262144, 32768, 32768, 32768))
        self.assertEqual(policy['strict_device'], True)
        self.assertEqual(policy['preallocated'], True)
        self.assertEqual(policy['native_patch'], 'bounded-kv-v1')
        self.assertEqual(policy['model_alias'], 'inkling-2-mini')

    def test_shared_policy_is_not_a_uniform_or_divided_context(self):
        bundle = shared_bundle()
        policy = deployment_recipe.shared_runtime_policy(self.service(bundle))
        base = policy['max_context']
        self.assertEqual(policy['kv_token_budget'],
                         base + (policy['parallel'] - 1)
                         * policy['short_context'])
        self.assertEqual(len(set(policy['slot_limits'])), 2)
        self.assertNotEqual(policy['slot_limits'][0],
                            policy['slot_limits'][1])
        # Long-slot placement is policy, not a hard-coded service constant.
        budget = dict(SHARED_ENVIRONMENT)
        budget['STRATA_KV_LONG_SLOT'] = '2'
        bundle = shared_bundle(environment=budget)
        moved = deployment_recipe.shared_runtime_policy(self.service(bundle))
        self.assertEqual(moved['slot_limits'],
                         (32768, 32768, 262144, 32768))

    def test_shared_policy_is_bounded_before_slot_derivation(self):
        huge = '9' * 10000
        cases = {
            'parallel 65': {'PARALLEL': '65'},
            'parallel one billion': {'PARALLEL': '1000000000'},
            'parallel huge canonical': {'PARALLEL': huge},
            'parallel int above max': {'PARALLEL': 65},
            'max context above int32': {'MAX_CONTEXT': '2147483648'},
            'max context int above int32': {'MAX_CONTEXT': 2 ** 31},
            'max context huge canonical': {'MAX_CONTEXT': huge},
            'short context above int32': {
                'STRATA_KV_SHORT_CONTEXT': '2147483648'},
            'budget above int32': {
                'STRATA_KV_TOKEN_BUDGET': '2147483648'},
            'budget huge canonical': {'STRATA_KV_TOKEN_BUDGET': huge},
            'long slot huge canonical': {'STRATA_KV_LONG_SLOT': huge},
        }
        for detail, overrides in cases.items():
            bundle = shared_bundle()
            self.service(bundle)['environment'].update(overrides)
            with self.subTest(detail=detail):
                message = self.assert_rejected(bundle)
                self.assertNotIn(huge, message)
                self.assertLess(len(message), 500)
        # The bound still permits the documented native maximum of 64 slots.
        boundary = dict(SHARED_ENVIRONMENT)
        boundary['PARALLEL'] = '64'
        boundary['STRATA_KV_TOKEN_BUDGET'] = str(
            262144 + 63 * 32768)
        policy = deployment_recipe.shared_runtime_policy(
            self.service(shared_bundle(environment=boundary)))
        self.assertEqual(policy['parallel'], 64)
        self.assertEqual(len(policy['slot_limits']), 64)
        self.assertEqual(policy['slot_limits'][0], 262144)
        self.assertEqual(policy['slot_limits'][-1], 32768)

    def test_project_rejects_oversized_policy_before_slot_derivation(self):
        overrides = {
            'parallel 65': {'PARALLEL': '65'},
            'huge canonical budget': {
                'STRATA_KV_TOKEN_BUDGET': '9' * 10000},
        }
        for detail, values in overrides.items():
            compose = copy.deepcopy(read_yaml(INKLING_DIR / 'compose.yaml'))
            service = compose['services']['inkling']
            service['x-inkling-runtime'] = copy.deepcopy(SHARED_DESCRIPTOR)
            service['environment'] = {
                'API_KEY': '${API_KEY:?set API_KEY}', **SHARED_ENVIRONMENT}
            service['environment'].update(values)
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                write_recipe(root, compose, canonical_target())
                with mock.patch.object(deployment_recipe, 'ROOT', root):
                    with self.subTest(detail=detail):
                        with self.assertRaises(ValueError) as caught:
                            deployment_recipe.project(MACHINE, RECIPE)
                        self.assertNotIn('9' * 10000, str(caught.exception))

    def test_unknown_or_malformed_descriptors_are_rejected(self):
        sentinel = 'descriptor-sentinel-4f8a'
        descriptors = {
            'not a mapping': 'strata-inkling',
            'missing engine': {'context_mode': 'shared-paged'},
            'missing mode': {'engine': 'strata-inkling'},
            'unknown kind': {'engine': 'llama.cpp',
                             'context_mode': 'shared-paged'},
            'unknown mode': {'engine': 'strata-inkling',
                             'context_mode': 'uniform-' + sentinel},
            'extra field': {'engine': 'strata-inkling',
                            'context_mode': 'shared-paged',
                            'budget': sentinel},
            'null descriptor': None,
        }
        for detail, descriptor in descriptors.items():
            bundle = shared_bundle(descriptor=descriptor)
            with self.subTest(detail=detail):
                message = self.assert_rejected(bundle, 'x-inkling-runtime')
                self.assertNotIn(sentinel, message)

    def test_shared_descriptor_must_remain_a_service_extension(self):
        bundle = shared_bundle()
        descriptor = self.service(bundle).pop('x-inkling-runtime')
        bundle['compose']['x-inkling-runtime'] = descriptor
        message = self.assert_rejected(bundle, 'top level')
        self.assertIn('x-inkling-runtime', message)

    def test_invalid_shared_environment_and_budget_are_rejected(self):
        cases = {
            'missing max context': {'MAX_CONTEXT': None},
            'missing parallel': {'PARALLEL': None},
            'missing budget': {'STRATA_KV_TOKEN_BUDGET': None},
            'missing short context': {'STRATA_KV_SHORT_CONTEXT': None},
            'missing long slot': {'STRATA_KV_LONG_SLOT': None},
            'missing strict device': {'STRATA_KV_STRICT_DEVICE': None},
            'missing preallocate': {'STRATA_KV_PREALLOCATE': None},
            'missing model alias': {'MODEL_ALIAS': None},
            'zero parallel': {'PARALLEL': '0'},
            'negative context': {'MAX_CONTEXT': '-262144'},
            'fractional context': {'MAX_CONTEXT': '262144.0'},
            'leading zero context': {'MAX_CONTEXT': '0262144'},
            'padded parallel': {'PARALLEL': ' 4'},
            'signed parallel': {'PARALLEL': '+4'},
            'budget mismatch': {'STRATA_KV_TOKEN_BUDGET': '360447'},
            'short larger than long': {'STRATA_KV_SHORT_CONTEXT': '524288',
                                       'STRATA_KV_TOKEN_BUDGET': '1835008'},
            'long slot out of range': {'STRATA_KV_LONG_SLOT': '4'},
            'negative long slot': {'STRATA_KV_LONG_SLOT': '-1'},
            'unaligned max context': {'MAX_CONTEXT': '262200',
                                      'STRATA_KV_TOKEN_BUDGET': '360504'},
            'unaligned short context': {'STRATA_KV_SHORT_CONTEXT': '32760',
                                        'STRATA_KV_TOKEN_BUDGET': '360424'},
            'strict device disabled': {'STRATA_KV_STRICT_DEVICE': '0'},
            'preallocation disabled': {'STRATA_KV_PREALLOCATE': '0'},
            'strict device not canonical': {'STRATA_KV_STRICT_DEVICE': 'true'},
            'empty model alias': {'MODEL_ALIAS': ''},
        }
        for detail, overrides in cases.items():
            bundle = shared_bundle()
            settings = self.service(bundle)['environment']
            for key, value in overrides.items():
                if value is None:
                    settings.pop(key)
                else:
                    settings[key] = value
            with self.subTest(detail=detail):
                message = self.assert_rejected(bundle)
                self.assertNotIn('sensitive', message)

    def test_shared_descriptor_does_not_relax_api_key_or_literal_rules(self):
        bundle = shared_bundle()
        self.service(bundle)['environment']['API_KEY'] = 'literal-secret-value'
        self.assert_rejected(bundle, 'API_KEY')
        bundle = shared_bundle()
        self.service(bundle)['environment']['MODEL_FILE'] = '${MODEL_FILE}'
        self.assert_rejected(bundle, 'MODEL_FILE')

    def test_legacy_recipe_has_no_descriptor_and_is_not_shared_policy(self):
        bundle = self.bundle()
        service = self.service(bundle)
        self.assertNotIn('x-inkling-runtime', service)
        self.assertIsNone(deployment_recipe.shared_runtime_policy(service))
        # The legacy contract itself is unchanged; the deploy helper still
        # enforces TOTAL_CONTEXT/PARALLEL for uniform packs.
        self.assertEqual(service['environment']['TOTAL_CONTEXT'], '1048576')
        self.assertEqual(service['environment']['PARALLEL'], '4')


class RejectionTests(DeploymentRecipeTest):
    def assert_bundle_rejected(self, bundle, detail):
        with self.assertRaises(ValueError) as caught:
            deployment_recipe.validate_bundle(bundle)
        self.assertTrue(str(caught.exception).strip(),
                        f'{detail}: validation needs a diagnostic')

    def test_domain_must_be_a_path_free_http_or_https_origin(self):
        for domain in (
            'http://llm.ash-siddiqui.com/v1',
            'https://llm.ash-siddiqui.com/v1',
            'http://llm.ash-siddiqui.com/',
            'http://llm.ash-siddiqui.com/health',
            'http://llm.ash-siddiqui.com?x=1',
            'http://llm.ash-siddiqui.com#fragment',
            'http://user@llm.ash-siddiqui.com',
            'http://user:pass@llm.ash-siddiqui.com',
            'ftp://llm.ash-siddiqui.com',
            'http://',
        ):
            bundle = self.bundle()
            bundle['target']['domain'] = domain
            with self.subTest(domain=domain):
                self.assert_bundle_rejected(bundle, 'bad domain')

    def test_both_http_and_https_route_origins_are_accepted(self):
        for domain in ('http://llm.ash-siddiqui.com',
                       'https://llm.ash-siddiqui.com'):
            bundle = self.bundle()
            bundle['target']['domain'] = domain
            with self.subTest(domain=domain):
                self.assertEqual(
                    deployment_recipe.validate_bundle(bundle)['target']['domain'],
                    domain)

    def assert_url_error_is_sanitized(self, field, template):
        sentinel = 'SENTINEL-do-not-echo-9f3a'
        bundle = self.bundle()
        bundle['target'][field] = template.format(sentinel=sentinel)
        with self.assertRaises(ValueError) as caught:
            deployment_recipe.validate_bundle(bundle)
        error = caught.exception
        self.assertNotIn(sentinel, str(error))
        self.assertNotIn(sentinel, repr(error.__cause__))
        self.assertNotIn(sentinel, repr(error.__context__))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)

    def test_url_errors_do_not_echo_urls_ports_paths_or_hosts(self):
        for field, template in (
            ('domain', 'http://user:{sentinel}@llm.ash-siddiqui.com'),
            ('domain', 'http://llm.ash-siddiqui.com:{sentinel}'),
            ('domain', 'http://bad!{sentinel}.example'),
            ('domain', 'http://llm.ash-siddiqui.com/{sentinel}'),
            ('local_url', 'http://127.0.0.1:{sentinel}'),
            ('local_url', 'http://127.0.0.1:18080/{sentinel}'),
            ('api_url', 'http://127.0.0.1:8000/api/../{sentinel}'),
        ):
            with self.subTest(field=field):
                self.assert_url_error_is_sanitized(field, template)

    def test_host_syntax_and_empty_query_fragment_delimiters(self):
        for domain in (
            'http://bad!host',
            'http://host%41',
            'http://bad_host',
            'http://-bad.example',
            'http://bad-.example',
            'http://bad..example',
            'http://999.999.999.999',
            'http://[not-ipv6]',
            'http://llm.ash-siddiqui.com:',
            'http://llm.ash-siddiqui.com?',
            'http://llm.ash-siddiqui.com#',
        ):
            bundle = self.bundle()
            bundle['target']['domain'] = domain
            with self.subTest(domain=domain):
                self.assert_bundle_rejected(bundle, 'invalid host/origin')
        for field, value in (
            ('local_url', 'http://127.0.0.1:18080?'),
            ('api_url', 'http://127.0.0.1:8000/api/v1#'),
        ):
            bundle = self.bundle()
            bundle['target'][field] = value
            with self.subTest(field=field):
                self.assert_bundle_rejected(bundle, 'empty delimiter')
        for domain in (
            'http://llm.ash-siddiqui.com',
            'https://llm.ash-siddiqui.com',
            'http://127.0.0.1',
            'http://[::1]',
            'https://xn--bcher-kva.example',
            'http://localhost:18080',
        ):
            bundle = self.bundle()
            bundle['target']['domain'] = domain
            with self.subTest(valid=domain):
                self.assertEqual(
                    deployment_recipe.validate_bundle(bundle)['target']['domain'],
                    domain)

    def test_projection_rejects_a_bad_target_domain(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compose = copy.deepcopy(read_yaml(INKLING_DIR / 'compose.yaml'))
            target = canonical_target()
            target['domain'] = 'https://llm.ash-siddiqui.com/v1'
            write_recipe(root, compose, target)
            with mock.patch.object(deployment_recipe, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'domain|origin'):
                    deployment_recipe.project(MACHINE, RECIPE)

    def test_name_traversal_is_rejected_before_any_file_access(self):
        for machine, recipe in (
            ('..', RECIPE), ('archlinux', '..'), ('.', RECIPE),
            ('archlinux', '.'), ('', RECIPE), ('archlinux', ''),
            ('archlinux/..', RECIPE), ('archlinux', '../inkling'),
            ('archlinux', 'inkling/../../x'),
        ):
            with self.subTest(machine=machine, recipe=recipe):
                with self.assertRaises(ValueError):
                    deployment_recipe.project(machine, recipe)

    def test_validate_bundle_rejects_bad_bundle_names(self):
        for field, value in (('machine', '..'), ('machine', ''),
                             ('machine', 'archlinux/..'),
                             ('recipe', '../inkling'), ('recipe', ''),
                             ('recipe', 'a/b')):
            bundle = self.bundle()
            bundle[field] = value
            with self.subTest(field=field, value=value):
                self.assert_bundle_rejected(bundle, 'bad bundle name')

    def test_bad_target_structures_are_rejected(self):
        cases = {
            'missing service name': lambda b: b['target'].pop('service_name'),
            'empty service name': lambda b: b['target'].update(service_name=''),
            'unsafe uuid': lambda b: b['target'].update(service_uuid='../uuid'),
            'empty uuid': lambda b: b['target'].update(service_uuid=''),
            'container mismatch': lambda b: b['target'].update(
                container_name='inkling-not-the-service-uuid'),
            'image id short': lambda b: b['target'].update(image_id='sha256:abc'),
            'image id nondigest': lambda b: b['target'].update(
                image_id='sha256:' + 'g' * 64),
            'image id uppercase': lambda b: b['target'].update(
                image_id='sha256:' + 'A' * 64),
            'nonloopback local url': lambda b: b['target'].update(
                local_url='http://192.168.1.10:18080'),
            'nonloopback http api': lambda b: b['target'].update(
                api_url='http://192.168.1.10:8000/api/v1'),
            'api credentials': lambda b: b['target'].update(
                api_url='http://user:pass@127.0.0.1:8000/api/v1'),
            'extra target field': lambda b: b['target'].update(token='secret'),
        }
        for detail, mutate in cases.items():
            bundle = self.bundle()
            mutate(bundle)
            with self.subTest(detail=detail):
                self.assert_bundle_rejected(bundle, detail)

    def test_bad_compose_shapes_are_rejected(self):
        cases = {
            'empty image': lambda b: self.service(b).update(image=''),
            'missing image': lambda b: self.service(b).pop('image'),
            'pull policy': lambda b: self.service(b).update(pull_policy='always'),
            'build reintroduced': lambda b: self.service(b).update(
                build={'context': '.'}),
            'service labels': lambda b: self.service(b).update(
                labels={'traefik.enable': 'true'}),
            'service networks': lambda b: self.service(b).update(
                networks=['coolify']),
            'host network mode': lambda b: self.service(b).update(
                network_mode='host'),
            'top-level networks': lambda b: b['compose'].update(
                networks={'coolify': {'external': True}}),
            'top-level name': lambda b: b['compose'].update(name='inkling'),
            'service key mismatch': lambda b: b['compose']['services'].update(
                other=b['compose']['services'].pop('inkling')),
            'multi-service': lambda b: b['compose']['services'].update(
                other=copy.deepcopy(b['compose']['services']['inkling'])),
            'literal API key': lambda b: self.service(b)['environment'].update(
                API_KEY='literal-bearer-value'),
            'defaulted API key': lambda b: self.service(b)['environment'].update(
                API_KEY='${API_KEY:-fallback}'),
            'missing API key': lambda b: self.service(b)['environment'].pop(
                'API_KEY'),
            'public port': lambda b: self.service(b).update(
                ports=['0.0.0.0:18080:8080']),
            'implicit public port': lambda b: self.service(b).update(
                ports=['18080:8080']),
            'unrelated diagnostic port': lambda b: self.service(b).update(
                ports=['127.0.0.1:19000:8080']),
            'services not mapping': lambda b: b['compose'].update(services=[]),
        }
        for detail, mutate in cases.items():
            bundle = self.bundle()
            mutate(bundle)
            with self.subTest(detail=detail):
                self.assert_bundle_rejected(bundle, detail)

    def test_non_api_environment_values_must_be_literal_and_self_contained(self):
        sentinel = 'ENV-SENTINEL-do-not-echo-4b2c'
        cases = {
            'braced interpolation': lambda b: self.service(b)['environment'].update(
                MODEL_FILE='${' + sentinel + '}'),
            'bare variable': lambda b: self.service(b)['environment'].update(
                MODEL_FILE='$' + sentinel),
            'inherited environment value': lambda b: self.service(b)[
                'environment'].update(MODEL_FILE=None),
            'environment list inheritance': lambda b: self.service(b).update(
                environment=['API_KEY=${API_KEY}', sentinel]),
            'env_file override': lambda b: self.service(b).update(
                env_file=[sentinel + '.env']),
            'service secrets override': lambda b: self.service(b).update(
                secrets=[{'source': sentinel}]),
            'top-level secrets override': lambda b: b['compose'].update(
                secrets={sentinel: {'file': './' + sentinel}}),
        }
        for detail, mutate in cases.items():
            bundle = self.bundle()
            mutate(bundle)
            with self.subTest(detail=detail):
                with self.assertRaises(ValueError) as caught:
                    deployment_recipe.validate_bundle(bundle)
                self.assertNotIn(sentinel, str(caught.exception))


        cases = {
            'schema too new': lambda b: b.update(schema_version=2),
            'schema bool': lambda b: b.update(schema_version=True),
            'missing target': lambda b: b.pop('target'),
            'extra field': lambda b: b.update(secret='value'),
            'compose not mapping': lambda b: b.update(compose=[]),
            'target not mapping': lambda b: b.update(target='target'),
            'target schema wrong': lambda b: b['target'].update(schema_version=2),
            'missing target key': lambda b: b['target'].pop('local_url'),
        }
        for detail, mutate in cases.items():
            bundle = self.bundle()
            mutate(bundle)
            with self.subTest(detail=detail):
                self.assert_bundle_rejected(bundle, detail)

    def test_validate_bundle_returns_the_validated_bundle(self):
        bundle = self.bundle()
        validated = deployment_recipe.validate_bundle(bundle)
        self.assertIsInstance(validated, dict)
        self.assertEqual(validated, bundle)


class RecipeFileTests(DeploymentRecipeTest):
    def test_strata_recipe_is_a_valid_local_compose_without_a_target(self):
        compose = read_yaml(STRATA_DIR / 'compose.yaml')
        self.assertEqual(set(compose['services']), {'strata'})
        service = compose['services']['strata']
        self.assertEqual(service['build']['context'], '../../..')
        self.assertEqual(service['build']['dockerfile'], 'Dockerfile.rocm')
        self.assertEqual(service['ports'], ['127.0.0.1:18081:8080'])
        self.assertEqual(service['expose'], ['8080'])
        self.assertEqual(service['restart'], 'unless-stopped')
        self.assertEqual(service['devices'], ['/dev/kfd', '/dev/dri'])
        self.assertEqual(service['group_add'],
                         ['${VIDEO_GID:-985}', '${RENDER_GID:-989}'])
        self.assertRegex(service['environment']['API_KEY'], API_KEY_PLACEHOLDER)
        self.assertNotIn('labels', service)
        self.assertNotIn('networks', service)
        self.assertNotIn('networks', compose)
        self.assertFalse((STRATA_DIR / 'coolify.json').exists())

    def test_strata_projection_fails_clearly_instead_of_inventing_a_target(self):
        with self.assertRaises(ValueError) as caught:
            deployment_recipe.project(MACHINE, 'strata')
        message = str(caught.exception).lower()
        self.assertIn('target', message)
        self.assertIn('strata', message)
        self.assertFalse((STRATA_DIR / 'coolify.json').exists())

    def test_inkling_local_recipe_is_plain_compose_without_coolify_routing(self):
        compose = read_yaml(INKLING_DIR / 'compose.yaml')
        service = compose['services']['inkling']
        self.assertEqual(service['build']['context'], '../../..')
        self.assertEqual(service['ports'], ['127.0.0.1:18080:8080'])
        self.assertNotIn('labels', service)
        self.assertNotIn('networks', service)
        self.assertNotIn('networks', compose)
        self.assertNotIn('coolify', json.dumps(compose).lower().replace(
            'inkling-coolify', ''))

    def test_qualification_copy_is_frozen_and_names_the_canonical_recipe(self):
        original = read_json(SNAPSHOT)
        copied = read_json(QUALIFICATION)
        for key in ('name', 'captured_at_utc', 'status', 'image', 'engine',
                    'weights', 'environment', 'container', 'measured'):
            self.assertEqual(copied[key], original[key])
        self.assertIn('recipes/archlinux/inkling/compose.yaml',
                      copied['restore'] + copied['note'])
        self.assertEqual(copied['image']['id'],
                         read_json(INKLING_DIR / 'coolify.json')['image_id'])


class ProjectCliTests(DeploymentRecipeTest):
    def test_cli_stdout_is_the_same_deterministic_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_cli(
                '--machine', MACHINE, '--recipe', RECIPE, cwd=temporary)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertNotIn('Traceback', result.stderr)
        self.assertNotIn('cli-environment-secret-must-not-leak', result.stdout)
        self.assertTrue(result.stdout.endswith('\n'))
        self.assertEqual(json.loads(result.stdout), self.bundle())

    def test_cli_output_from_another_cwd_is_sorted_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / 'first.json'
            second = Path(temporary) / 'second.json'
            for name in ('first.json', 'second.json'):
                result = self.run_cli(
                    '--machine', MACHINE, '--recipe', RECIPE,
                    '--output', name, cwd=temporary)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                self.assertNotIn('Traceback', result.stderr)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            text = first.read_text(encoding='utf-8')
        self.assertTrue(text.endswith('\n'))
        pairs = json.loads(text, object_pairs_hook=list)
        self.assertEqual([key for key, _ in pairs],
                         sorted(key for key, _ in pairs))
        target_pairs = dict(pairs)['target']
        self.assertEqual([key for key, _ in target_pairs],
                         sorted(key for key, _ in target_pairs))
        self.assertEqual(json.loads(text), self.bundle())

    def test_cli_errors_have_no_traceback_and_do_not_expand_secrets(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arguments in (
                ('--machine', MACHINE, '--recipe', 'strata'),
                ('--machine', '..', '--recipe', RECIPE),
                ('--machine', MACHINE, '--recipe', '../inkling'),
            ):
                result = self.run_cli(*arguments, cwd=temporary)
                with self.subTest(arguments=arguments):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn('Traceback', result.stderr)
                    self.assertIn('error', result.stderr.lower())
                    self.assertNotIn(
                        'cli-environment-secret-must-not-leak',
                        result.stdout + result.stderr)

    def test_cli_refuses_to_overwrite_source_recipe_or_helper_files(self):
        protected = (
            INKLING_DIR / 'compose.yaml',
            INKLING_DIR / 'coolify.json',
            INKLING_DIR / 'qualification.json',
            SCRIPTS / 'deployment_recipe.py',
            SCRIPTS / 'project-coolify.py',
            Path(__file__),
        )
        with tempfile.TemporaryDirectory() as temporary:
            for path in protected:
                before = path.read_bytes()
                result = self.run_cli(
                    '--machine', MACHINE, '--recipe', RECIPE,
                    '--output', str(path), cwd=temporary)
                with self.subTest(path=path):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn('Traceback', result.stderr)
                    self.assertIn('error', result.stderr.lower())
                    self.assertEqual(path.read_bytes(), before)

    def test_cli_requires_a_json_output_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_cli(
                '--machine', MACHINE, '--recipe', RECIPE,
                '--output', 'bundle.txt', cwd=temporary)
            self.assertFalse((Path(temporary) / 'bundle.txt').exists())
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr)
        self.assertIn('error', result.stderr.lower())

    def test_output_guard_blocks_git_scratch_env_and_secret_fixture_paths(self):
        cli = load_cli_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ('.git', '.scratch', 'recipes', 'scripts'):
                (root / directory).mkdir()
            config = root / '.git' / 'config'
            config.write_text('sentinel-config-must-survive', encoding='utf-8')
            blocked = (
                root / '.git' / 'config',
                root / '.git' / 'config.json',
                root / '.scratch' / 'bundle.json',
                root / '.env',
                root / '.env.json',
                root / 'model.key.json',
                root / 'model.token.json',
                root / 'recipes' / 'archlinux' / 'inkling' / 'compose.json',
                root / 'scripts' / 'helper.py',
            )
            with mock.patch.object(cli.deployment_recipe, 'ROOT', root):
                for path in blocked:
                    with self.subTest(path=path):
                        with self.assertRaises(ValueError):
                            cli._write({}, path)
                        if path == config:
                            self.assertEqual(
                                path.read_text(encoding='utf-8'),
                                'sentinel-config-must-survive')
                        else:
                            self.assertFalse(path.exists())
                allowed = root / 'bundle.json'
                cli._write({}, allowed)
            self.assertTrue(allowed.exists())
            self.assertEqual(allowed.read_text(encoding='utf-8'), '{}\n')
            self.assertEqual(config.read_text(encoding='utf-8'),
                             'sentinel-config-must-survive')

    def test_json_symlink_to_env_or_key_is_rejected_and_preserved(self):
        cli = load_cli_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generated = root / '.generated'
            generated.mkdir()
            fixtures = (
                ('.env', 'ENV-FIXTURE-CONTENT-MUST-SURVIVE-4c17'),
                ('fixture.key', 'KEY-FIXTURE-CONTENT-MUST-SURVIVE-8b2d'),
            )
            links = []
            for index, (name, content) in enumerate(fixtures):
                target = root / name
                target.write_text(content, encoding='utf-8')
                link = generated / f'output-{index}.json'
                link.symlink_to(target)
                links.append((link, target, content))
            with mock.patch.object(cli.deployment_recipe, 'ROOT', root):
                for link, target, content in links:
                    with self.subTest(link=link):
                        with self.assertRaises(ValueError) as caught:
                            cli._write({}, link)
                        self.assertNotIn(content, str(caught.exception))
                        self.assertTrue(link.is_symlink())
                        self.assertEqual(link.resolve(), target.resolve())
                        self.assertEqual(
                            target.read_text(encoding='utf-8'), content)


if __name__ == '__main__':
    unittest.main()
