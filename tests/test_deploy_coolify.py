"""Safety and lifecycle tests for the Coolify deploy helper.

Everything here is offline: Docker is a fake object, the Coolify API is an
in-memory fake, and the clock advances only when the helper sleeps.  The tests
still exercise the real projected contract (``deployment_recipe``) because the
bundle is the input to the deploy path.
"""
import base64
import copy
import importlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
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
except Exception:
    deployment_recipe = None

try:
    _spec = importlib.util.spec_from_file_location(
        'deploy_coolify_under_test', SCRIPTS / 'deploy-coolify.py')
    deploy = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(deploy)
except Exception:
    deploy = None

MACHINE = 'archlinux'
RECIPE = 'inkling'
SERVICE_NAME = 'inkling'
SERVICE_UUID = '7apmlm8onj5j6qzy9gfrnrwr'
CONTAINER_NAME = 'inkling-7apmlm8onj5j6qzy9gfrnrwr'
DOMAIN = 'http://llm.ash-siddiqui.com'
LOCAL_URL = 'http://127.0.0.1:18080'
API_URL = 'http://127.0.0.1:8000/api/v1'
IMAGE_TAG = 'inkling-coolify:hip-e07'
IMAGE_ID = 'sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5cab69ed18c8e645'
SERVICE_URL = API_URL + '/services/' + SERVICE_UUID
ENVS_URL = SERVICE_URL + '/envs'
SLOTS_URL = LOCAL_URL + '/slots'
RUNTIME_URL = LOCAL_URL + '/runtime'
PROPS_URL = LOCAL_URL + '/props'
MODEL_SOURCE = '/mnt/hdd/models/inkling-2-mini'

SHARED_DESCRIPTOR = {
    'engine': 'strata-inkling',
    'context_mode': 'shared-paged',
}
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
SHARED_ENTRYPOINT = [
    '/opt/strata-control/python/bin/python3',
    '/usr/local/lib/serve-inkling-strata.py',
]
SHARED_HEALTHCHECK_TEST = [
    'CMD', '/usr/local/bin/healthcheck-inkling-strata',
]
NATIVE_PATCH = 'bounded-kv-v1'

COOLIFY_TOKEN = 'coolify-token-sentinel-never-print-3f19'
API_KEY = 'api-key-sentinel-never-print-8b42'
SERVICE_BODY_SECRET = 'service-response-body-sentinel-55c1'
OLD_ID = 'a' * 64
NEW_ID = 'b' * 64


def canonical_bundle():
    return deployment_recipe.project(MACHINE, RECIPE)


def service(bundle):
    return next(iter(bundle['compose']['services'].values()))


def env_mapping(service_definition):
    environment = service_definition['environment']
    if isinstance(environment, list):
        return dict(entry.split('=', 1) for entry in environment)
    return dict(environment)


def literal_environment(bundle):
    """The runtime view of non-secret Compose environment values."""
    result = {}
    for key, value in env_mapping(service(bundle)).items():
        if key == 'API_KEY':
            continue
        if isinstance(value, bool):
            result[key] = 'true' if value else 'false'
        else:
            result[key] = str(value)
    return result


def runtime_environment(bundle, api_key=API_KEY):
    return {**literal_environment(bundle), 'API_KEY': api_key}


def n_ctx(bundle):
    environment = env_mapping(service(bundle))
    return int(environment['TOTAL_CONTEXT']) // int(environment['PARALLEL'])


def parallel(bundle):
    return int(env_mapping(service(bundle))['PARALLEL'])


def shared_bundle(model_alias=None):
    """Project the legacy recipe and turn it into a shared-paged fake bundle.

    The real Strata-fast recipe and its Coolify target belong to other units,
    so these tests keep the canonical target metadata and only replace the
    service runtime description, entrypoint and healthcheck.
    """
    bundle = canonical_bundle()
    service_definition = service(bundle)
    environment = {'API_KEY': '${API_KEY:?set API_KEY}', **SHARED_ENVIRONMENT}
    if model_alias is not None:
        environment['MODEL_ALIAS'] = model_alias
    service_definition['environment'] = environment
    service_definition['x-inkling-runtime'] = copy.deepcopy(SHARED_DESCRIPTOR)
    service_definition['entrypoint'] = list(SHARED_ENTRYPOINT)
    service_definition['healthcheck'] = {'test': list(SHARED_HEALTHCHECK_TEST)}
    service_definition['command'] = ['--serve']
    return deployment_recipe.validate_bundle(bundle)


def shared_slot_limits(bundle):
    environment = env_mapping(service(bundle))
    parallel = int(environment['PARALLEL'])
    long_slot = int(environment['STRATA_KV_LONG_SLOT'])
    maximum = int(environment['MAX_CONTEXT'])
    short = int(environment['STRATA_KV_SHORT_CONTEXT'])
    return tuple(maximum if index == long_slot else short
                 for index in range(parallel))


def shared_runtime(bundle, **overrides):
    environment = env_mapping(service(bundle))
    document = {
        'schema_version': 1,
        'engine': 'strata-inkling',
        'context_mode': 'shared-paged',
        'max_context': int(environment['MAX_CONTEXT']),
        'parallel': int(environment['PARALLEL']),
        'kv_token_budget': int(environment['STRATA_KV_TOKEN_BUDGET']),
        'short_context': int(environment['STRATA_KV_SHORT_CONTEXT']),
        'long_slot': int(environment['STRATA_KV_LONG_SLOT']),
        'slot_limits': list(shared_slot_limits(bundle)),
        'strict_device': True,
        'preallocated': True,
        'native_patch': NATIVE_PATCH,
        'loaded': True,
    }
    document.update(copy.deepcopy(overrides))
    return document


def shared_props(bundle, **overrides):
    environment = env_mapping(service(bundle))
    document = {
        'default_generation_settings': {
            'n_ctx': int(environment['MAX_CONTEXT']),
        },
        'total_slots': int(environment['PARALLEL']),
        'model_alias': environment['MODEL_ALIAS'],
    }
    document.update(copy.deepcopy(overrides))
    return document


def shared_slots(bundle):
    environment = env_mapping(service(bundle))
    limits = shared_slot_limits(bundle)
    return [
        {'id': index, 'n_ctx': limits[index], 'is_processing': False,
         'n_prompt_tokens': 0}
        for index in range(int(environment['PARALLEL']))
    ]


def expected_ports(bundle):
    """Represent the canonical short-form ports as inspect-style bindings."""
    bindings = {}
    for entry in service(bundle)['ports']:
        if isinstance(entry, dict):
            host_ip = entry.get('host_ip')
            published = str(entry['published'])
            target = str(entry['target']) + '/' + entry.get('protocol', 'tcp')
        else:
            text, _, protocol = entry.partition('/')
            host_ip, published, target_port = text.split(':')
            target = target_port + '/' + (protocol or 'tcp')
        bindings.setdefault(target, []).append(
            {'HostIp': host_ip, 'HostPort': published})
    return bindings


def image_document(bundle, image_id=None):
    return {'Id': image_id if image_id is not None
            else bundle['target']['image_id'],
            'RepoTags': [service(bundle)['image']]}


class FakeDocker:
    """Minimal read-only Docker inspect seam."""

    def __init__(self, bundle, containers, image=None):
        self.bundle = bundle
        self.image = image if image is not None else image_document(bundle)
        self.containers = list(containers)
        self.calls = []
        self._container_calls = 0

    def inspect(self, reference):
        self.calls.append(reference)
        if reference == service(self.bundle)['image']:
            return copy.deepcopy(self.image)
        if reference == self.bundle['target']['container_name']:
            index = min(self._container_calls, len(self.containers) - 1)
            self._container_calls += 1
            container = self.containers[index]
            return copy.deepcopy(container) if container is not None else None
        raise AssertionError(f'unexpected docker inspect reference: {reference!r}')


class NoHTTP:
    """A transport that fails the test if anything attempts a request."""

    def __init__(self):
        self.calls = []

    def request_json(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError('dry run must not use the network')


_UNSET = object()


class FakeHTTP:
    """Small deterministic stand-in for the Coolify API and /slots."""

    def __init__(self, *, service_body=None, service_bodies=None, domain=None,
                 envs=None, slots=_UNSET, slot_responses=None,
                 slots_error=None, service_error=None, envs_error=None,
                 mutation_error=None, start_error=None, runtime=_UNSET,
                 props=_UNSET, runtime_error=None, props_error=None):
        self.service_body = service_body if service_body is not None else {
            'uuid': SERVICE_UUID,
            'name': SERVICE_NAME,
            'applications': [{
                'name': SERVICE_NAME,
                'fqdn': domain if domain is not None else DOMAIN,
                'status': 'running:healthy',
                'ports_exposes': None,
            }],
            'secret': SERVICE_BODY_SECRET,
        }
        self.service_bodies = (list(service_bodies)
                               if service_bodies is not None else None)
        self.envs = envs if envs is not None else [
            {'key': 'API_KEY', 'value': 'masked'},
            {'key': 'TOTAL_CONTEXT', 'value': 'masked'},
        ]
        if slots is _UNSET:
            slots = [
                {'id': index, 'n_ctx': n_ctx(canonical_bundle()),
                 'is_processing': False}
                for index in range(parallel(canonical_bundle()))
            ]
        self.slots = copy.deepcopy(slots)
        self.slot_responses = list(slot_responses) if slot_responses else None
        self.slots_error = slots_error
        self.service_error = service_error
        self.envs_error = envs_error
        self.mutation_error = mutation_error
        self.start_error = start_error
        self.runtime = (runtime if runtime is _UNSET
                        else copy.deepcopy(runtime))
        self.props = (props if props is _UNSET else copy.deepcopy(props))
        self.runtime_error = runtime_error
        self.props_error = props_error
        self.calls = []

    def request_json(self, method, url, *, token=None, payload=None, stage=None,
                     classify_errors=None):
        self.calls.append({
            'method': method,
            'url': url,
            'token': token,
            'payload': copy.deepcopy(payload),
            'stage': stage,
            'classify_errors': copy.deepcopy(classify_errors),
        })
        if url == SLOTS_URL:
            if self.slot_responses:
                response = self.slot_responses.pop(0)
                if isinstance(response, Exception):
                    raise response
                return copy.deepcopy(response)
            if self.slots_error is not None:
                raise self.slots_error
            return copy.deepcopy(self.slots)
        if url == RUNTIME_URL:
            if self.runtime_error is not None:
                raise self.runtime_error
            if self.runtime is _UNSET:
                raise AssertionError(f'unexpected HTTP call: {method} {url}')
            return copy.deepcopy(self.runtime)
        if url == PROPS_URL:
            if self.props_error is not None:
                raise self.props_error
            if self.props is _UNSET:
                raise AssertionError(f'unexpected HTTP call: {method} {url}')
            return copy.deepcopy(self.props)
        if url == SERVICE_URL:
            if method == 'GET':
                if self.service_error is not None:
                    raise self.service_error
                if self.service_bodies is not None:
                    if not self.service_bodies:
                        raise AssertionError('unexpected extra service GET')
                    return copy.deepcopy(self.service_bodies.pop(0))
                return copy.deepcopy(self.service_body)
            if method == 'PATCH':
                if self.mutation_error is not None:
                    raise self.mutation_error
                return None
        if url == ENVS_URL or url.startswith(ENVS_URL + '/'):
            if method == 'GET':
                if self.envs_error is not None:
                    raise self.envs_error
                return copy.deepcopy(self.envs)
            if method in ('PATCH', 'POST', 'DELETE'):
                if self.mutation_error is not None:
                    raise self.mutation_error
                return None
        if url == SERVICE_URL + '/start' and self.start_error is not None:
            error, self.start_error = self.start_error, None
            raise error
        if url in (SERVICE_URL + '/restart', SERVICE_URL + '/start'):
            if self.mutation_error is not None:
                raise self.mutation_error
            return None
        raise AssertionError(f'unexpected HTTP call: {method} {url}')

    def mutating_calls(self):
        return [call for call in self.calls if call['method'] in ('PATCH', 'POST', 'PUT', 'DELETE')]

    def calls_to(self, suffix):
        return [call for call in self.calls if call['url'].endswith(suffix)]


def classified_start_error(code):
    """An HTTP 400 start error as the transport would classify it."""
    return deploy.DeployError(
        'start', 'HTTP 400 from ' + urlsplit(SERVICE_URL + '/start').path,
        code=code)


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.sleeps = []

    def now(self):
        return self.value

    def sleep(self, seconds):
        if seconds <= 0:
            raise AssertionError('deploy helper must not busy-sleep')
        self.sleeps.append(seconds)
        self.value += seconds


def container(bundle, *, container_id=OLD_ID, running=True, health='healthy',
              status=None, name=None, image_id=None, image_tag=None,
              environment=None, command=None, memory=None, memory_swap=None,
              cpu_shares=None, devices=None, mounts=None, port_bindings=None,
              entrypoint=_UNSET, healthcheck_test=_UNSET):
    """Build a Docker inspect-shaped container matching the canonical bundle."""
    service_definition = service(bundle)
    if environment is None:
        environment = runtime_environment(bundle)
    if command is None:
        command = list(service_definition['command'])
    if entrypoint is _UNSET:
        entrypoint = service_definition.get('entrypoint')
    if healthcheck_test is _UNSET:
        healthcheck = service_definition.get('healthcheck')
        healthcheck_test = (healthcheck.get('test')
                            if isinstance(healthcheck, dict) else None)
    if memory is None:
        memory = 17 * 1024 ** 3
    if memory_swap is None:
        memory_swap = 17 * 1024 ** 3
    if cpu_shares is None:
        cpu_shares = service_definition['cpu_shares']
    if devices is None:
        devices = ['/dev/kfd', '/dev/dri']
    if mounts is None:
        volume = service_definition['volumes'][0]
        mounts = [{
            'Type': 'bind',
            'Source': volume['source'],
            'Destination': volume['target'],
            'RW': not volume.get('read_only', False),
            'Mode': 'ro' if volume.get('read_only') else 'rw',
        }]
    if port_bindings is None:
        port_bindings = expected_ports(bundle)
    state = {
        'Running': running,
        'Status': status if status is not None
        else ('running' if running else 'exited'),
        'Health': {'Status': health},
    }
    return {
        'Id': container_id,
        'Name': name if name is not None
        else '/' + bundle['target']['container_name'],
        'Image': image_id if image_id is not None
        else bundle['target']['image_id'],
        'Config': {
            'Image': image_tag if image_tag is not None
            else service_definition['image'],
            'Env': [f'{key}={value}' for key, value in environment.items()],
            'Cmd': copy.deepcopy(command),
            'Entrypoint': (None if entrypoint is None
                           else copy.deepcopy(entrypoint)),
            'Healthcheck': (None if healthcheck_test is None else
                            {'Test': copy.deepcopy(healthcheck_test)}),
        },
        'HostConfig': {
            'Memory': memory,
            'MemorySwap': memory_swap,
            'CpuShares': cpu_shares,
            'Devices': [
                {'PathOnHost': path, 'PathInContainer': path,
                 'CgroupPermissions': 'rwm'}
                for path in devices
            ],
            'PortBindings': copy.deepcopy(port_bindings),
        },
        'Mounts': copy.deepcopy(mounts),
        'State': state,
    }


class DeployTest(unittest.TestCase):
    def setUp(self):
        if deployment_recipe is None:
            self.fail('scripts/deployment_recipe.py is missing or not importable')
        if deploy is None:
            self.fail('scripts/deploy-coolify.py is missing or not importable')

    def bundle(self):
        return canonical_bundle()

    def deployer(self, bundle, *, containers=None, http=None, docker=None,
                 environment=None, clock=None, hostname=None):
        if containers is None:
            containers = [container(bundle)]
        if docker is None:
            docker = FakeDocker(bundle, containers)
        if http is None:
            http = FakeHTTP()
        if clock is None:
            clock = FakeClock()
        if environment is None:
            environment = {'COOLIFY_TOKEN': COOLIFY_TOKEN, 'API_KEY': API_KEY}
        deployer = deploy.Deployer(
            http=http,
            docker=docker,
            env=environment,
            hostname=hostname if hostname is not None else (lambda: bundle['machine']),
            now=clock.now,
            sleep=clock.sleep,
        )
        return deployer, docker, http, clock

    def attempt(self, deployer, bundle, *, dry_run=False, timeout=30.0,
                validator=None, allow_endpoint_change=False, sync_envs=False):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                result = deployer.run(
                    bundle, dry_run=dry_run, timeout=timeout,
                    validator=(validator if validator is not None
                               else deployment_recipe.validate_bundle),
                    allow_endpoint_change=allow_endpoint_change,
                    sync_envs=sync_envs)
            except deploy.DeployError as exc:
                return None, exc, stdout.getvalue(), stderr.getvalue()
        return result, None, stdout.getvalue(), stderr.getvalue()

    def failed(self, deployer, bundle, *, dry_run=False, timeout=30.0,
               validator=None, allow_endpoint_change=False):
        result, error, stdout, stderr = self.attempt(
            deployer, bundle, dry_run=dry_run, timeout=timeout,
            validator=validator,
            allow_endpoint_change=allow_endpoint_change)
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertIsInstance(error, deploy.DeployError)
        self.assertNotIn(COOLIFY_TOKEN, stdout + stderr + str(error))
        self.assertNotIn(API_KEY, stdout + stderr + str(error))
        self.assertNotIn(SERVICE_BODY_SECRET, stdout + stderr + str(error))
        return error, stdout, stderr

    def assert_no_secrets(self, text):
        self.assertNotIn(COOLIFY_TOKEN, text)
        self.assertNotIn(API_KEY, text)
        self.assertNotIn(SERVICE_BODY_SECRET, text)


class BundleValidationTests(DeployTest):
    def assert_invalid(self, bundle, fragment=None):
        with self.assertRaises(deploy.DeployError) as raised:
            deploy.validate_bundle_shape(bundle)
        self.assertEqual(raised.exception.stage, 'validate')
        if fragment:
            self.assertIn(fragment, str(raised.exception))
        self.assertNotIn(API_KEY, str(raised.exception))
        return raised.exception

    def test_canonical_bundle_projects_and_validates(self):
        bundle = self.bundle()
        expected = deploy.validate_bundle_shape(bundle)
        self.assertEqual(expected.service_uuid, SERVICE_UUID)
        self.assertEqual(expected.service_name, SERVICE_NAME)
        self.assertEqual(expected.container_name, CONTAINER_NAME)
        self.assertEqual(expected.image_tag, IMAGE_TAG)
        self.assertEqual(expected.image_id, IMAGE_ID)
        self.assertEqual(expected.domain, DOMAIN)
        self.assertEqual(expected.local_url, LOCAL_URL)
        self.assertEqual(expected.api_url, API_URL)
        self.assertEqual(expected.parallel, 4)
        self.assertEqual(expected.n_ctx, 262144)

    def test_missing_or_wrong_top_level_fields_are_rejected(self):
        for field in ('schema_version', 'machine', 'recipe', 'compose', 'target'):
            with self.subTest(field=field):
                bundle = self.bundle()
                del bundle[field]
                self.assert_invalid(bundle, field)
        for version in (0, 2, '1', True):
            with self.subTest(version=version):
                bundle = self.bundle()
                bundle['schema_version'] = version
                self.assert_invalid(bundle, 'schema_version')
        for field in ('machine', 'recipe'):
            with self.subTest(field=field):
                bundle = self.bundle()
                bundle[field] = ''
                self.assert_invalid(bundle, field)

    def test_target_fields_are_required_and_cross_checked(self):
        for field in ('schema_version', 'service_uuid', 'service_name',
                      'container_name', 'domain', 'local_url', 'image_id',
                      'api_url'):
            with self.subTest(field=field):
                bundle = self.bundle()
                del bundle['target'][field]
                self.assert_invalid(bundle, field)
        mutations = (
            ('service_uuid', '../' + SERVICE_UUID),
            ('service_uuid', ''),
            ('service_name', 'other-service'),
            ('container_name', 'unrelated-container'),
            ('image_id', 'sha256:abc'),
            ('image_id', IMAGE_ID.upper()),
            ('schema_version', 2),
        )
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                bundle = self.bundle()
                bundle['target'][field] = value
                self.assert_invalid(bundle, field)

    def test_domain_must_be_a_bare_http_or_https_origin(self):
        for value in ('https://inkling.example', 'http://inkling.example:8080'):
            with self.subTest(value=value):
                bundle = self.bundle()
                bundle['target']['domain'] = value
                deploy.validate_bundle_shape(bundle)
        for value in ('ftp://inkling.example', 'inkling.example',
                      'https://inkling.example/v1', 'https://inkling.example/',
                      'https://user:pass@inkling.example',
                      'https://inkling.example?query=1',
                      'https://inkling.example#fragment'):
            with self.subTest(value=value):
                bundle = self.bundle()
                bundle['target']['domain'] = value
                self.assert_invalid(bundle, 'domain')

    def test_local_and_api_urls_are_checked(self):
        for value in ('http://0.0.0.0:18080', 'http://192.168.50.210:18080',
                      'https://127.0.0.1:18080', 'http://127.0.0.1:18080/health'):
            with self.subTest(value=value):
                bundle = self.bundle()
                bundle['target']['local_url'] = value
                self.assert_invalid(bundle, 'local_url')
        for value in ('http://127.0.0.1:8000/api/v1/', 'http://127.0.0.1:8000',
                      'http://127.0.0.1:8000/api/v1?x=1',
                      'http://192.168.50.210:8000/api/v1'):
            with self.subTest(value=value):
                bundle = self.bundle()
                bundle['target']['api_url'] = value
                self.assert_invalid(bundle, 'api_url')

    def test_compose_structure_is_rejected(self):
        mutations = (
            ('multi service', lambda s, c: c['services'].__setitem__('extra', {'image': 'x'})),
            ('build', lambda s, c: c['services'][SERVICE_NAME].__setitem__('build', {})),
            ('pull policy', lambda s, c: c['services'][SERVICE_NAME].__setitem__('pull_policy', 'always')),
            ('missing environment', lambda s, c: c['services'][SERVICE_NAME].pop('environment')),
            ('missing command', lambda s, c: c['services'][SERVICE_NAME].pop('command')),
            ('missing mem_limit', lambda s, c: c['services'][SERVICE_NAME].pop('mem_limit')),
            ('missing memswap_limit', lambda s, c: c['services'][SERVICE_NAME].pop('memswap_limit')),
            ('missing cpu_shares', lambda s, c: c['services'][SERVICE_NAME].pop('cpu_shares')),
            ('missing devices', lambda s, c: c['services'][SERVICE_NAME].pop('devices')),
            ('missing volumes', lambda s, c: c['services'][SERVICE_NAME].pop('volumes')),
            ('missing ports', lambda s, c: c['services'][SERVICE_NAME].pop('ports')),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                bundle = self.bundle()
                mutate(bundle, bundle['compose'])
                self.assert_invalid(bundle)

    def test_api_key_must_be_a_required_interpolation(self):
        for value in ('literal-' + API_KEY, '${API_KEY:-fallback}',
                      '${OTHER}', '', '${API_KEY}${OTHER}'):
            with self.subTest(value=value):
                bundle = self.bundle()
                service(bundle)['environment']['API_KEY'] = value
                error = self.assert_invalid(bundle, 'API_KEY')
                self.assertNotIn('literal-' + API_KEY, str(error))
        for value in ('${API_KEY}', '${API_KEY:?set API_KEY}',
                      '${API_KEY:?set API_KEY as a Coolify secret}'):
            with self.subTest(value=value):
                bundle = self.bundle()
                service(bundle)['environment']['API_KEY'] = value
                deploy.validate_bundle_shape(bundle)

    def test_other_environment_values_must_be_literal(self):
        for key, value in (('MODEL_FILE', '${MODEL_FILE}'),
                           ('TOTAL_CONTEXT', '${TOTAL_CONTEXT:-1}'),
                           ('THREADS', 'sensitive-value-$THREADS')):
            with self.subTest(key=key):
                bundle = self.bundle()
                service(bundle)['environment'][key] = value
                error = self.assert_invalid(bundle, key)
                self.assertNotIn('sensitive-value-$THREADS', str(error))
        for key in ('TOTAL_CONTEXT', 'PARALLEL'):
            with self.subTest(key=key):
                bundle = self.bundle()
                service(bundle)['environment'][key] = '0'
                self.assert_invalid(bundle, key)
        bundle = self.bundle()
        service(bundle)['environment']['TOTAL_CONTEXT'] = '1000'
        service(bundle)['environment']['PARALLEL'] = '3'
        self.assert_invalid(bundle, 'divisible')

    def test_ports_must_be_loopback_and_match_the_local_url(self):
        for ports in (
            ['0.0.0.0:18080:8080'],
            ['127.0.0.1:18081:8080'],
            ['18080:8080'],
            [],
        ):
            with self.subTest(ports=ports):
                bundle = self.bundle()
                service(bundle)['ports'] = ports
                self.assert_invalid(bundle, 'port')
        bundle = self.bundle()
        service(bundle)['ports'] = [{
            'host_ip': '127.0.0.1', 'published': '18080', 'target': '8080',
            'protocol': 'tcp',
        }]
        deploy.validate_bundle_shape(bundle)

    def test_resources_must_be_parseable_and_safe(self):
        for key, value in (('mem_limit', '0'), ('mem_limit', '17x'),
                           ('memswap_limit', '16g'), ('cpu_shares', 0),
                           ('cpu_shares', 'many')):
            with self.subTest(key=key, value=value):
                bundle = self.bundle()
                service(bundle)[key] = value
                self.assert_invalid(bundle, key)

    def test_model_mount_must_be_read_only_bind(self):
        for mutate in (
            lambda volume: volume.__setitem__('read_only', False),
            lambda volume: volume.pop('read_only'),
            lambda volume: volume.__setitem__('type', 'volume'),
            lambda volume: volume.__setitem__('target', '/data'),
            lambda volume: volume.__setitem__('source', 'relative/path'),
        ):
            with self.subTest():
                bundle = self.bundle()
                mutate(service(bundle)['volumes'][0])
                self.assert_invalid(bundle)

    def test_command_must_be_a_nonempty_argument_list(self):
        for value in (None, '', [], 'docker run sentinel', ['-lv', 4]):
            with self.subTest(value=value):
                bundle = self.bundle()
                service(bundle)['command'] = value
                self.assert_invalid(bundle, 'command')

    def test_validator_error_is_sanitized_and_stops_before_runtime(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        http = NoHTTP()

        def leaky_validator(_bundle):
            raise ValueError('validator saw ' + COOLIFY_TOKEN)

        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=http)
        error, stdout, stderr = self.failed(
            deployer, bundle, validator=leaky_validator)
        self.assertEqual(error.stage, 'validate')
        self.assertEqual(docker.calls, [])
        self.assertEqual(http.calls, [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_validator_must_return_a_mapping(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP())
        error, _stdout, _stderr = self.failed(
            deployer, bundle, validator=lambda _bundle: None)
        self.assertEqual(error.stage, 'validate')
        self.assertEqual(docker.calls, [])


class HostTests(DeployTest):
    def test_wrong_host_is_refused_before_any_docker_or_api_work(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        http = NoHTTP()
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=http,
            hostname=lambda: 'not-the-bundle-machine')
        error, stdout, stderr = self.failed(deployer, bundle, dry_run=True)
        self.assertEqual(error.stage, 'host')
        self.assertEqual(docker.calls, [])
        self.assertEqual(http.calls, [])
        self.assertNotIn('not-the-bundle-machine', stdout + stderr)


class DryRunTests(DeployTest):
    def test_dry_run_needs_no_credentials_and_makes_no_network_calls(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle, running=True)])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP(), environment={})
        result, error, stdout, stderr = self.attempt(
            deployer, bundle, dry_run=True)
        self.assertIsNone(error)
        self.assertEqual(result['status'], 'dry-run')
        self.assertEqual(result['container_id'], OLD_ID)
        self.assertIn(OLD_ID, stdout)
        self.assertIn('not checked', stdout)
        self.assertIn('readiness: incomplete', stdout)
        self.assertIn('deploy  : not attempted', stdout)
        self.assertEqual(docker.calls.count(service(bundle)['image']), 1)
        self.assertEqual(docker.calls.count(CONTAINER_NAME), 1)
        self.assert_no_secrets(stdout + stderr)

    def test_dry_run_still_refuses_image_mismatch(self):
        bundle = self.bundle()
        wrong = image_document(bundle, image_id='sha256:' + 'c' * 64)
        docker = FakeDocker(bundle, [container(bundle)], image=wrong)
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP(), environment={})
        error, _stdout, _stderr = self.failed(
            deployer, bundle, dry_run=True)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('image', str(error))

    def test_dry_run_refuses_a_missing_container(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [None])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP(), environment={})
        error, _stdout, _stderr = self.failed(
            deployer, bundle, dry_run=True)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('absent', str(error))

    def test_dry_run_allows_the_current_container_to_use_an_older_image(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(
            bundle, image_id='sha256:' + 'd' * 64,
            image_tag='inkling-coolify:older-candidate')])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP(), environment={})
        result, error, stdout, stderr = self.attempt(
            deployer, bundle, dry_run=True)
        self.assertIsNone(error)
        self.assertEqual(result['status'], 'dry-run')
        self.assertIn('readiness: incomplete', stdout)
        self.assert_no_secrets(stdout + stderr)


class SuccessfulDeployTests(DeployTest):
    def success(self, *, stopped=False, domain=None, envs=None,
                containers=None):
        bundle = self.bundle()
        if domain is not None:
            bundle['target']['domain'] = domain
        starting = container(
            bundle, container_id=NEW_ID, running=True, health='starting')
        healthy = container(bundle, container_id=NEW_ID, running=True,
                            health='healthy')
        old = container(bundle, running=not stopped)
        if containers is None:
            containers = [old, starting, healthy]
        http = FakeHTTP(envs=envs, domain=bundle['target']['domain'])
        deployer, docker, http, clock = self.deployer(
            bundle, containers=containers, http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(error, msg=(stdout + stderr))
        return bundle, result, stdout, stderr, docker, http, clock

    def assert_profile(self, bundle, http):
        service_patch = [
            call for call in http.calls
            if call['method'] == 'PATCH' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(service_patch), 1)
        payload = service_patch[0]['payload']
        self.assertEqual(set(payload), {
            'docker_compose_raw', 'instant_deploy', 'urls'})
        self.assertIs(payload['instant_deploy'], False)
        self.assertEqual(payload['urls'], [{
            'name': bundle['target']['service_name'],
            'url': bundle['target']['domain'],
        }])
        self.assertEqual(urlsplit(payload['urls'][0]['url']).path, '')
        self.assertNotIn('/v1', payload['urls'][0]['url'])
        decoded = base64.b64decode(payload['docker_compose_raw'], validate=True)
        self.assertEqual(yaml.safe_load(decoded), bundle['compose'])
        self.assertEqual(
            decoded, yaml.safe_dump(bundle['compose'], sort_keys=False).encode())
        self.assertEqual(service_patch[0]['token'], COOLIFY_TOKEN)

        env_changes = [
            call for call in http.calls
            if call['method'] in ('PATCH', 'POST') and call['url'] == ENVS_URL
        ]
        self.assertGreaterEqual(len(env_changes), 1)
        self.assertEqual(env_changes[0]['payload'], {
            'key': 'API_KEY', 'value': API_KEY, 'is_literal': True})
        self.assertEqual(env_changes[0]['token'], COOLIFY_TOKEN)

    def test_running_target_full_flow(self):
        bundle, result, stdout, stderr, docker, http, clock = self.success()
        self.assertEqual(result['status'], 'deployed')
        self.assertEqual(result['container_id'], NEW_ID)
        self.assertEqual(result['slots'], 4)
        self.assertEqual(result['n_ctx'], 262144)
        self.assertIn(NEW_ID, stdout)
        self.assertIn('running, healthy', stdout)
        self.assertIn('slots   : 4 x n_ctx=262144', stdout)
        self.assert_no_secrets(stdout + stderr)
        self.assert_profile(bundle, http)

        service_gets = [
            call for call in http.calls
            if call['method'] == 'GET' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(service_gets), 2)
        self.assertTrue(all(call['token'] == COOLIFY_TOKEN
                            for call in service_gets))
        env_gets = [
            call for call in http.calls
            if call['method'] == 'GET' and call['url'] == ENVS_URL
        ]
        self.assertEqual(len(env_gets), 1)
        slot_calls = [
            call for call in http.calls if call['url'] == SLOTS_URL
        ]
        self.assertEqual(len(slot_calls), 2)
        self.assertTrue(all(call['token'] == API_KEY for call in slot_calls))
        restarts = [
            call for call in http.calls
            if call['method'] == 'POST' and call['url'] == SERVICE_URL + '/restart'
        ]
        self.assertEqual(len(restarts), 1)
        self.assertEqual(restarts[0]['payload'], {})
        self.assertIsNone(restarts[0]['classify_errors'])
        self.assertEqual(http.calls_to('/start'), [])

        # Only declared service endpoints and the local slots probe are used.
        for call in http.calls:
            self.assertIn(call['url'], {
                SERVICE_URL, ENVS_URL, SERVICE_URL + '/restart', SLOTS_URL})
            if call['url'] == SLOTS_URL:
                self.assertEqual(call['token'], API_KEY)
            else:
                self.assertEqual(call['token'], COOLIFY_TOKEN)
        self.assertEqual(clock.sleeps, [2.0])
        self.assertGreaterEqual(docker.calls.count(CONTAINER_NAME), 3)

    def test_stopped_target_skips_busy_probe_but_uses_start(self):
        bundle, result, stdout, stderr, _docker, http, clock = self.success(
            stopped=True)
        self.assertEqual(result['status'], 'deployed')
        slot_calls = [call for call in http.calls if call['url'] == SLOTS_URL]
        self.assertEqual(len(slot_calls), 1,
                         'only the post-start slots verification may run')
        starts = [
            call for call in http.calls
            if call['method'] == 'POST' and call['url'] == SERVICE_URL + '/start'
        ]
        self.assertEqual(len(starts), 1)
        self.assertEqual(http.calls_to('/restart'), [])
        self.assert_profile(bundle, http)
        self.assertEqual(clock.sleeps, [2.0])
        self.assertIn('stopped', stdout)
        self.assert_no_secrets(stdout + stderr)

    def start_already_running_attempt(self, *, containers, code):
        bundle = self.bundle()
        http = FakeHTTP(start_error=classified_start_error(code))
        deployer, docker, http, clock = self.deployer(
            bundle, containers=containers, http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        return (bundle, result, error, stdout, stderr, docker, http, clock)

    def test_stopped_target_start_already_running_falls_back_to_restart(self):
        bundle = self.bundle()
        stopped = container(bundle, running=False)
        starting = container(
            bundle, container_id=NEW_ID, running=True, health='starting')
        healthy = container(
            bundle, container_id=NEW_ID, running=True, health='healthy')
        (_bundle, result, error, stdout, stderr, _docker, http,
         clock) = self.start_already_running_attempt(
            containers=[stopped, stopped, starting, healthy],
            code='service_already_running')

        self.assertIsNone(error, msg=(stdout + stderr))
        self.assertEqual(result['status'], 'deployed')
        actions = [
            (call['method'], call['url']) for call in http.calls
            if call['method'] == 'POST'
            and call['url'] in (SERVICE_URL + '/start',
                                SERVICE_URL + '/restart')
        ]
        self.assertEqual(actions, [
            ('POST', SERVICE_URL + '/start'),
            ('POST', SERVICE_URL + '/restart'),
        ])
        self.assertEqual(http.calls_to('/start')[0]['payload'], {})
        self.assertEqual(http.calls_to('/start')[0]['classify_errors'], {
            (400, 'Service is already running.'): 'service_already_running'})
        self.assertEqual(http.calls_to('/restart')[0]['payload'], {})
        self.assertEqual(clock.sleeps, [2.0])
        self.assert_profile(bundle, http)
        self.assert_no_secrets(stdout + stderr)

    def test_other_start_http_errors_are_not_retried(self):
        bundle = self.bundle()
        stopped = container(bundle, running=False)
        for code in (None, 'unexpected_error'):
            with self.subTest(code=code):
                (_bundle, result, error, stdout, stderr, _docker, http,
                 _clock) = self.start_already_running_attempt(
                    containers=[stopped], code=code)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertEqual(error.stage, 'start')
                self.assertIn('HTTP 400', error.message)
                self.assertEqual(len(http.calls_to('/start')), 1)
                self.assertEqual(http.calls_to('/restart'), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_start_already_running_does_not_restart_a_now_running_container(self):
        bundle = self.bundle()
        stopped = container(bundle, running=False)
        running = container(bundle, running=True, health='healthy')
        (_bundle, result, error, stdout, stderr, _docker, http,
         _clock) = self.start_already_running_attempt(
            containers=[stopped, running],
            code='service_already_running')
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertEqual(error.stage, 'start')
        self.assertIn('running', error.message)
        self.assertEqual(http.calls_to('/restart'), [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_start_already_running_does_not_restart_a_replaced_container(self):
        bundle = self.bundle()
        stopped = container(bundle, running=False)
        replacement = container(
            bundle, container_id=NEW_ID, running=False, health='unknown',
            status='created')
        (_bundle, result, error, stdout, stderr, _docker, http,
         _clock) = self.start_already_running_attempt(
            containers=[stopped, replacement],
            code='service_already_running')
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertEqual(error.stage, 'start')
        self.assertIn('changed', error.message)
        self.assertEqual(http.calls_to('/restart'), [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_post_is_used_when_api_key_is_not_an_existing_coolify_key(self):
        bundle, result, stdout, stderr, _docker, http, _clock = self.success(
            envs=[{'key': 'TOTAL_CONTEXT', 'value': 'masked'}])
        env_changes = [
            call for call in http.calls
            if call['url'] == ENVS_URL and call['method'] in ('PATCH', 'POST')
        ]
        self.assertEqual(len(env_changes), 1)
        self.assertEqual(env_changes[0]['method'], 'POST')
        self.assertEqual(env_changes[0]['payload'], {
            'key': 'API_KEY', 'value': API_KEY, 'is_literal': True})
        self.assert_profile(bundle, http)
        self.assert_no_secrets(stdout + stderr)

    def test_current_container_may_use_an_older_image_for_upgrade_or_rollback(self):
        for old_image in (
            {'image_id': 'sha256:' + '1' * 64,
             'image_tag': 'strata-cross-test:candidate'},
            {'image_id': 'sha256:' + '2' * 64,
             'image_tag': 'inkling-coolify:previous'},
        ):
            with self.subTest(old_image=old_image['image_tag']):
                bundle = self.bundle()
                old = container(bundle, **old_image)
                new = container(bundle, container_id=NEW_ID)
                http = FakeHTTP()
                deployer, _docker, http, _clock = self.deployer(
                    bundle, containers=[old, new], http=http)
                result, error, stdout, stderr = self.attempt(deployer, bundle)
                self.assertIsNone(error, msg=(stdout + stderr))
                self.assertEqual(result['status'], 'deployed')
                self.assertEqual(result['container_id'], NEW_ID)
                self.assertEqual(result['old_container_id'], OLD_ID)
                self.assert_profile(bundle, http)
                self.assertIn('endpoint: fqdn matches target.domain', stdout)
                self.assertNotIn('--allow-endpoint-change', stdout)
                self.assert_no_secrets(stdout + stderr)

    def test_https_domain_origin_is_preserved_exactly(self):
        bundle, _result, stdout, stderr, _docker, http, _clock = self.success(
            domain='https://inkling.example:8443')
        patch = [
            call for call in http.calls
            if call['method'] == 'PATCH' and call['url'] == SERVICE_URL
        ][0]
        self.assertEqual(patch['payload']['urls'], [{
            'name': SERVICE_NAME, 'url': 'https://inkling.example:8443'}])
        self.assert_no_secrets(stdout + stderr)

    def test_service_body_is_never_printed_and_no_stop_is_called(self):
        bundle, _result, stdout, stderr, _docker, http, _clock = self.success()
        self.assertNotIn(SERVICE_BODY_SECRET, stdout + stderr)
        self.assertNotIn('service-response', stdout + stderr)
        self.assertEqual(http.calls_to('/stop'), [])


class EndpointStabilityTests(DeployTest):
    """The declared Coolify origin is a stable contract, not deploy state."""

    @staticmethod
    def endpoint_body(fqdn=_UNSET):
        application = {
            'name': SERVICE_NAME,
            'status': 'running:healthy',
            'ports_exposes': None,
        }
        if fqdn is not _UNSET:
            application['fqdn'] = fqdn
        return {
            'uuid': SERVICE_UUID,
            'name': SERVICE_NAME,
            'applications': [application],
            'secret': SERVICE_BODY_SECRET,
        }

    def deploy(self, http, *, bundle=None, allow_endpoint_change=False):
        bundle = bundle if bundle is not None else self.bundle()
        old = container(bundle)
        starting = container(
            bundle, container_id=NEW_ID, running=True, health='starting')
        healthy = container(
            bundle, container_id=NEW_ID, running=True, health='healthy')
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[old, starting, healthy], http=http)
        return self.attempt(
            deployer, bundle, allow_endpoint_change=allow_endpoint_change)

    def assert_patch_uses_declared_origin(self, http):
        patches = [
            call for call in http.calls
            if call['method'] == 'PATCH' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(patches), 1)
        urls = patches[0]['payload']['urls']
        self.assertEqual(urls, [{'name': SERVICE_NAME, 'url': DOMAIN}])
        self.assertEqual(urlsplit(urls[0]['url']).path, '')
        self.assertNotIn('/v1', urls[0]['url'])

    def test_populated_mismatch_refuses_before_any_mutation(self):
        bundle = self.bundle()
        current = 'http://old-endpoint.example'
        http = FakeHTTP(service_body=self.endpoint_body(current))
        deployer, _docker, http, _clock = self.deployer(bundle, http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('fqdn', error.message)
        self.assertIn('--allow-endpoint-change', error.message)
        self.assertEqual(http.mutating_calls(), [])
        self.assertEqual(http.calls_to('/start'), [])
        self.assertEqual(http.calls_to('/restart'), [])
        self.assertNotIn(current, stdout + stderr + str(error))
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_same_stable_origin_is_accepted(self):
        http = FakeHTTP()
        result, error, stdout, stderr = self.deploy(http)
        self.assertIsNone(error, msg=(stdout + stderr))
        self.assertEqual(result['status'], 'deployed')
        self.assertIn('endpoint: fqdn matches target.domain', stdout)
        self.assertNotIn('--allow-endpoint-change', stdout)
        self.assert_patch_uses_declared_origin(http)
        self.assert_no_secrets(stdout + stderr)

    def test_empty_fqdn_initializes_declared_origin(self):
        for label, fqdn in (
                ('empty', ''), ('null', None), ('missing', _UNSET)):
            with self.subTest(fqdn=label):
                http = FakeHTTP(service_bodies=[
                    self.endpoint_body(fqdn),
                    self.endpoint_body(DOMAIN),
                ])
                result, error, stdout, stderr = self.deploy(http)
                self.assertIsNone(error, msg=(stdout + stderr))
                self.assertEqual(result['status'], 'deployed')
                self.assertIn('endpoint: empty fqdn', stdout)
                self.assertNotIn('--allow-endpoint-change', stdout)
                self.assert_patch_uses_declared_origin(http)
                self.assert_no_secrets(stdout + stderr)

    def test_explicit_flag_repairs_known_origin(self):
        http = FakeHTTP(service_bodies=[
            self.endpoint_body('http://old-endpoint.example'),
            self.endpoint_body(DOMAIN),
        ])
        result, error, stdout, stderr = self.deploy(
            http, allow_endpoint_change=True)
        self.assertIsNone(error, msg=(stdout + stderr))
        self.assertEqual(result['status'], 'deployed')
        self.assertIn('WARNING', stdout)
        self.assertIn('--allow-endpoint-change', stdout)
        self.assert_patch_uses_declared_origin(http)
        self.assert_no_secrets(stdout + stderr)

    def test_malformed_or_multidomain_fails_closed_even_when_allowed(self):
        values = (
            'http://first.example,http://second.example',
            'https://old-endpoint.example/v1',
            'not-a-url',
            123,
            ['http://old-endpoint.example'],
        )
        bundle = self.bundle()
        for current in values:
            with self.subTest(current=current):
                http = FakeHTTP(service_body=self.endpoint_body(current))
                deployer, _docker, http, _clock = self.deployer(
                    bundle, http=http)
                result, error, stdout, stderr = self.attempt(
                    deployer, bundle, allow_endpoint_change=True)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertEqual(error.stage, 'preflight')
                self.assertIn('fqdn', error.message)
                self.assertEqual(http.mutating_calls(), [])
                self.assertNotIn(str(current), stdout + stderr + str(error))
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_allow_flag_cannot_bypass_other_preflight_guards(self):
        bundle = self.bundle()
        cases = []

        wrong_image = FakeDocker(
            bundle, [container(bundle)],
            image=image_document(bundle, image_id='sha256:' + 'e' * 64))
        cases.append(('image', wrong_image, [
            {'id': index, 'n_ctx': 262144, 'is_processing': False}
            for index in range(4)
        ]))
        cases.append(('ownership', FakeDocker(bundle, [
            container(bundle, name='/replacement')]), [
            {'id': index, 'n_ctx': 262144, 'is_processing': False}
            for index in range(4)
        ]))
        busy = [
            {'id': index, 'n_ctx': 262144, 'is_processing': index == 2}
            for index in range(4)
        ]
        cases.append(('busy', FakeDocker(bundle, [
            container(bundle, running=True)]), busy))

        for label, docker, slots in cases:
            with self.subTest(guard=label):
                http = FakeHTTP(slots=slots)
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, docker=docker, http=http)
                result, error, stdout, stderr = self.attempt(
                    deployer, bundle, allow_endpoint_change=True)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertEqual(error.stage, 'preflight')
                self.assertEqual(http.mutating_calls(), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_scheme_change_requires_explicit_flag_and_is_not_automatic(self):
        bundle = self.bundle()
        current = 'https' + DOMAIN[len('http'):]
        http = FakeHTTP(service_body=self.endpoint_body(current))
        deployer, _docker, http, _clock = self.deployer(bundle, http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('--allow-endpoint-change', error.message)
        self.assertEqual(http.mutating_calls(), [])
        self.assertNotIn(current, stdout + stderr + str(error))
        self.assert_no_secrets(stdout + stderr + str(error))

        http = FakeHTTP(service_bodies=[
            self.endpoint_body(current),
            self.endpoint_body(DOMAIN),
        ])
        result, error, stdout, stderr = self.deploy(
            http, allow_endpoint_change=True)
        self.assertIsNone(error, msg=(stdout + stderr))
        self.assertEqual(result['status'], 'deployed')
        self.assertIn('WARNING', stdout)
        self.assertTrue(DOMAIN.startswith('http://'))
        self.assert_patch_uses_declared_origin(http)
        self.assert_no_secrets(stdout + stderr)

    def test_allow_flag_cannot_bypass_credentials_or_host(self):
        bundle = self.bundle()
        cases = (
            ('credentials', {}, lambda: bundle['machine']),
            ('host',
             {'COOLIFY_TOKEN': COOLIFY_TOKEN, 'API_KEY': API_KEY},
             lambda: 'wrong-host'),
        )
        for label, environment, hostname in cases:
            with self.subTest(guard=label):
                http = NoHTTP()
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, http=http, environment=environment,
                    hostname=hostname)
                result, error, _stdout, _stderr = self.attempt(
                    deployer, bundle, allow_endpoint_change=True)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertEqual(error.stage, label)
                self.assertEqual(http.calls, [])

    def test_legacy_and_shared_bundles_share_the_guard(self):
        for label, bundle in (
                ('legacy', self.bundle()), ('shared', shared_bundle())):
            with self.subTest(mode=label):
                http = FakeHTTP(service_body=self.endpoint_body(
                    'http://old-endpoint.example'))
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, http=http)
                result, error, stdout, stderr = self.attempt(deployer, bundle)
                self.assertIsNone(result)
                self.assertIsNotNone(error)
                self.assertEqual(error.stage, 'preflight')
                self.assertIn('fqdn', error.message)
                self.assertEqual(_http.mutating_calls(), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_post_deploy_mismatch_is_still_checked_with_flag(self):
        http = FakeHTTP(service_bodies=[
            self.endpoint_body('http://old-endpoint.example'),
            self.endpoint_body('http://still-wrong.example'),
        ])
        result, error, stdout, stderr = self.deploy(
            http, allow_endpoint_change=True)
        self.assertIsNone(result)
        self.assertIsNotNone(error)
        self.assertEqual(error.stage, 'verify')
        self.assertIn('fqdn', error.message)
        self.assertNotEqual(http.mutating_calls(), [])
        self.assertNotIn('still-wrong.example', stdout + stderr + str(error))
        self.assert_no_secrets(stdout + stderr + str(error))


class RouteVerificationTests(DeployTest):
    def test_post_deploy_stale_fqdn_is_a_route_failure(self):
        bundle = self.bundle()
        stale = 'http://stale-route.example'
        stable_body = {
            'uuid': SERVICE_UUID,
            'applications': [{'name': SERVICE_NAME, 'fqdn': DOMAIN}],
            'secret': SERVICE_BODY_SECRET,
        }
        stale_body = {
            'uuid': SERVICE_UUID,
            'applications': [{'name': SERVICE_NAME, 'fqdn': stale}],
            'secret': SERVICE_BODY_SECRET,
        }
        http = FakeHTTP(service_bodies=[stable_body, stale_body])
        deployer, _docker, http, _clock = self.deployer(
            bundle,
            containers=[container(bundle), container(bundle, container_id=NEW_ID)],
            http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'verify')
        self.assertIn('route', str(error).lower())
        self.assertEqual(http.calls_to('/stop'), [])
        service_patches = [
            call for call in http.calls
            if call['method'] == 'PATCH' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(service_patches), 1)
        service_gets = [
            call for call in http.calls
            if call['method'] == 'GET' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(service_gets), 2)
        self.assertNotIn(stale, stdout + stderr + str(error))
        self.assert_no_secrets(stdout + stderr + str(error))


class RefusalTests(DeployTest):
    def test_busy_slots_refuse_before_any_mutation(self):
        bundle = self.bundle()
        busy = [
            {'id': index, 'n_ctx': 262144,
             'is_processing': index == 2}
            for index in range(4)
        ]
        http = FakeHTTP(slots=busy)
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[container(bundle, running=True)], http=http)
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('busy', str(error))
        self.assertEqual(http.mutating_calls(), [])

    def test_unavailable_slots_refuse_before_any_mutation(self):
        bundle = self.bundle()
        http = FakeHTTP(slots_error=RuntimeError(
            'transport detail contains ' + COOLIFY_TOKEN))
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[container(bundle, running=True)], http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('slots', str(error))
        self.assertEqual(http.mutating_calls(), [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_empty_or_malformed_slots_refuse(self):
        bundle = self.bundle()
        for slots in ([], None, [{'id': 0}]):
            with self.subTest(slots=slots):
                http = FakeHTTP(slots=slots)
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, containers=[container(bundle, running=True)],
                    http=http)
                error, _stdout, _stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'preflight')
                self.assertEqual(_http.mutating_calls(), [])

    def test_local_image_tag_must_resolve_to_the_pinned_id(self):
        bundle = self.bundle()
        docker = FakeDocker(
            bundle, [container(bundle)],
            image=image_document(bundle, image_id='sha256:' + 'e' * 64))
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP())
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('image', str(error))

    def test_missing_local_image_tag_refuses(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)], image=None)
        docker.image = None
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP())
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('image', str(error))

    def test_absent_target_container_fails_safely(self):
        bundle = self.bundle()
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[None], http=NoHTTP())
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('absent', str(error))

    def test_current_container_ownership_is_checked_by_name(self):
        bundle = self.bundle()
        foreign = container(bundle, name='/someone-elses-container')
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[foreign], http=NoHTTP())
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('ownership', str(error))

    def test_missing_running_state_is_not_treated_as_stopped(self):
        bundle = self.bundle()
        broken = container(bundle, running=True)
        del broken['State']['Running']
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[broken], http=NoHTTP())
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('state', str(error))

    def test_service_uuid_mismatch_refuses_before_mutation(self):
        bundle = self.bundle()
        body = {
            'uuid': 'different-uuid',
            'applications': [{'name': SERVICE_NAME}],
            'secret': SERVICE_BODY_SECRET,
        }
        http = FakeHTTP(service_body=body)
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[container(bundle)], http=http)
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertEqual(http.mutating_calls(), [])

    def test_application_membership_refuses_before_mutation(self):
        bundle = self.bundle()
        body = {
            'uuid': SERVICE_UUID,
            'applications': [{'name': 'other'}],
            'secret': SERVICE_BODY_SECRET,
        }
        http = FakeHTTP(service_body=body)
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[container(bundle)], http=http)
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('service', str(error))
        self.assertEqual(http.mutating_calls(), [])

    def test_get_envs_failure_refuses_before_mutation(self):
        bundle = self.bundle()
        http = FakeHTTP(envs_error=RuntimeError('masked body ' + API_KEY))
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[container(bundle)], http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'preflight')
        self.assertEqual(http.mutating_calls(), [])
        self.assert_no_secrets(stdout + stderr + str(error))


class CredentialTests(DeployTest):
    def test_real_deploy_requires_both_environment_secrets(self):
        for environment in (
            {},
            {'COOLIFY_TOKEN': COOLIFY_TOKEN},
            {'API_KEY': API_KEY},
        ):
            with self.subTest(environment=sorted(environment)):
                bundle = self.bundle()
                docker = FakeDocker(bundle, [container(bundle)])
                http = NoHTTP()
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, docker=docker, http=http, environment=environment)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'credentials')
                self.assertEqual(docker.calls, [])
                self.assertEqual(http.calls, [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_control_characters_in_a_secret_are_refused(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        http = NoHTTP()
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=http,
            environment={
                'COOLIFY_TOKEN': COOLIFY_TOKEN,
                'API_KEY': API_KEY + '\nsecond-line',
            })
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'credentials')
        self.assertEqual(docker.calls, [])
        self.assertEqual(http.calls, [])
        self.assert_no_secrets(stdout + stderr + str(error))


class WaitTests(DeployTest):
    def test_health_timeout_is_bounded_and_never_rolls_back(self):
        bundle = self.bundle()
        starting = container(bundle, container_id=NEW_ID, health='starting')
        http = FakeHTTP()
        deployer, _docker, http, clock = self.deployer(
            bundle, containers=[container(bundle), starting], http=http)
        error, stdout, stderr = self.failed(deployer, bundle, timeout=6)
        self.assertEqual(error.stage, 'wait')
        self.assertIn('timed out', str(error))
        self.assertLessEqual(clock.value, 6.0)
        self.assertGreater(clock.value, 0)
        self.assertTrue(all(seconds > 0 for seconds in clock.sleeps))
        self.assertEqual(http.calls_to('/stop'), [])
        self.assert_no_secrets(stdout + stderr)

    def test_unhealthy_replacement_fails_fast(self):
        bundle = self.bundle()
        unhealthy = container(bundle, container_id=NEW_ID, health='unhealthy')
        deployer, _docker, _http, clock = self.deployer(
            bundle, containers=[container(bundle), unhealthy])
        error, _stdout, _stderr = self.failed(deployer, bundle, timeout=30)
        self.assertEqual(error.stage, 'wait')
        self.assertIn('unhealthy', str(error))
        self.assertEqual(clock.sleeps, [])

    def test_replacement_with_wrong_image_fails_closed(self):
        bundle = self.bundle()
        wrong = container(bundle, container_id=NEW_ID,
                          image_id='sha256:' + '9' * 64)
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[container(bundle), wrong])
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'wait')
        self.assertIn('image', str(error))

    def test_stopped_replacement_fails(self):
        bundle = self.bundle()
        stopped = container(bundle, container_id=NEW_ID, running=False)
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[container(bundle), stopped])
        error, _stdout, _stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'wait')
        self.assertIn('not running', str(error))

    def test_created_state_is_waited_through_until_running_and_healthy(self):
        bundle = self.bundle()
        created = container(bundle, container_id=NEW_ID, running=False,
                            status='created', health='starting')
        healthy = container(bundle, container_id=NEW_ID)
        deployer, _docker, _http, clock = self.deployer(
            bundle, containers=[container(bundle), created, healthy])
        result, error, _stdout, _stderr = self.attempt(deployer, bundle)
        self.assertIsNone(error)
        self.assertEqual(result['container_id'], NEW_ID)
        self.assertEqual(clock.sleeps, [2.0])

    def test_same_container_id_is_not_accepted_as_replacement(self):
        bundle = self.bundle()
        same = container(bundle, container_id=OLD_ID, health='healthy')
        deployer, _docker, _http, clock = self.deployer(
            bundle, containers=[container(bundle), same])
        error, _stdout, _stderr = self.failed(deployer, bundle, timeout=4)
        self.assertEqual(error.stage, 'wait')
        self.assertIn('timed out', str(error))
        self.assertLessEqual(clock.value, 4.0)


class RuntimeVerificationTests(DeployTest):
    def verify_failure(self, mutate, *, bundle=None):
        bundle = bundle or self.bundle()
        old = container(bundle)
        new = container(bundle, container_id=NEW_ID, health='healthy')
        mutate(new)
        deployer, _docker, http, _clock = self.deployer(
            bundle, containers=[old, new], http=FakeHTTP())
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'verify', msg=str(error))
        self.assertEqual(http.calls_to('/stop'), [])
        self.assert_no_secrets(stdout + stderr + str(error))
        return error

    def test_literal_environment_mismatch_is_rejected(self):
        def mutate(new):
            new['Config']['Env'] = [
                entry for entry in new['Config']['Env']
                if not entry.startswith('TOTAL_CONTEXT=')
            ] + ['TOTAL_CONTEXT=999999']
        error = self.verify_failure(mutate)
        self.assertIn('TOTAL_CONTEXT', str(error))

    def test_missing_literal_environment_key_is_rejected(self):
        def mutate(new):
            new['Config']['Env'] = [
                entry for entry in new['Config']['Env']
                if not entry.startswith('THREADS=')
            ]
        self.verify_failure(mutate)

    def test_api_key_mismatch_is_rejected_without_printing_either_value(self):
        def mutate(new):
            new['Config']['Env'] = [
                'API_KEY=wrong-secret-' + API_KEY
                if entry.startswith('API_KEY=') else entry
                for entry in new['Config']['Env']
            ]
        error = self.verify_failure(mutate)
        self.assertIn('API_KEY', str(error))
        self.assertNotIn('wrong-secret', str(error))

    def test_missing_api_key_is_rejected(self):
        def mutate(new):
            new['Config']['Env'] = [
                entry for entry in new['Config']['Env']
                if not entry.startswith('API_KEY=')
            ]
        self.verify_failure(mutate)

    def test_api_key_containing_equals_is_compared_correctly(self):
        bundle = self.bundle()
        key = 'api=key=with=equals-sentinel'
        old = container(bundle, environment=runtime_environment(bundle, key))
        new = container(bundle, container_id=NEW_ID,
                        environment=runtime_environment(bundle, key))
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[old, new],
            environment={'COOLIFY_TOKEN': COOLIFY_TOKEN, 'API_KEY': key})
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(error)
        self.assertEqual(result['container_id'], NEW_ID)
        self.assertNotIn(key, stdout + stderr)

    def test_resource_limits_are_compared(self):
        for field, value in (('Memory', 1), ('MemorySwap', 0),
                             ('CpuShares', 2)):
            with self.subTest(field=field):
                self.verify_failure(
                    lambda new, field=field, value=value:
                    new['HostConfig'].__setitem__(field, value))

    def test_devices_are_compared_exactly(self):
        for devices in (['/dev/kfd'], ['/dev/kfd', '/dev/dri', '/dev/null']):
            with self.subTest(devices=devices):
                self.verify_failure(
                    lambda new, devices=devices:
                    new['HostConfig'].__setitem__(
                        'Devices',
                        [{'PathOnHost': path, 'PathInContainer': path,
                          'CgroupPermissions': 'rwm'} for path in devices]))

    def test_model_mount_must_be_the_expected_read_only_bind(self):
        for mutate in (
            lambda new: new['Mounts'][0].__setitem__('RW', True),
            lambda new: new['Mounts'][0].__setitem__('Source', '/tmp/wrong'),
            lambda new: new.__setitem__('Mounts', []),
            lambda new: new['Mounts'][0].__setitem__('Type', 'volume'),
        ):
            with self.subTest():
                self.verify_failure(mutate)

    def test_command_is_compared(self):
        for command in (['-lv', '3'], [], None):
            with self.subTest(command=command):
                self.verify_failure(
                    lambda new, command=command:
                    new['Config'].__setitem__('Cmd', command))

    def test_published_port_must_stay_loopback_and_exact(self):
        mutations = (
            {'8080/tcp': [{'HostIp': '0.0.0.0', 'HostPort': '18080'}]},
            {'8080/tcp': [{'HostIp': '127.0.0.1', 'HostPort': '18081'}]},
            {'8080/tcp': [{'HostIp': '127.0.0.1', 'HostPort': '18080'}],
             '8081/tcp': [{'HostIp': '127.0.0.1', 'HostPort': '18081'}]},
            {},
        )
        for bindings in mutations:
            with self.subTest(bindings=bindings):
                self.verify_failure(
                    lambda new, bindings=bindings:
                    new['HostConfig'].__setitem__(
                        'PortBindings', copy.deepcopy(bindings)))

    def test_local_tag_must_remain_recorded_on_the_replacement(self):
        self.verify_failure(
            lambda new: new['Config'].__setitem__(
                'Image', 'inkling-coolify:other'))

    def test_malformed_environment_entries_are_rejected(self):
        for env in (['NO_EQUALS'], 'not-a-list', ['API_KEY=' + API_KEY, 'API_KEY=duplicate']):
            with self.subTest(env=env):
                self.verify_failure(
                    lambda new, env=env:
                    new['Config'].__setitem__('Env', env))

    def test_final_slots_count_and_context_are_checked(self):
        good = [
            {'id': index, 'n_ctx': 262144, 'is_processing': False}
            for index in range(4)
        ]
        cases = (
            ([{'id': 0, 'n_ctx': 262144}], 'count'),
            ([{'id': index, 'n_ctx': 262144} for index in range(3)], 'count'),
            ([{'id': index, 'n_ctx': 262143} for index in range(4)], 'n_ctx'),
            ([{'id': index, 'n_ctx': 'bad'} for index in range(4)], 'n_ctx'),
            ([], 'count'),
            (None, 'slots'),
        )
        for slots, fragment in cases:
            with self.subTest(slots=slots):
                bundle = self.bundle()
                old = container(bundle)
                new = container(bundle, container_id=NEW_ID)
                http = FakeHTTP(slot_responses=[good, slots])
                deployer, _docker, http, _clock = self.deployer(
                    bundle, containers=[old, new], http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'verify')
                self.assertIn(fragment, str(error))
                self.assertEqual(http.calls_to('/stop'), [])
                self.assert_no_secrets(stdout + stderr)

    def test_slots_endpoint_failure_during_verification_is_sanitized(self):
        bundle = self.bundle()
        good = [
            {'id': index, 'n_ctx': 262144, 'is_processing': False}
            for index in range(4)
        ]
        http = FakeHTTP(slot_responses=[
            good, RuntimeError('body with ' + API_KEY + ' and ' + SERVICE_BODY_SECRET)])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, containers=[container(bundle),
                                container(bundle, container_id=NEW_ID)],
            http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'verify')
        self.assertNotIn(API_KEY, str(error))
        self.assertNotIn(SERVICE_BODY_SECRET, str(error))
        self.assert_no_secrets(stdout + stderr)


class SharedContextTests(DeployTest):
    """Deploy mechanics for a bounded shared-paged Strata runtime.

    The descriptor is an optional Compose service extension; it is not a new
    bundle key or schema version.  Legacy bundles keep the uniform
    TOTAL_CONTEXT/PARALLEL verification and never call the extra endpoints.
    """

    def shared_http(self, bundle, *, runtime=None, props=None, slots=None,
                    **kwargs):
        if runtime is None:
            runtime = shared_runtime(bundle)
        if props is None:
            props = shared_props(bundle)
        if slots is None:
            slots = shared_slots(bundle)
        return FakeHTTP(runtime=runtime, props=props, slots=slots, **kwargs)

    def shared_deployer(self, bundle, *, containers=None, http=None,
                        environment=None):
        if containers is None:
            containers = [container(bundle),
                          container(bundle, container_id=NEW_ID)]
        if http is None:
            http = self.shared_http(bundle)
        return self.deployer(bundle, containers=containers, http=http,
                             environment=environment)

    def shared_success(self, *, model_alias=None):
        bundle = shared_bundle(model_alias=model_alias)
        http = self.shared_http(bundle)
        deployer, docker, http, _clock = self.shared_deployer(
            bundle, http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(error, msg=(stdout + stderr))
        return bundle, result, stdout, stderr, docker, http

    def verify_failure(self, mutate, *, bundle=None):
        bundle = bundle if bundle is not None else shared_bundle()
        old = container(bundle)
        new = container(bundle, container_id=NEW_ID)
        mutate(new)
        http = self.shared_http(bundle)
        deployer, _docker, http, _clock = self.shared_deployer(
            bundle, containers=[old, new], http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'verify', msg=str(error))
        self.assertEqual(http.calls_to('/stop'), [])
        self.assert_no_secrets(stdout + stderr + str(error))
        return error

    def test_bundle_projection_exposes_keyed_heterogeneous_limits(self):
        bundle = shared_bundle()
        expected = deploy.validate_bundle_shape(bundle)
        self.assertIsNotNone(expected.runtime)
        self.assertIsNone(expected.total_context)
        self.assertIsNone(expected.n_ctx)
        self.assertEqual(expected.runtime.max_context, 262144)
        self.assertEqual(expected.runtime.parallel, 4)
        self.assertEqual(expected.runtime.kv_token_budget, 360448)
        self.assertEqual(expected.runtime.short_context, 32768)
        self.assertEqual(expected.runtime.long_slot, 0)
        self.assertEqual(expected.runtime.slot_limits,
                         (262144, 32768, 32768, 32768))
        self.assertEqual(expected.runtime.context_mode, 'shared-paged')
        self.assertEqual(expected.runtime.native_patch, NATIVE_PATCH)
        self.assertEqual(expected.runtime.model_alias, 'inkling-2-mini')
        self.assertEqual(expected.entrypoint, tuple(SHARED_ENTRYPOINT))
        self.assertEqual(expected.healthcheck_test,
                         tuple(SHARED_HEALTHCHECK_TEST))
        self.assertNotIn('TOTAL_CONTEXT',
                         env_mapping(service(bundle)))

    def test_shared_deploy_verifies_runtime_props_and_heterogeneous_slots(self):
        bundle, result, stdout, stderr, _docker, http = self.shared_success()
        self.assertEqual(result['status'], 'deployed')
        self.assertEqual(result['slots'], 4)
        self.assertEqual(result['n_ctx'], 262144)
        self.assertEqual(http.calls_to('/stop'), [])
        self.assertIn('slots', stdout)
        self.assert_no_secrets(stdout + stderr)

        runtime_calls = http.calls_to('/runtime')
        props_calls = http.calls_to('/props')
        slot_calls = http.calls_to('/slots')
        self.assertEqual(len(runtime_calls), 1)
        self.assertEqual(len(props_calls), 1)
        self.assertEqual(len(slot_calls), 2)
        for call in runtime_calls + props_calls + slot_calls:
            self.assertEqual(call['method'], 'GET')
            self.assertEqual(call['token'], API_KEY)

        patch = [
            call for call in http.calls
            if call['method'] == 'PATCH' and call['url'] == SERVICE_URL
        ]
        self.assertEqual(len(patch), 1)
        decoded = yaml.safe_load(base64.b64decode(
            patch[0]['payload']['docker_compose_raw']))
        projected = decoded['services']['inkling']
        self.assertEqual(projected['x-inkling-runtime'], SHARED_DESCRIPTOR)
        self.assertEqual(projected['entrypoint'], SHARED_ENTRYPOINT)
        self.assertEqual(projected['healthcheck']['test'],
                         SHARED_HEALTHCHECK_TEST)
        self.assertNotIn('TOTAL_CONTEXT', projected['environment'])

    def test_expected_model_alias_is_the_literal_environment_value(self):
        bundle, result, _stdout, _stderr, _docker, http = self.shared_success(
            model_alias='inkling-lab')
        self.assertEqual(result['status'], 'deployed')
        self.assertEqual(len(http.calls_to('/props')), 1)
        self.assertEqual(env_mapping(service(bundle))['MODEL_ALIAS'],
                         'inkling-lab')

    def test_runtime_policy_mismatches_are_rejected(self):
        cases = {
            'wrong schema': {'schema_version': 2},
            'wrong engine': {'engine': 'llama.cpp'},
            'wrong mode': {'context_mode': 'shared-uniform'},
            'loaded false': {'loaded': False},
            'loaded not boolean': {'loaded': 1},
            'missing marker': {'native_patch': None},
            'wrong marker': {'native_patch': 'unbounded'},
            'wrong max context': {'max_context': 131072},
            'wrong parallel': {'parallel': 2},
            'wrong budget': {'kv_token_budget': 262144},
            'wrong short context': {'short_context': 16384},
            'wrong long slot': {'long_slot': 1},
            'uniform slot limits': {'slot_limits': [262144, 262144,
                                                    262144, 262144]},
            'wrong strict device': {'strict_device': False},
            'wrong preallocation': {'preallocated': False},
            'string context': {'max_context': '262144'},
        }
        for detail, overrides in cases.items():
            with self.subTest(detail=detail):
                bundle = shared_bundle()
                runtime = shared_runtime(bundle)
                for key, value in overrides.items():
                    if value is None:
                        runtime.pop(key)
                    else:
                        runtime[key] = value
                http = self.shared_http(bundle, runtime=runtime)
                deployer, _docker, http, _clock = self.shared_deployer(
                    bundle, http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'verify')
                self.assertEqual(http.calls_to('/stop'), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_props_context_slots_and_literal_alias_are_rejected(self):
        cases = {
            'wrong context': {'default_generation_settings': {'n_ctx': 131072}},
            'missing context': {'default_generation_settings': {}},
            'wrong slot count': {'total_slots': 2},
            'wrong alias': {'model_alias': 'other-model'},
            'missing alias': {'model_alias': None},
            'missing settings': {'default_generation_settings': None},
        }
        for detail, overrides in cases.items():
            with self.subTest(detail=detail):
                bundle = shared_bundle()
                props = shared_props(bundle)
                for key, value in overrides.items():
                    if value is None:
                        props.pop(key)
                    else:
                        props[key] = value
                http = self.shared_http(bundle, props=props)
                deployer, _docker, http, _clock = self.shared_deployer(
                    bundle, http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'verify')
                self.assertEqual(http.calls_to('/stop'), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_missing_runtime_or_props_endpoint_is_sanitized(self):
        for kwargs, detail in (
            ({'runtime_error': RuntimeError(
                'runtime body ' + API_KEY + ' ' + SERVICE_BODY_SECRET)},
             'runtime'),
            ({'props_error': RuntimeError(
                'props body ' + API_KEY + ' ' + SERVICE_BODY_SECRET)},
             'props'),
        ):
            with self.subTest(detail=detail):
                bundle = shared_bundle()
                http = self.shared_http(bundle, **kwargs)
                deployer, _docker, http, _clock = self.shared_deployer(
                    bundle, http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'verify')
                self.assertIn(detail, str(error))
                self.assertEqual(http.calls_to('/stop'), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_heterogeneous_slot_limits_must_match_unique_ids(self):
        def slots(*, ids=(0, 1, 2, 3), limits=(262144, 32768, 32768, 32768)):
            return [
                {'id': slot_id, 'n_ctx': n_ctx_value,
                 'is_processing': False, 'n_prompt_tokens': 0}
                for slot_id, n_ctx_value in zip(ids, limits)
            ]

        cases = {
            'uniform limits': slots(limits=(262144, 262144, 262144, 262144)),
            'swapped limits': slots(limits=(32768, 262144, 32768, 32768)),
            'short slots all long': slots(limits=(262144,) * 4),
            'duplicate id': slots(ids=(0, 0, 2, 3)),
            'unknown id': slots(ids=(0, 1, 2, 4)),
            'missing slot': slots(ids=(0, 1, 2)),
            'extra slot': slots(ids=(0, 1, 2, 3, 4),
                                limits=(262144, 32768, 32768, 32768, 32768)),
            'empty list': [],
        }
        for detail, final in cases.items():
            with self.subTest(detail=detail):
                bundle = shared_bundle()
                good = shared_slots(bundle)
                http = self.shared_http(bundle, slot_responses=[good, final])
                deployer, _docker, http, _clock = self.shared_deployer(
                    bundle, http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'verify')
                self.assertEqual(http.calls_to('/stop'), [])
                self.assert_no_secrets(stdout + stderr + str(error))

    def test_current_legacy_llama_busy_slots_block_shared_target(self):
        target = shared_bundle()
        current = container(canonical_bundle(), running=True)
        busy = [
            {'id': index, 'n_ctx': 262144, 'is_processing': index == 1,
             'n_prompt_tokens': 4}
            for index in range(4)
        ]
        http = self.shared_http(target, slots=busy)
        deployer, _docker, http, _clock = self.deployer(
            target, containers=[current], http=http)
        error, stdout, stderr = self.failed(deployer, target)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('busy', str(error))
        self.assertEqual(http.mutating_calls(), [])
        self.assertEqual(http.calls_to('/runtime'), [])
        self.assertEqual(http.calls_to('/props'), [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_current_shared_strata_busy_slots_block_legacy_rollback(self):
        target = canonical_bundle()
        current = container(shared_bundle(), running=True)
        current['Config']['Env'] = [
            f'{key}={value}'
            for key, value in runtime_environment(shared_bundle()).items()
        ]
        busy = [
            {'id': index, 'n_ctx': 262144 if index == 0 else 32768,
             'is_processing': index == 3, 'n_prompt_tokens': 9}
            for index in range(4)
        ]
        http = FakeHTTP(slots=busy)
        deployer, _docker, http, _clock = self.deployer(
            target, containers=[current], http=http)
        error, stdout, stderr = self.failed(deployer, target)
        self.assertEqual(error.stage, 'preflight')
        self.assertIn('busy', str(error))
        self.assertEqual(http.mutating_calls(), [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_shared_dry_run_needs_no_http_or_credentials(self):
        bundle = shared_bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=NoHTTP(), environment={})
        result, error, stdout, stderr = self.attempt(
            deployer, bundle, dry_run=True)
        self.assertIsNone(error, msg=(stdout + stderr))
        self.assertEqual(result['status'], 'dry-run')
        self.assertIn('not checked', stdout)
        self.assertIn('readiness: incomplete', stdout)
        self.assertIn('shared-paged', stdout)
        self.assertEqual(docker.calls.count(bundle['target']['container_name']),
                         1)
        self.assert_no_secrets(stdout + stderr)

    def test_entrypoint_and_healthcheck_are_verified_when_declared(self):
        mutations = {
            'wrong entrypoint': lambda new: new['Config'].__setitem__(
                'Entrypoint', ['/bin/sh']),
            'missing entrypoint': lambda new: new['Config'].__setitem__(
                'Entrypoint', None),
            'wrong healthcheck': lambda new: new['Config'].__setitem__(
                'Healthcheck', {'Test': ['CMD', '/bin/false']}),
            'missing healthcheck': lambda new: new['Config'].__setitem__(
                'Healthcheck', None),
        }
        for detail, mutate in mutations.items():
            with self.subTest(detail=detail):
                self.verify_failure(mutate)

    def test_top_level_descriptor_is_rejected_before_mutation(self):
        bundle = shared_bundle()
        descriptor = service(bundle).pop('x-inkling-runtime')
        bundle['compose']['x-inkling-runtime'] = descriptor
        docker = FakeDocker(bundle, [container(bundle)])
        http = NoHTTP()
        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=http)
        error, stdout, stderr = self.failed(deployer, bundle)
        self.assertEqual(error.stage, 'validate')
        self.assertEqual(docker.calls, [])
        self.assertEqual(http.calls, [])
        self.assert_no_secrets(stdout + stderr + str(error))

    def test_malformed_descriptor_or_policy_stops_before_mutation(self):
        cases = {
            'unknown engine': lambda s: s.__setitem__(
                'x-inkling-runtime', {'engine': 'llama.cpp',
                                      'context_mode': 'shared-paged'}),
            'unknown mode': lambda s: s.__setitem__(
                'x-inkling-runtime', {'engine': 'strata-inkling',
                                      'context_mode': 'uniform'}),
            'extra descriptor key': lambda s: s.__setitem__(
                'x-inkling-runtime', {'engine': 'strata-inkling',
                                      'context_mode': 'shared-paged',
                                      'max_context': 262144}),
            'descriptor missing mode': lambda s: s.__setitem__(
                'x-inkling-runtime', {'engine': 'strata-inkling'}),
            'descriptor not mapping': lambda s: s.__setitem__(
                'x-inkling-runtime', 'shared-paged'),
            'budget mismatch': lambda s: s['environment'].__setitem__(
                'STRATA_KV_TOKEN_BUDGET', '262144'),
            'short exceeds long': lambda s: s['environment'].__setitem__(
                'STRATA_KV_SHORT_CONTEXT', '524288'),
            'long slot out of range': lambda s: s['environment'].__setitem__(
                'STRATA_KV_LONG_SLOT', '4'),
            'strict device disabled': lambda s: s['environment'].__setitem__(
                'STRATA_KV_STRICT_DEVICE', '0'),
            'preallocation disabled': lambda s: s['environment'].__setitem__(
                'STRATA_KV_PREALLOCATE', '0'),
            'noncanonical parallel': lambda s: s['environment'].__setitem__(
                'PARALLEL', '04'),
            'parallel above native max': lambda s: s['environment'].__setitem__(
                'PARALLEL', '65'),
            'parallel huge allocation': lambda s: s['environment'].__setitem__(
                'PARALLEL', '1000000000'),
            'context above int32': lambda s: s['environment'].__setitem__(
                'MAX_CONTEXT', '2147483648'),
            'budget huge canonical': lambda s: s['environment'].__setitem__(
                'STRATA_KV_TOKEN_BUDGET', '9' * 10000),
            'unaligned context': lambda s: s['environment'].__setitem__(
                'MAX_CONTEXT', '262200'),
        }
        for detail, mutate in cases.items():
            with self.subTest(detail=detail):
                bundle = shared_bundle()
                mutate(service(bundle))
                docker = FakeDocker(bundle, [container(bundle)])
                http = NoHTTP()
                deployer, _docker, _http, _clock = self.deployer(
                    bundle, docker=docker, http=http)
                error, stdout, stderr = self.failed(deployer, bundle)
                self.assertEqual(error.stage, 'validate')
                self.assertEqual(docker.calls, [])
                self.assertEqual(http.calls, [])
                self.assert_no_secrets(stdout + stderr + str(error))


class EnvSyncTests(DeployTest):
    """Opt-in reconciliation of Coolify's stored environment with the bundle."""

    def prepare(self, envs):
        bundle = self.bundle()
        old = container(bundle, running=True)
        starting = container(bundle, container_id=NEW_ID, running=True,
                             health='starting')
        healthy = container(bundle, container_id=NEW_ID, running=True,
                            health='healthy')
        http = FakeHTTP(envs=envs, domain=bundle['target']['domain'])
        deployer, docker, http, clock = self.deployer(
            bundle, containers=[old, starting, healthy], http=http)
        result, error, stdout, stderr = self.attempt(
            deployer, bundle, sync_envs=True)
        self.assertIsNone(error, msg=(stdout + stderr))
        return bundle, http, stdout

    def test_declared_keys_are_overwritten_and_stale_keys_pruned(self):
        bundle, http, stdout = self.prepare([
            {'key': 'API_KEY', 'value': 'masked', 'uuid': 'key-uuid'},
            {'key': 'ROCR_VISIBLE_DEVICES', 'value': 'masked', 'uuid': 'r-uuid'},
            {'key': 'TOTAL_CONTEXT', 'value': 'masked', 'uuid': 't-uuid'},
            {'key': 'STRATA_LEGACY_MOE', 'value': 'masked', 'uuid': 'b-uuid'},
            {'key': 'COOLIFY_URL', 'value': 'masked', 'uuid': 'c-uuid'},
            {'key': 'SERVICE_NAME_INKLING', 'value': 'masked', 'uuid': 's-uuid'},
        ])
        declared = {k: v for k, v in bundle['compose']['services']
                    [bundle['target']['service_name']]['environment'].items()
                    if k != 'API_KEY'}
        written = {
            call['payload']['key']: call['payload']['value']
            for call in http.calls
            if call['url'] == ENVS_URL and call['method'] in ('PATCH', 'POST')
            and call['payload'].get('key') != 'API_KEY'
        }
        self.assertEqual(written, declared)
        deletes = [call for call in http.calls if call['method'] == 'DELETE']
        self.assertEqual([call['url'] for call in deletes],
                         [ENVS_URL + '/b-uuid'])
        self.assertIn('pruned 1 stale key(s) (STRATA_LEGACY_MOE)', stdout)

    def test_missing_declared_key_is_created_and_api_key_is_kept(self):
        bundle, http, stdout = self.prepare([
            {'key': 'API_KEY', 'value': 'masked', 'uuid': 'key-uuid'},
            {'key': 'STRATA_LEGACY_MOE', 'value': 'masked', 'uuid': 'b-uuid'},
        ])
        posts = [call for call in http.calls
                 if call['method'] == 'POST' and call['url'] == ENVS_URL
                 and call['payload'].get('key') != 'API_KEY']
        self.assertTrue(posts)
        self.assertTrue(all(call['payload']['is_literal'] for call in posts))
        deletes = [call for call in http.calls if call['method'] == 'DELETE']
        self.assertEqual([call['url'] for call in deletes],
                         [ENVS_URL + '/b-uuid'])
        self.assertNotIn('API_KEY', stdout.split('synchronized', 1)[1])

    def test_without_the_flag_the_stored_environment_is_untouched(self):
        bundle = self.bundle()
        old = container(bundle, running=True)
        starting = container(bundle, container_id=NEW_ID, running=True,
                             health='starting')
        healthy = container(bundle, container_id=NEW_ID, running=True,
                            health='healthy')
        http = FakeHTTP(envs=[
            {'key': 'API_KEY', 'value': 'masked', 'uuid': 'key-uuid'},
            {'key': 'STRATA_LEGACY_MOE', 'value': 'masked', 'uuid': 'b-uuid'},
        ], domain=bundle['target']['domain'])
        deployer, docker, http, clock = self.deployer(
            bundle, containers=[old, starting, healthy], http=http)
        result, error, stdout, stderr = self.attempt(deployer, bundle)
        self.assertIsNone(error)
        self.assertFalse([c for c in http.calls
                          if c['method'] == 'DELETE' or
                          (c['url'] == ENVS_URL and c['method'] == 'POST')])
        self.assertNotIn('synchronized', stdout)


class TimeoutValidationTests(DeployTest):
    def test_timeout_must_be_finite_and_positive(self):
        for value in (0, -1, -0.5, math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(deploy.DeployError) as raised:
                    deploy.validate_timeout(value)
                self.assertEqual(raised.exception.stage, 'timeout')
        for value in (0.5, 1, 900):
            self.assertEqual(deploy.validate_timeout(value), float(value))

    def test_invalid_timeout_stops_before_validator_docker_or_network(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        http = NoHTTP()

        def never(_bundle):
            raise AssertionError('validator must not run for an invalid timeout')

        deployer, _docker, _http, _clock = self.deployer(
            bundle, docker=docker, http=http)
        error, _stdout, _stderr = self.failed(
            deployer, bundle, timeout=math.inf, validator=never)
        self.assertEqual(error.stage, 'timeout')
        self.assertEqual(docker.calls, [])
        self.assertEqual(http.calls, [])


class ContractLoadingTests(DeployTest):
    def test_runtime_loader_accepts_the_real_contract(self):
        validator = deploy.load_validator()
        self.assertTrue(callable(validator))
        bundle = validator(self.bundle())
        self.assertEqual(bundle['target']['service_uuid'], SERVICE_UUID)

    def test_loader_accepts_an_explicit_contract_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'deployment_recipe.py'
            path.write_text(
                'def validate_bundle(bundle):\n'
                '    return {**bundle, "loaded": True}\n',
                encoding='utf-8')
            validator = deploy.load_validator(path)
            self.assertEqual(validator({'x': 1}), {'x': 1, 'loaded': True})

    def test_missing_contract_is_a_clear_safe_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / 'deployment_recipe.py'
            with self.assertRaises(deploy.DeployError) as raised:
                deploy.load_validator(missing)
        self.assertEqual(raised.exception.stage, 'validate')
        self.assertIn('deployment_recipe', str(raised.exception))
        self.assert_no_secrets(str(raised.exception))

    def test_contract_without_validator_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'deployment_recipe.py'
            path.write_text('VALUE = 1\n', encoding='utf-8')
            with self.assertRaises(deploy.DeployError) as raised:
                deploy.load_validator(path)
        self.assertIn('validate_bundle', str(raised.exception))

    def test_contract_import_error_is_sanitized(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'deployment_recipe.py'
            path.write_text(
                "raise RuntimeError('import failure ' + %r)\n" % COOLIFY_TOKEN,
                encoding='utf-8')
            with self.assertRaises(deploy.DeployError) as raised:
                deploy.load_validator(path)
        self.assertNotIn(COOLIFY_TOKEN, str(raised.exception))


class FakeResponse:
    def __init__(self, body=b'{}', status=200):
        self.body = body
        self.status = status

    def read(self, limit=-1):
        if limit < 0:
            return self.body
        return self.body[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.error is not None:
            raise self.error
        return self.response


class TransportTests(DeployTest):
    def test_bearer_header_is_sent_only_to_the_fixed_request(self):
        opener = FakeOpener(FakeResponse(b'{"ok": true}'))
        client = deploy.HttpClient(opener=opener)
        result = client.request_json(
            'GET', SERVICE_URL, token=COOLIFY_TOKEN, stage='preflight')
        self.assertEqual(result, {'ok': True})
        request, timeout = opener.requests[0]
        self.assertEqual(request.get_header('Authorization'),
                         'Bearer ' + COOLIFY_TOKEN)
        self.assertEqual(request.full_url, SERVICE_URL)
        self.assertNotIn(COOLIFY_TOKEN, request.full_url)
        self.assertGreater(timeout, 0)
        self.assertLessEqual(timeout, deploy.REQUEST_TIMEOUT)

    def test_redirects_are_rejected_without_echoing_the_location(self):
        handler = deploy._NoRedirectHandler()
        request = urllib.request.Request('https://origin.example/api')
        with self.assertRaises(deploy.DeployError) as raised:
            handler.redirect_request(
                request, None, 302, 'Found', {}, 'https://attacker.example/steal')
        self.assertNotIn('attacker.example', str(raised.exception))
        self.assertNotIn(COOLIFY_TOKEN, str(raised.exception))

    def test_http_error_body_is_never_reported(self):
        body = io.BytesIO(('leaked error body ' + COOLIFY_TOKEN).encode())
        error = urllib.error.HTTPError(
            SERVICE_URL, 500, 'Internal Server Error', {}, body)
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json('GET', SERVICE_URL, token=COOLIFY_TOKEN,
                                stage='preflight')
        message = str(raised.exception)
        self.assertIn('HTTP 500', message)
        self.assertNotIn(COOLIFY_TOKEN, message)
        self.assertNotIn('leaked error body', message)
        self.assertNotIn('Internal Server Error', message)

    def test_http_error_body_is_not_read_without_classification(self):
        class CountingBody(io.BytesIO):
            def __init__(self, *args):
                super().__init__(*args)
                self.reads = 0

            def read(self, *args):
                self.reads += 1
                return super().read(*args)

        body = CountingBody(('leaked error body ' + COOLIFY_TOKEN).encode())
        error = urllib.error.HTTPError(
            SERVICE_URL, 500, 'Internal Server Error', {}, body)
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError):
            client.request_json('GET', SERVICE_URL, token=COOLIFY_TOKEN,
                                stage='preflight')
        self.assertEqual(body.reads, 0)

    def test_http_400_exact_start_message_is_classified_without_body(self):
        body = io.BytesIO(b'{"message":"Service is already running."}')
        error = urllib.error.HTTPError(
            SERVICE_URL + '/start', 400, 'Bad Request', {}, body)
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json(
                'POST', SERVICE_URL + '/start', token=COOLIFY_TOKEN,
                payload={}, stage='start',
                classify_errors={(400, 'Service is already running.'):
                                  'service_already_running'})
        exception = raised.exception
        self.assertEqual(exception.stage, 'start')
        self.assertEqual(exception.code, 'service_already_running')
        self.assertIn('HTTP 400', str(exception))
        self.assertNotIn('already running', str(exception))
        self.assertNotIn(COOLIFY_TOKEN, str(exception))

    def test_http_400_other_start_message_is_not_classified(self):
        body = io.BytesIO(
            b'{"message":"Something else failed.","detail":"sentinel"}')
        error = urllib.error.HTTPError(
            SERVICE_URL + '/start', 400, 'Bad Request', {}, body)
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json(
                'POST', SERVICE_URL + '/start', token=COOLIFY_TOKEN,
                payload={}, stage='start',
                classify_errors={(400, 'Service is already running.'):
                                  'service_already_running'})
        exception = raised.exception
        self.assertIsNone(exception.code)
        self.assertNotIn('Something else', str(exception))
        self.assertNotIn('sentinel', str(exception))

    def test_http_400_classification_requires_json_exact_status_and_size(self):
        message = b'{"message":"Service is already running."}'
        bodies = (
            b'not json',
            b'{"message":7}',
            b'[{"message":"Service is already running."}]',
            b'{"message":"service is already running."}',
            message + b' ' * (deploy.MAX_ERROR_BODY + 1),
        )
        for body_bytes in bodies:
            with self.subTest(body=body_bytes[:24]):
                error = urllib.error.HTTPError(
                    SERVICE_URL + '/start', 400, 'Bad Request', {},
                    io.BytesIO(body_bytes))
                client = deploy.HttpClient(opener=FakeOpener(error=error))
                with self.assertRaises(deploy.DeployError) as raised:
                    client.request_json(
                        'POST', SERVICE_URL + '/start', token=COOLIFY_TOKEN,
                        payload={}, stage='start',
                        classify_errors={(400, 'Service is already running.'):
                                          'service_already_running'})
                self.assertIsNone(raised.exception.code)

        error = urllib.error.HTTPError(
            SERVICE_URL + '/start', 500, 'Internal Server Error', {},
            io.BytesIO(message))
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json(
                'POST', SERVICE_URL + '/start', token=COOLIFY_TOKEN,
                payload={}, stage='start',
                classify_errors={(400, 'Service is already running.'):
                                  'service_already_running'})
        self.assertIsNone(raised.exception.code)

    def test_http_400_classified_body_secret_is_not_retained_or_reported(self):
        body = io.BytesIO(json.dumps({
            'message': 'Service is already running.',
            'secret': SERVICE_BODY_SECRET,
        }).encode())
        error = urllib.error.HTTPError(
            SERVICE_URL + '/start', 400, 'Bad Request', {}, body)
        client = deploy.HttpClient(opener=FakeOpener(error=error))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json(
                'POST', SERVICE_URL + '/start', token=COOLIFY_TOKEN,
                payload={}, stage='start',
                classify_errors={(400, 'Service is already running.'):
                                  'service_already_running'})
        self.assertEqual(raised.exception.code, 'service_already_running')
        self.assertNotIn(SERVICE_BODY_SECRET, str(raised.exception))

    def test_url_error_and_timeout_are_sanitized(self):
        for error in (urllib.error.URLError(COOLIFY_TOKEN), TimeoutError(COOLIFY_TOKEN)):

                client = deploy.HttpClient(opener=FakeOpener(error=error))
                with self.assertRaises(deploy.DeployError) as raised:
                    client.request_json('GET', SERVICE_URL,
                                        token=COOLIFY_TOKEN,
                                        stage='preflight')
                self.assertNotIn(COOLIFY_TOKEN, str(raised.exception))
                self.assertEqual(raised.exception.stage, 'preflight')

    def test_invalid_json_is_sanitized(self):
        body = ('not json ' + COOLIFY_TOKEN).encode()
        client = deploy.HttpClient(opener=FakeOpener(FakeResponse(body)))
        with self.assertRaises(deploy.DeployError) as raised:
            client.request_json('GET', SERVICE_URL, token=COOLIFY_TOKEN,
                                stage='preflight')
        self.assertNotIn(COOLIFY_TOKEN, str(raised.exception))
        self.assertIn('JSON', str(raised.exception))

    def test_unexpected_status_is_sanitized(self):
        client = deploy.HttpClient(
            opener=FakeOpener(FakeResponse(b'', status=204)))
        self.assertIsNone(client.request_json(
            'POST', SERVICE_URL + '/restart', token=COOLIFY_TOKEN,
            payload={}, stage='restart'))


class CliTests(DeployTest):
    def write_bundle(self, directory, bundle):
        path = Path(directory) / 'bundle.json'
        path.write_text(json.dumps(bundle), encoding='utf-8')
        return path

    def run_main(self, arguments):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = deploy.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_bundle_file_fails_without_traceback(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, _stdout, stderr = self.run_main(
                [str(Path(temporary) / 'missing.json')])
        self.assertEqual(code, 1)
        self.assertIn('bundle', stderr)
        self.assertIn('FAILED', stderr)

    def test_invalid_json_fails_without_echoing_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'bundle.json'
            path.write_text('{not json ' + COOLIFY_TOKEN, encoding='utf-8')
            code, stdout, stderr = self.run_main([str(path)])
        self.assertEqual(code, 1)
        self.assertNotIn(COOLIFY_TOKEN, stdout + stderr)
        self.assertIn('JSON', stderr)

    def test_malformed_bundle_is_rejected_before_docker(self):
        bundle = self.bundle()
        del bundle['target']['service_uuid']
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_bundle(temporary, bundle)
            with mock.patch.object(
                    deploy, 'load_validator',
                    return_value=deployment_recipe.validate_bundle):
                code, stdout, stderr = self.run_main([str(path), '--dry-run'])
        self.assertEqual(code, 1)
        self.assertIn('FAILED at validate', stderr)
        self.assertNotIn(COOLIFY_TOKEN, stdout + stderr)
        self.assertNotIn(API_KEY, stdout + stderr)

    def test_literal_api_key_is_rejected_without_echoing_it(self):
        bundle = self.bundle()
        service(bundle)['environment']['API_KEY'] = 'literal-' + API_KEY
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_bundle(temporary, bundle)
            with mock.patch.object(
                    deploy, 'load_validator',
                    return_value=deployment_recipe.validate_bundle):
                code, stdout, stderr = self.run_main(
                    [str(path), '--dry-run', '--timeout', '5'])
        self.assertEqual(code, 1)
        self.assertIn('FAILED at validate', stderr)
        self.assertNotIn('literal-' + API_KEY, stdout + stderr)
        self.assertNotIn(API_KEY, stdout + stderr)

    def test_invalid_timeout_is_rejected_before_reading_the_bundle(self):
        code, stdout, stderr = self.run_main(
            ['/does/not/exist.json', '--dry-run', '--timeout', 'nan'])
        self.assertEqual(code, 1)
        self.assertIn('FAILED at timeout', stderr)
        self.assertNotIn('bundle', stderr)
        self.assertNotIn(API_KEY, stdout + stderr)

    def test_dry_run_via_main_needs_no_credentials(self):
        bundle = self.bundle()
        docker = FakeDocker(bundle, [container(bundle)])
        clock = FakeClock()
        fake = deploy.Deployer(
            http=NoHTTP(), docker=docker, env={},
            hostname=lambda: bundle['machine'],
            now=clock.now, sleep=clock.sleep)
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_bundle(temporary, bundle)
            with mock.patch.object(deploy, 'load_validator',
                                   return_value=deployment_recipe.validate_bundle), \
                    mock.patch.object(deploy, 'Deployer', return_value=fake):
                code, stdout, stderr = self.run_main(
                    [str(path), '--dry-run', '--timeout', '30'])
        self.assertEqual(code, 0, stderr)
        self.assertIn('readiness: incomplete', stdout)

    def test_allow_endpoint_change_flag_is_explicit_and_default_off(self):
        bundle = self.bundle()
        fake = mock.Mock()
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_bundle(temporary, bundle)
            with mock.patch.object(
                    deploy, 'load_validator',
                    return_value=deployment_recipe.validate_bundle), \
                    mock.patch.object(
                        deploy, 'Deployer', return_value=fake):
                code, _stdout, stderr = self.run_main([str(path)])
                self.assertEqual(code, 0, stderr)
                self.assertIs(
                    fake.run.call_args.kwargs['allow_endpoint_change'], False)
                fake.reset_mock()
                code, _stdout, stderr = self.run_main(
                    [str(path), '--allow-endpoint-change'])
        self.assertEqual(code, 0, stderr)
        self.assertIs(
            fake.run.call_args.kwargs['allow_endpoint_change'], True)


if __name__ == '__main__':
    unittest.main()
