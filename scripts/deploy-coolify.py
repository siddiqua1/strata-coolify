#!/usr/bin/env python3
"""Apply an already projected Coolify bundle to one existing resource.

The deploy helper deliberately owns only Coolify mechanics.  It reads a
deterministic bundle produced by ``project-coolify.py`` (and validated by
``deployment_recipe.validate_bundle``), inspects the local Docker runtime, and
then updates exactly the Coolify service named in the bundle.

    python3 scripts/deploy-coolify.py BUNDLE --dry-run
    python3 scripts/deploy-coolify.py BUNDLE [--allow-endpoint-change] [--timeout 900]

Credentials come only from ``COOLIFY_TOKEN`` and ``API_KEY`` in the
environment.  Dry runs need neither, make no network calls, and never claim
full deploy readiness because they do not read the live service or slots.
Actual deploys refuse busy slots, an absent container, a wrong host, an
image mismatch, or a populated Coolify fqdn that differs from the bundle's
declared origin.  ``--allow-endpoint-change`` intentionally permits the
last repair only; it never bypasses the other guards.  There is no rollback
and no stop of another resource.

Exit codes: 0 deployed/dry run verified, 1 refused or failed.  Diagnostics name
the failing stage and never contain credentials or API response bodies.
"""
import argparse
import base64
import dataclasses
import hmac
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

CONTRACT_PATH = Path(__file__).resolve().parent / 'deployment_recipe.py'
DEFAULT_TIMEOUT = 900.0
REQUEST_TIMEOUT = 30.0
DOCKER_TIMEOUT = 30.0
POLL_INTERVAL = 2.0
MAX_API_BODY = 8 * 1024 * 1024
MAX_ERROR_BODY = 4096
_ALREADY_RUNNING_MESSAGE = 'Service is already running.'

_NAME_RE = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
_UUID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}')
_IMAGE_ID_RE = re.compile(r'sha256:[0-9a-f]{64}')
_IMAGE_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/@:-]*')
_ENV_KEY_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
_API_KEY_RE = re.compile(r'\$\{API_KEY(?::\?[^}]*)?\}')
_SIZE_RE = re.compile(r'([0-9]+)\s*([bkmgt])?(?:i?b)?', re.IGNORECASE)
_UNITS = {'': 1, 'b': 1, 'k': 1024, 'm': 1024 ** 2, 'g': 1024 ** 3,
          't': 1024 ** 4}
_RUNTIME_FIELDS = frozenset({
    'schema_version', 'engine', 'context_mode', 'max_context', 'parallel',
    'kv_token_budget', 'short_context', 'long_slot', 'slot_limits',
    'strict_device', 'preallocated', 'native_patch', 'loaded',
})



class DeployError(Exception):
    """A safe, stage-labelled refusal or failure."""

    def __init__(self, stage, message, code=None):
        self.stage = stage
        self.message = message
        self.code = code
        super().__init__(message)


def _fail(stage, message, code=None):
    raise DeployError(stage, message, code)


@dataclasses.dataclass(frozen=True)
class PortBinding:
    container_port: int
    protocol: str
    host_ip: str
    host_port: int


@dataclasses.dataclass(frozen=True)
class ExpectedRuntime:
    """Expected shared-paged policy declared by the Compose service.

    ``slot_limits`` is keyed by slot id and is deliberately heterogeneous:
    the long slot's logical cap is ``max_context`` and the short slots use
    ``short_context``.  None of these values is derived by dividing a
    TOTAL_CONTEXT pool.
    """
    engine: str
    context_mode: str
    max_context: int
    parallel: int
    kv_token_budget: int
    short_context: int
    long_slot: int
    slot_limits: tuple
    strict_device: bool
    preallocated: bool
    native_patch: str
    model_alias: str


@dataclasses.dataclass(frozen=True)
class ExpectedBundle:
    schema_version: int
    machine: str
    recipe: str
    compose: dict
    service_uuid: str
    service_name: str
    container_name: str
    domain: str
    local_url: str
    api_url: str
    image_tag: str
    image_id: str
    literal_environment: dict
    total_context: int | None
    parallel: int | None
    n_ctx: int | None
    command: tuple
    memory: int
    memory_swap: int
    cpu_shares: int
    devices: tuple
    model_source: str
    model_target: str
    ports: tuple
    runtime: ExpectedRuntime | None = None
    entrypoint: tuple | None = None
    healthcheck_test: tuple | None = None


def validate_timeout(value):
    """Return a finite positive timeout, or refuse before doing any work."""
    if isinstance(value, bool):
        _fail('timeout', 'timeout must be a finite positive number of seconds')
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        _fail('timeout', 'timeout must be a finite positive number of seconds')
    if not math.isfinite(timeout) or timeout <= 0:
        _fail('timeout', 'timeout must be a finite positive number of seconds')
    return timeout


def load_contract(path=None):
    """Load the shared ``deployment_recipe`` contract module lazily.

    Loading here avoids binding this helper to the contract module at import
    time; an unavailable or malformed contract is refused before any action.
    """
    contract = Path(path) if path is not None else CONTRACT_PATH
    if not contract.is_file():
        _fail('validate', 'deployment_recipe contract module is unavailable')
    try:
        spec = importlib.util.spec_from_file_location(
            'deployment_recipe_contract', contract)
        if spec is None or spec.loader is None:
            _fail('validate', 'deployment_recipe contract module is unavailable')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except DeployError:
        raise
    except Exception as exc:
        _fail('validate', 'cannot load deployment_recipe contract '
                          f'({type(exc).__name__})')
    return module


def load_validator(path=None):
    """Load the shared ``validate_bundle`` callable lazily."""
    module = load_contract(path)
    validator = getattr(module, 'validate_bundle', None)
    if not callable(validator):
        _fail('validate', 'deployment_recipe.validate_bundle is not callable')
    return validator


def _is_loopback(host):
    if not isinstance(host, str) or not host:
        return False
    if host.lower() == 'localhost':
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _url_parts(value, field):
    if not isinstance(value, str) or not value:
        _fail('validate', f'target {field} must be a non-empty URL')
    if value != value.strip() or any(character.isspace() for character in value):
        _fail('validate', f'target {field} must not contain whitespace')
    if '\\' in value or any(ord(character) < 32 for character in value):
        _fail('validate', f'target {field} contains unsafe characters')
    try:
        parts = urllib.parse.urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        _fail('validate', f'target {field} is not a valid URL')
    if parts.scheme not in ('http', 'https'):
        _fail('validate', f'target {field} must use http or https')
    if not parts.netloc or not host:
        _fail('validate', f'target {field} must include a host')
    if (parts.username is not None or parts.password is not None
            or '@' in parts.netloc):
        _fail('validate', f'target {field} must not contain user information')
    if parts.query or parts.fragment:
        _fail('validate', f'target {field} must not contain a query or fragment')
    if port is not None and not 0 < port < 65536:
        _fail('validate', f'target {field} has an invalid port')
    return parts, host, port


def _validate_domain(value):
    parts, host, _port = _url_parts(value, 'domain')
    if parts.path:
        _fail('validate', 'target domain must be a bare origin with no path')
    if host.startswith('.') or host.endswith('.') or '..' in host:
        _fail('validate', 'target domain has an invalid host')
    try:
        host.encode('ascii')
    except UnicodeEncodeError:
        _fail('validate', 'target domain host must be ASCII')
    return value


def _validate_local_url(value):
    parts, host, port = _url_parts(value, 'local_url')
    if parts.scheme != 'http' or not _is_loopback(host):
        _fail('validate', 'target local_url must be a host-local HTTP endpoint')
    if parts.path not in ('', '/'):
        _fail('validate', 'target local_url must not contain a path')
    if port is None:
        _fail('validate', 'target local_url must include an explicit port')
    return value


def _validate_api_url(value):
    parts, host, _port = _url_parts(value, 'api_url')
    if parts.scheme == 'http' and not _is_loopback(host):
        _fail('validate', 'target api_url may use HTTP only for a loopback host')
    path = parts.path
    if not path or path in ('/',) or path.endswith('/'):
        _fail('validate', 'target api_url must include an API path without a trailing slash')
    if any(segment in ('', '.', '..') for segment in path.split('/')[1:]):
        _fail('validate', 'target api_url has an invalid path')
    if host.startswith('.') or host.endswith('.') or '..' in host:
        _fail('validate', 'target api_url has an invalid host')
    return value


def _check_name(value, field):
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        _fail('validate', f'{field} must be a safe lowercase name')
    return value


def _check_target(target):
    if not isinstance(target, dict):
        _fail('validate', 'target must be a mapping')
    required = {'schema_version', 'service_uuid', 'service_name',
                'container_name', 'domain', 'local_url', 'image_id', 'api_url'}
    keys = set(target)
    if keys != required:
        missing = sorted(required - keys)
        extra = sorted(keys - required)
        _fail('validate', 'target fields are invalid; '
                          f'missing={missing} unsupported={extra}')
    if type(target['schema_version']) is not int or target['schema_version'] != 1:
        _fail('validate', 'target schema_version must be the integer 1')
    service_name = _check_name(target['service_name'], 'service_name')
    service_uuid = target['service_uuid']
    if not isinstance(service_uuid, str) or not _UUID_RE.fullmatch(service_uuid):
        _fail('validate', 'service_uuid must be a safe non-empty identifier')
    container_name = target['container_name']
    if not isinstance(container_name, str) or container_name != f'{service_name}-{service_uuid}':
        _fail('validate', 'container_name must be service_name-service_uuid')
    _validate_domain(target['domain'])
    _validate_local_url(target['local_url'])
    image_id = target['image_id']
    if not isinstance(image_id, str) or not _IMAGE_ID_RE.fullmatch(image_id):
        _fail('validate', 'image_id must be sha256: plus 64 lowercase hex characters')
    _validate_api_url(target['api_url'])
    return target


def _environment_mapping(service_definition):
    raw = service_definition.get('environment')
    if isinstance(raw, dict):
        entries = []
        for key, value in raw.items():
            if not isinstance(key, str) or not key:
                _fail('validate', 'environment keys must be non-empty strings')
            entries.append((key, value))
    elif isinstance(raw, list):
        entries = []
        seen = set()
        for entry in raw:
            if not isinstance(entry, str) or '=' not in entry:
                _fail('validate', 'environment list entries must be NAME=value strings')
            key, value = entry.split('=', 1)
            if not key:
                _fail('validate', 'environment keys must be non-empty strings')
            if key in seen:
                _fail('validate', f'environment key {key} is duplicated')
            seen.add(key)
            entries.append((key, value))
    else:
        _fail('validate', 'environment must be a mapping or a list')

    normalized = {}
    for key, value in entries:
        if not _ENV_KEY_RE.fullmatch(key):
            _fail('validate', f'environment key {key} is not a valid variable name')
        if isinstance(value, bool):
            text = 'true' if value else 'false'
        elif isinstance(value, int):
            text = str(value)
        elif isinstance(value, float):
            text = str(value)
        elif isinstance(value, str):
            text = value
        else:
            _fail('validate', f'environment value for {key} must be a scalar')
        normalized[key] = text

    api_key = normalized.get('API_KEY')
    if api_key is None:
        _fail('validate', 'environment API_KEY is required')
    if not isinstance(api_key, str) or not _API_KEY_RE.fullmatch(api_key):
        _fail('validate', 'environment API_KEY must be a required interpolation '
                          'such as ${API_KEY:?set API_KEY}')
    for key, value in normalized.items():
        if key == 'API_KEY':
            continue
        if '$' in value:
            _fail('validate', f'environment value for {key} must be literal; '
                              'only API_KEY may be interpolated')
    return normalized


def _legacy_context_values(environment):
    """The unchanged uniform llama.cpp policy: one TOTAL_CONTEXT / PARALLEL."""
    for key in ('TOTAL_CONTEXT', 'PARALLEL'):
        value = environment.get(key)
        if value is None or not value.isdigit() or int(value) <= 0:
            _fail('validate', f'environment {key} must be a positive integer')
    total = int(environment['TOTAL_CONTEXT'])
    workers = int(environment['PARALLEL'])
    if total % workers:
        _fail('validate', 'TOTAL_CONTEXT must be divisible by PARALLEL')
    return total, workers


def _shared_runtime(service_definition):
    """Return the contract-validated shared policy, or ``None`` for legacy.

    Descriptor and budget checks stay in ``deployment_recipe``; this helper
    only adapts the validated policy to the deploy projection.
    """
    if 'x-inkling-runtime' not in service_definition:
        return None
    try:
        module = load_contract()
        policy = module.shared_runtime_policy(service_definition)
    except DeployError:
        raise
    except ValueError as exc:
        # The shared contract produced this sanitized diagnostic.
        _fail('validate', str(exc))
    except Exception as exc:
        _fail('validate', 'shared-paged runtime policy is unavailable '
                          f'({type(exc).__name__})')
    if not isinstance(policy, dict):
        _fail('validate', 'shared-paged runtime policy is not a mapping')
    try:
        return ExpectedRuntime(
            engine=policy['engine'],
            context_mode=policy['context_mode'],
            max_context=policy['max_context'],
            parallel=policy['parallel'],
            kv_token_budget=policy['kv_token_budget'],
            short_context=policy['short_context'],
            long_slot=policy['long_slot'],
            slot_limits=tuple(policy['slot_limits']),
            strict_device=policy['strict_device'],
            preallocated=policy['preallocated'],
            native_patch=policy['native_patch'],
            model_alias=policy['model_alias'],
        )
    except (KeyError, TypeError, ValueError):
        _fail('validate', 'shared-paged runtime policy is malformed')


def _port_number(value, label):
    if isinstance(value, bool):
        _fail('validate', f'{label} must be a numeric port')
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.isdigit():
        number = int(value)
    else:
        _fail('validate', f'{label} must be a numeric port')
    if not 0 < number < 65536:
        _fail('validate', f'{label} must be between 1 and 65535')
    return number


def _short_port(entry):
    text = entry.strip()
    if not text:
        _fail('validate', 'service ports must not contain an empty entry')
    text, separator, protocol = text.partition('/')
    if separator and protocol not in ('tcp', 'udp'):
        _fail('validate', 'service ports must use tcp or udp')
    if text.startswith('['):
        end = text.find(']')
        if end < 0 or not text[end + 1:].startswith(':'):
            _fail('validate', 'service ports contain an invalid IPv6 entry')
        host = text[1:end]
        fields = text[end + 2:].split(':')
        if len(fields) != 2:
            _fail('validate', 'service ports must be loopback PUBLISHED:CONTAINER')
        published, target = fields
    else:
        fields = text.split(':')
        if len(fields) != 3:
            _fail('validate', 'service ports must be loopback HOST:CONTAINER '
                              'with an explicit loopback address')
        host, published, target = fields
    if not _is_loopback(host):
        _fail('validate', 'service port must bind a loopback host')
    return PortBinding(_port_number(target, 'container port'),
                       protocol or 'tcp', host,
                       _port_number(published, 'published port'))


def _long_port(entry):
    if 'published' not in entry or 'target' not in entry:
        _fail('validate', 'service long-form ports need published and target')
    host = entry.get('host_ip')
    if not isinstance(host, str) or not _is_loopback(host):
        _fail('validate', 'service long-form ports must bind a loopback host_ip')
    protocol = entry.get('protocol', 'tcp')
    if protocol not in ('tcp', 'udp'):
        _fail('validate', 'service long-form ports must use tcp or udp')
    return PortBinding(_port_number(entry['target'], 'container port'),
                       protocol, host,
                       _port_number(entry['published'], 'published port'))


def _parse_ports(service_definition, local_url):
    ports = service_definition.get('ports')
    if not isinstance(ports, list) or not ports:
        _fail('validate', 'service ports are required for the loopback diagnostic endpoint')
    parsed = []
    for entry in ports:
        if isinstance(entry, dict):
            parsed.append(_long_port(entry))
        elif isinstance(entry, str):
            parsed.append(_short_port(entry))
        else:
            _fail('validate', 'service ports must be short strings or mappings')
    local_port = urllib.parse.urlsplit(local_url).port
    if local_port not in {binding.host_port for binding in parsed}:
        _fail('validate', 'target local_url port must match a published loopback service port')
    return tuple(parsed)


def _parse_devices(service_definition):
    devices = service_definition.get('devices')
    if not isinstance(devices, list) or not devices:
        _fail('validate', 'compose devices are required to verify GPU access')
    parsed = []
    for entry in devices:
        if isinstance(entry, str):
            fields = entry.split(':')
            host = fields[0]
            target = fields[1] if len(fields) > 1 and fields[1] else host
            if len(fields) > 3:
                _fail('validate', 'compose devices contain an invalid entry')
        elif isinstance(entry, dict):
            host = entry.get('source') or entry.get('path_on_host')
            target = entry.get('target') or entry.get('path_in_container') or host
        else:
            _fail('validate', 'compose devices must be strings or mappings')
        if (not isinstance(host, str) or not host.startswith('/')
                or not isinstance(target, str) or not target.startswith('/')):
            _fail('validate', 'compose devices must use absolute host and container paths')
        parsed.append((host, target))
    return tuple(parsed)


def _parse_command(service_definition):
    command = service_definition.get('command')
    if not isinstance(command, list) or not command:
        _fail('validate', 'compose command must be a non-empty argument list')
    for argument in command:
        if not isinstance(argument, str) or not argument:
            _fail('validate', 'compose command arguments must be non-empty strings')
    return tuple(command)


def _parse_entrypoint(service_definition):
    """Return the optional entrypoint exactly as Compose declares it."""
    if 'entrypoint' not in service_definition:
        return None
    entrypoint = service_definition['entrypoint']
    if isinstance(entrypoint, str):
        arguments = [entrypoint]
    elif isinstance(entrypoint, list):
        arguments = entrypoint
    else:
        _fail('validate', 'compose entrypoint must be a string or argument list')
    if not arguments:
        _fail('validate', 'compose entrypoint must not be empty')
    for argument in arguments:
        if not isinstance(argument, str) or not argument:
            _fail('validate', 'compose entrypoint arguments must be non-empty strings')
    return tuple(arguments)


def _parse_healthcheck_test(service_definition):
    """Return the optional Compose healthcheck test in Docker's list form."""
    if 'healthcheck' not in service_definition:
        return None
    healthcheck = service_definition['healthcheck']
    if not isinstance(healthcheck, dict):
        _fail('validate', 'compose healthcheck must be a mapping')
    if 'test' not in healthcheck:
        return None
    test = healthcheck['test']
    if isinstance(test, str):
        return ('CMD-SHELL', test)
    if isinstance(test, list):
        if not test:
            _fail('validate', 'compose healthcheck test must not be empty')
        for argument in test:
            if not isinstance(argument, str) or not argument:
                _fail('validate', 'compose healthcheck arguments must be non-empty strings')
        return tuple(test)
    _fail('validate', 'compose healthcheck test must be a string or argument list')


def _parse_size(value, field):
    if isinstance(value, bool):
        _fail('validate', f'{field} must be a positive container size')
    if isinstance(value, int):
        size = value
    elif isinstance(value, str):
        match = _SIZE_RE.fullmatch(value.strip())
        if not match:
            _fail('validate', f'{field} must be a positive container size')
        size = int(match.group(1)) * _UNITS[(match.group(2) or '').lower()]
    else:
        _fail('validate', f'{field} must be a positive container size')
    if size <= 0:
        _fail('validate', f'{field} must be a positive container size')
    return size


def _parse_cpu_shares(value):
    if isinstance(value, bool):
        _fail('validate', 'cpu_shares must be a positive integer')
    if isinstance(value, int):
        shares = value
    elif isinstance(value, str) and value.isdigit():
        shares = int(value)
    else:
        _fail('validate', 'cpu_shares must be a positive integer')
    if shares <= 0:
        _fail('validate', 'cpu_shares must be a positive integer')
    return shares


def _parse_model_mount(service_definition):
    volumes = service_definition.get('volumes')
    if not isinstance(volumes, list) or not volumes:
        _fail('validate', 'compose volumes must include the read-only model mount')
    matches = []
    for entry in volumes:
        if isinstance(entry, dict):
            volume_type = entry.get('type', 'bind')
            source = entry.get('source')
            target = entry.get('target')
            read_only = entry.get('read_only') is True
        elif isinstance(entry, str):
            fields = entry.split(':')
            if len(fields) not in (2, 3):
                _fail('validate', 'compose short volumes must be SOURCE:TARGET[:MODE]')
            source, target = fields[0], fields[1]
            volume_type = 'bind'
            read_only = len(fields) == 3 and 'ro' in fields[2].split(',')
        else:
            _fail('validate', 'compose volumes must be strings or mappings')
        if target != '/models':
            continue
        matches.append((volume_type, source, target, read_only))
    if len(matches) != 1:
        _fail('validate', 'compose must contain exactly one /models volume')
    volume_type, source, target, read_only = matches[0]
    if volume_type != 'bind':
        _fail('validate', 'compose model mount must be a bind mount')
    if not isinstance(source, str) or not source.startswith('/'):
        _fail('validate', 'compose model mount source must be an absolute path')
    if not read_only:
        _fail('validate', 'compose model mount must be read-only')
    return source, target


def _parse_image(service_definition):
    image = service_definition.get('image')
    if (not isinstance(image, str) or not image or image != image.strip()
            or any(character.isspace() for character in image)
            or '${' in image or '}' in image
            or not _IMAGE_RE.fullmatch(image)):
        _fail('validate', 'compose image must be a literal local image reference')
    return image


def _project_bundle(bundle):
    """Validate bundle fields the deploy path needs and return a projection."""
    if not isinstance(bundle, dict):
        _fail('validate', 'bundle must be a mapping')
    required = {'schema_version', 'machine', 'recipe', 'compose', 'target'}
    keys = set(bundle)
    if keys != required:
        missing = sorted(required - keys)
        extra = sorted(keys - required)
        _fail('validate', 'bundle fields are invalid; '
                          f'missing={missing} unsupported={extra}')
    if type(bundle['schema_version']) is not int or bundle['schema_version'] != 1:
        _fail('validate', 'bundle schema_version must be the integer 1')
    machine = _check_name(bundle['machine'], 'machine')
    recipe = _check_name(bundle['recipe'], 'recipe')
    target = _check_target(bundle['target'])
    compose = bundle['compose']
    if not isinstance(compose, dict):
        _fail('validate', 'compose must be a mapping')
    if 'name' in compose:
        _fail('validate', 'compose must not carry a top-level name')
    if 'x-inkling-runtime' in compose:
        _fail('validate', 'x-inkling-runtime is a service extension and must '
                          'not appear at the top level')
    if 'labels' in compose or 'networks' in compose:
        _fail('validate', 'compose must not define top-level labels or networks; Coolify owns routing')
    services = compose.get('services')
    if not isinstance(services, dict) or len(services) != 1:
        _fail('validate', 'compose must contain exactly one service')
    service_name = next(iter(services))
    if service_name != target['service_name']:
        _fail('validate', 'compose service_name does not match target.service_name')
    if not isinstance(services[service_name], dict):
        _fail('validate', 'compose service must be a mapping')
    service_definition = services[service_name]
    if 'build' in service_definition:
        _fail('validate', 'compose service must not contain a build block')
    if 'labels' in service_definition or 'networks' in service_definition:
        _fail('validate', 'compose service must not define labels or networks; Coolify owns routing')
    image_tag = _parse_image(service_definition)
    if service_definition.get('pull_policy') != 'never':
        _fail('validate', 'compose pull_policy must be "never"')
    environment = _environment_mapping(service_definition)
    runtime = _shared_runtime(service_definition)
    if runtime is None:
        total, workers = _legacy_context_values(environment)
        n_ctx = total if environment.get('KV_UNIFIED') == '1' else total // workers
    else:
        # Shared-paged packs have no TOTAL_CONTEXT pool to divide.  Their
        # per-slot logical caps live in ``runtime.slot_limits``.
        total = workers = n_ctx = None
    ports = _parse_ports(service_definition, target['local_url'])
    devices = _parse_devices(service_definition)
    command = _parse_command(service_definition)
    entrypoint = _parse_entrypoint(service_definition)
    healthcheck_test = _parse_healthcheck_test(service_definition)
    memory = _parse_size(service_definition.get('mem_limit'), 'mem_limit')
    memory_swap = _parse_size(service_definition.get('memswap_limit'), 'memswap_limit')
    if memory_swap < memory:
        _fail('validate', 'memswap_limit must be at least mem_limit')
    cpu_shares = _parse_cpu_shares(service_definition.get('cpu_shares'))
    model_source, model_target = _parse_model_mount(service_definition)
    return ExpectedBundle(
        schema_version=bundle['schema_version'],
        machine=machine,
        recipe=recipe,
        compose=compose,
        service_uuid=target['service_uuid'],
        service_name=service_name,
        container_name=target['container_name'],
        domain=target['domain'],
        local_url=target['local_url'],
        api_url=target['api_url'],
        image_tag=image_tag,
        image_id=target['image_id'],
        literal_environment={
            key: value for key, value in environment.items() if key != 'API_KEY'
        },
        total_context=total,
        parallel=workers,
        n_ctx=n_ctx,
        command=command,
        memory=memory,
        memory_swap=memory_swap,
        cpu_shares=cpu_shares,
        devices=devices,
        model_source=model_source,
        model_target=model_target,
        ports=ports,
        runtime=runtime,
        entrypoint=entrypoint,
        healthcheck_test=healthcheck_test,
    )


def validate_bundle_shape(bundle):
    """Validate extra deploy-required invariants and return an ExpectedBundle.

    ``deployment_recipe.validate_bundle`` remains the shared contract; this
    narrower projection adds the runtime fields this helper must verify.
    """
    return _project_bundle(bundle)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect so bearer credentials are never forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _fail('api', 'redirect refused; authorization headers are never forwarded')


def _default_opener():
    # Ignore proxy environment variables for the host-local API, and reject all
    # redirects before urllib can re-send the Authorization header.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirectHandler())


class HttpClient:
    """Small JSON-over-HTTP transport with sanitized errors and no redirects."""

    def __init__(self, timeout=REQUEST_TIMEOUT, opener=None):
        self.timeout = float(timeout)
        self._opener = opener if opener is not None else _default_opener()

    @staticmethod
    def _label(url):
        return urllib.parse.urlsplit(url).path or '/'

    def request_json(self, method, url, *, token=None, payload=None,
                     stage='api', classify_errors=None):
        data = None
        headers = {
            'Accept': 'application/json',
            'User-Agent': 'strata-coolify-deploy/1.0',
        }
        if token is not None:
            headers['Authorization'] = 'Bearer ' + token
        if payload is not None:
            data = json.dumps(payload).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(
            url, data=data, method=method, headers=headers)
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                status = getattr(response, 'status', None)
                if status is None:
                    status = response.getcode()
                if not 200 <= status < 300:
                    _fail(stage, f'HTTP {status} from {self._label(url)}')
                body = response.read(MAX_API_BODY + 1)
        except DeployError:
            raise
        except urllib.error.HTTPError as exc:
            # Read a bounded body only when the caller supplied an exact
            # (status, message) classification.  Never retain or print it.
            code = self._classified_code(exc, classify_errors)
            try:
                exc.close()
            except Exception:
                pass
            _fail(stage, f'HTTP {exc.code} from {self._label(url)}', code)
        except urllib.error.URLError:
            _fail(stage, f'network error contacting {self._label(url)}')
        except (TimeoutError, OSError):
            _fail(stage, f'network error contacting {self._label(url)}')
        if len(body) > MAX_API_BODY:
            _fail(stage, 'API response is too large')
        if not body:
            return None
        try:
            return json.loads(body.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            _fail(stage, 'API response is not valid JSON')

    @staticmethod
    def _classified_code(exc, classify_errors):
        if not classify_errors:
            return None
        try:
            body = exc.read(MAX_ERROR_BODY + 1)
        except Exception:
            return None
        if not body or len(body) > MAX_ERROR_BODY:
            return None
        try:
            document = json.loads(body.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(document, dict):
            return None
        message = document.get('message')
        if not isinstance(message, str):
            return None
        return classify_errors.get((exc.code, message))


class DockerClient:
    """Read-only ``docker inspect`` seam used by the deploy path."""

    def inspect(self, reference):
        try:
            result = subprocess.run(
                ['docker', 'inspect', reference], capture_output=True,
                text=True, timeout=DOCKER_TIMEOUT)
        except subprocess.TimeoutExpired:
            _fail('docker', 'docker inspect timed out')
        except OSError:
            _fail('docker', 'docker CLI is unavailable')
        if result.returncode != 0:
            return None
        try:
            documents = json.loads(result.stdout)
        except (TypeError, ValueError):
            _fail('docker', 'docker inspect returned invalid JSON')
        if (not isinstance(documents, list) or not documents
                or not isinstance(documents[0], dict)):
            _fail('docker', 'docker inspect returned an unexpected document')
        return documents[0]


class Deployer:
    """Deploy one projected bundle to one existing Coolify service."""

    def __init__(self, http=None, docker=None, env=None, hostname=None,
                 now=None, sleep=None):
        self.http = http if http is not None else HttpClient()
        self.docker = docker if docker is not None else DockerClient()
        self.env = os.environ if env is None else env
        self.hostname = hostname if hostname is not None else socket.gethostname
        self.now = now if now is not None else time.monotonic
        self.sleep = sleep if sleep is not None else time.sleep

    @staticmethod
    def _say(text):
        print(text, flush=True)

    def _validate(self, bundle, validator):
        validator = validator if validator is not None else load_validator()
        try:
            validated = validator(bundle)
        except DeployError:
            raise
        except ValueError:
            # The shared contract is authoritative.  Re-run the local
            # projection only to produce a safe, field-level diagnostic.
            try:
                validate_bundle_shape(bundle)
            except DeployError as shape_error:
                raise shape_error from None
            _fail('validate', 'bundle rejected by deployment_recipe.validate_bundle')
        except Exception as exc:
            _fail('validate', 'deployment_recipe validator failed '
                              f'({type(exc).__name__})')
        if not isinstance(validated, dict):
            _fail('validate', 'deployment_recipe.validate_bundle must return a mapping')
        return validate_bundle_shape(validated)

    def _require_secret(self, name):
        value = self.env.get(name)
        if not isinstance(value, str) or not value.strip():
            _fail('credentials', f'{name} is required in the environment')
        value = value.strip()
        if any(ord(character) < 32 or ord(character) == 127 for character in value):
            _fail('credentials', f'{name} contains unsafe control characters')
        return value

    def _check_host(self, expected):
        try:
            actual = self.hostname()
        except Exception as exc:
            _fail('host', f'cannot determine host hostname ({type(exc).__name__})')
        if not isinstance(actual, str) or not actual.strip():
            _fail('host', 'host hostname is unavailable')
        if actual.strip().casefold() != expected.machine.casefold():
            _fail('host', 'host hostname does not match bundle.machine')
        self._say(f'host    : {actual.strip()} (matches bundle.machine)')

    def _service_url(self, expected):
        return expected.api_url + '/services/' + urllib.parse.quote(
            expected.service_uuid, safe='')

    @staticmethod
    def _slots_url(expected):
        return expected.local_url.rstrip('/') + '/slots'

    @staticmethod
    def _runtime_url(expected):
        return expected.local_url.rstrip('/') + '/runtime'

    @staticmethod
    def _props_url(expected):
        return expected.local_url.rstrip('/') + '/props'

    def _api_json(self, method, url, token, payload, stage,
                  classify_errors=None):
        try:
            return self.http.request_json(
                method, url, token=token, payload=payload, stage=stage,
                classify_errors=classify_errors)
        except DeployError:
            raise
        except Exception as exc:
            _fail(stage, f'API request failed ({type(exc).__name__})')

    def _inspect_image(self, expected):
        try:
            image = self.docker.inspect(expected.image_tag)
        except DeployError as exc:
            _fail('preflight', exc.message)
        except Exception as exc:
            _fail('preflight', f'image inspect failed ({type(exc).__name__})')
        if not isinstance(image, dict):
            _fail('preflight', f'local image tag {expected.image_tag!r} is missing')
        if image.get('Id') != expected.image_id:
            _fail('preflight', 'local image tag ID does not match target.image_id')
        return image

    def _inspect_container(self, expected, stage, required):
        try:
            current = self.docker.inspect(expected.container_name)
        except DeployError as exc:
            _fail(stage, exc.message)
        except Exception as exc:
            _fail(stage, f'container inspect failed ({type(exc).__name__})')
        if current is None:
            if required:
                _fail(stage, 'target container is absent; this helper updates '
                             'only an existing resource')
            return None
        if not isinstance(current, dict):
            _fail(stage, 'target container inspect result is malformed')
        if not isinstance(current.get('Id'), str) or not current['Id']:
            _fail(stage, 'target container ID is unavailable')
        return current

    @staticmethod
    def _container_state(current, stage):
        state = current.get('State')
        if not isinstance(state, dict):
            _fail(stage, 'container state is unavailable')
        running = state.get('Running')
        if type(running) is not bool:
            _fail(stage, 'container running state is unavailable')
        return state, running

    def _check_existing_container(self, current, expected):
        if current.get('Name') != '/' + expected.container_name:
            _fail('preflight', 'target container ownership does not match '
                               'target.container_name')
        _state, running = self._container_state(current, 'preflight')
        return running

    def _service_metadata(self, expected, token, stage, require_fqdn):
        data = self._api_json('GET', self._service_url(expected), token, None,
                              stage)
        if not isinstance(data, dict):
            _fail(stage, 'Coolify service response is not an object')
        if data.get('uuid') != expected.service_uuid:
            _fail(stage, 'Coolify service UUID does not match target.service_uuid')
        applications = data.get('applications')
        if not isinstance(applications, list):
            _fail(stage, 'Coolify service response does not list applications')
        matches = [
            application for application in applications
            if isinstance(application, dict)
            and application.get('name') == expected.service_name
        ]
        if not matches:
            _fail(stage, 'target service_name is absent from the Coolify applications')
        if require_fqdn:
            if any(application.get('fqdn') != expected.domain
                   for application in matches):
                # The POST values are not echoed: only the route mismatch is
                # reported, because the response can contain other metadata.
                _fail(stage, 'Coolify route fqdn does not match target.domain')
            self._say(f'route   : application {expected.service_name} fqdn '
                      'matches target.domain')
        else:
            self._say(f'service : {expected.service_uuid} verified; '
                      f'application {expected.service_name} present')
        return data

    def _read_slots(self, expected, api_key, stage, require_processing=False):
        url = self._slots_url(expected)
        try:
            data = self.http.request_json(
                'GET', url, token=api_key, payload=None, stage=stage)
        except DeployError as exc:
            _fail(stage, f'could not read /slots: {exc.message}')
        except Exception as exc:
            _fail(stage, f'could not read /slots ({type(exc).__name__})')
        if not isinstance(data, list):
            _fail(stage, '/slots response is not a slot list')
        for slot in data:
            if not isinstance(slot, dict):
                _fail(stage, '/slots response contains a malformed slot')
            slot_id = slot.get('id')
            if type(slot_id) is not int or slot_id < 0:
                _fail(stage, '/slots response is missing a valid id')
            n_ctx_value = slot.get('n_ctx')
            if type(n_ctx_value) is not int or n_ctx_value <= 0:
                _fail(stage, '/slots response is missing a valid n_ctx')
            if require_processing and type(slot.get('is_processing')) is not bool:
                _fail(stage, '/slots response is missing is_processing')
        return data

    def _read_policy_document(self, expected, api_key, stage, endpoint):
        url = expected.local_url.rstrip('/') + endpoint
        try:
            data = self.http.request_json(
                'GET', url, token=api_key, payload=None, stage=stage)
        except DeployError as exc:
            _fail(stage, f'could not read {endpoint}: {exc.message}')
        except Exception as exc:
            _fail(stage, f'could not read {endpoint} ({type(exc).__name__})')
        if not isinstance(data, dict):
            _fail(stage, f'{endpoint} response is not an object')
        return data

    def _check_endpoint(self, expected, data, allow_endpoint_change):
        """Keep the declared Coolify origin stable across upgrades.

        Coolify stores the origin it routes the service at.  It is part of the
        client contract, so a populated fqdn must already equal the bundle's
        origin.  An empty fqdn may be initialized; malformed or multi-domain
        values always fail.  Only an explicit CLI opt-in may rewrite a
        populated, valid but different origin.
        """
        applications = data.get('applications')
        # _service_metadata has already checked this shape and the name.
        matches = [
            application for application in applications
            if isinstance(application, dict)
            and application.get('name') == expected.service_name
        ]
        values = [application.get('fqdn') for application in matches]
        for fqdn in values:
            if fqdn is None or fqdn == '':
                continue
            if (not isinstance(fqdn, str) or fqdn != fqdn.strip()
                    or any(ord(character) < 32 for character in fqdn)):
                _fail('preflight', 'Coolify service fqdn is malformed; '
                                   'refusing endpoint change')
            try:
                _validate_domain(fqdn)
            except DeployError:
                _fail('preflight', 'Coolify service fqdn is malformed; '
                                   'refusing endpoint change')

        populated = [fqdn for fqdn in values if fqdn not in (None, '')]
        if not populated:
            self._say('endpoint: empty fqdn will be initialized to the '
                      'declared origin')
            return
        if all(fqdn == expected.domain for fqdn in populated):
            self._say('endpoint: fqdn matches target.domain')
            return
        if not allow_endpoint_change:
            _fail('preflight', 'Coolify service fqdn differs from '
                               'target.domain; refusing to change the endpoint '
                               '(use --allow-endpoint-change for an intentional '
                               'repair)')
        self._say('endpoint: WARNING current fqdn differs; '
                  '--allow-endpoint-change will set ' + expected.domain)

    def _preflight(self, expected, token, api_key, allow_endpoint_change):
        self._inspect_image(expected)
        self._say(f'image   : {expected.image_id} (local tag matches)')

        current = self._inspect_container(expected, 'preflight', required=True)
        running = self._check_existing_container(current, expected)
        self._say(f'container: {current["Id"]} '
                  f'{"running" if running else "stopped"}')

        service = self._service_metadata(
            expected, token, 'preflight', require_fqdn=False)
        self._check_endpoint(expected, service, allow_endpoint_change)

        envs = self._api_json('GET', self._service_url(expected) + '/envs',
                              token, None, 'preflight')
        if not isinstance(envs, list):
            _fail('preflight', 'Coolify /envs response is not a key list')
        env_keys = {
            entry.get('key') for entry in envs
            if isinstance(entry, dict) and isinstance(entry.get('key'), str)
        }
        self._say(f'envs    : {len(env_keys)} existing keys checked '
                  f'(values not printed)')

        if running:
            slots = self._read_slots(
                expected, api_key, 'preflight', require_processing=True)
            if not slots:
                _fail('preflight', '/slots did not report any slots; refusing to continue')
            if any(slot.get('is_processing') for slot in slots):
                _fail('preflight', 'inference slots are busy; refusing to restart '
                                   'or start the target')
            self._say(f'slots   : {len(slots)} idle before deploy')
        else:
            self._say('slots   : not checked (target is confirmed stopped)')
        return current, running, env_keys

    def _reassert_api_key(self, expected, token, api_key, env_keys):
        method = 'PATCH' if 'API_KEY' in env_keys else 'POST'
        self._api_json(
            method, self._service_url(expected) + '/envs', token,
            {'key': 'API_KEY', 'value': api_key, 'is_literal': True}, 'envs')
        self._say(f'env     : API_KEY re-asserted via {method} /envs '
                  f'(literal; value not printed)')

    def _sync_envs(self, expected, token, env_keys):
        """Make Coolify's stored environment match the bundle's literal values.

        Opt-in (``--sync-envs``): declared keys are overwritten with the
        projected literal, and stored keys the bundle no longer declares are
        deleted.  ``API_KEY`` and Coolify's own injections are never touched.
        Values are write-only in the API, so a declared key cannot be compared;
        it is re-asserted instead of guessed.
        """
        url = self._service_url(expected) + '/envs'
        declared = dict(expected.literal_environment)
        declared.pop('API_KEY', None)
        listed = self._api_json('GET', url, token, None, 'envs')
        if not isinstance(listed, list):
            _fail('envs', 'Coolify /envs response is not a list')
        entries = {}
        for entry in listed:
            if not isinstance(entry, dict) or not isinstance(entry.get('key'), str):
                _fail('envs', 'Coolify /envs response contains a malformed entry')
            entries[entry['key']] = entry
        written = 0
        for key, value in sorted(declared.items()):
            method = 'PATCH' if key in entries else 'POST'
            self._api_json(method, url, token,
                           {'key': key, 'value': value, 'is_literal': True},
                           'envs')
            written += 1
        stale = sorted(
            key for key in entries
            if key not in declared and key != 'API_KEY'
            and not key.startswith(('COOLIFY_', 'SERVICE_NAME_')))
        for key in stale:
            uuid = entries[key].get('uuid')
            if not isinstance(uuid, str) or not uuid:
                _fail('envs', f'cannot prune {key}: the entry has no uuid')
            self._api_json(
                'DELETE', url + '/' + urllib.parse.quote(uuid, safe=''),
                token, None, 'envs')
        self._say(f'envs    : synchronized {written} declared key(s); '
                  f'pruned {len(stale)} stale key(s)'
                  + (f' ({", ".join(stale)})' if stale else ''))

    def _patch_service(self, expected, token):
        raw = yaml.safe_dump(expected.compose, sort_keys=False)
        payload = {
            'docker_compose_raw': base64.b64encode(raw.encode('utf-8')).decode('ascii'),
            'instant_deploy': False,
            'urls': [{'name': expected.service_name, 'url': expected.domain}],
        }
        self._api_json('PATCH', self._service_url(expected), token, payload,
                       'compose')
        self._say('compose : PATCH applied with the projected Compose '
                  '(instant_deploy=false)')

    def _start(self, expected, token, running, old_id):
        action = 'restart' if running else 'start'
        classify_errors = None
        if not running:
            classify_errors = {
                (400, _ALREADY_RUNNING_MESSAGE): 'service_already_running',
            }
        try:
            self._api_json(
                'POST', self._service_url(expected) + '/' + action,
                token, {}, action, classify_errors=classify_errors)
        except DeployError as exc:
            if exc.code != 'service_already_running':
                raise
            self._restart_after_already_running(expected, token, action, old_id)
            return
        self._say(f'action  : POST /{action}')

    def _restart_after_already_running(self, expected, token, stage, old_id):
        """Recover only the observed stale-status case: Docker says stopped.

        Coolify's start guard reads its stored aggregate service status, not
        Docker.  A target stopped outside Coolify can therefore be refused as
        "already running".  Re-inspect immediately so a target that really
        started, changed owner, or was replaced is refused instead of
        restarted.
        """
        current = self._inspect_container(expected, stage, required=True)
        if current.get('Name') != '/' + expected.container_name:
            _fail(stage, 'target container ownership does not match '
                         'target.container_name')
        if current.get('Id') != old_id:
            _fail(stage, 'target container changed while the start was '
                         'refused; refusing to restart')
        _state, now_running = self._container_state(current, stage)
        if now_running:
            _fail(stage, 'Coolify reported the service already running but '
                         'the target container is running; refusing to restart')
        self._api_json(
            'POST', self._service_url(expected) + '/restart',
            token, {}, stage)
        self._say(f'action  : POST /{stage} refused as already running; '
                  'POST /restart for the stopped target')

    def _wait(self, expected, old, timeout):
        deadline = self.now() + timeout
        old_id = old['Id']
        self._say('container: waiting for a replaced container to become healthy')
        while True:
            remaining = deadline - self.now()
            if remaining <= 0:
                _fail('wait', f'timed out after {timeout:g}s waiting for a '
                             'replaced container')
            current = self._inspect_container(expected, 'wait', required=False)
            if current is not None:
                current_id = current.get('Id')
                if not isinstance(current_id, str) or not current_id:
                    _fail('wait', 'replacement container ID is unavailable')
                if current_id != old_id:
                    if current.get('Image') != expected.image_id:
                        _fail('wait', 'replacement container uses an unexpected image')
                    state, running = self._container_state(current, 'wait')
                    if not running:
                        status = state.get('Status')
                        if status in ('exited', 'dead'):
                            _fail('wait', 'replacement container is not running')
                        # A just-created container may briefly report
                        # Running=false before Docker starts it.
                    else:
                        health = (state.get('Health') or {}).get('Status')
                        if health == 'healthy':
                            self._say(f'container: {old_id} -> {current_id} '
                                      'running, healthy')
                            return current
                        if health == 'unhealthy':
                            _fail('wait', 'replacement container is unhealthy')
            pause = min(POLL_INTERVAL, max(0.0, remaining))
            if pause <= 0:
                _fail('wait', f'timed out after {timeout:g}s waiting for a '
                             'replaced container')
            self.sleep(pause)

    @staticmethod
    def _parse_runtime_env(entries):
        if not isinstance(entries, list):
            _fail('verify', 'runtime Config.Env is not a list')
        environment = {}
        for entry in entries:
            if not isinstance(entry, str) or '=' not in entry:
                _fail('verify', 'runtime Config.Env contains a malformed entry')
            key, value = entry.split('=', 1)
            if not key:
                _fail('verify', 'runtime Config.Env contains an empty key')
            if key in environment:
                _fail('verify', f'runtime Config.Env duplicates {key}')
            environment[key] = value
        return environment

    def _verify_runtime(self, expected, current, api_key):
        state, running = self._container_state(current, 'verify')
        if not running:
            _fail('verify', 'runtime container is not running')
        health = (state.get('Health') or {}).get('Status')
        if health != 'healthy':
            _fail('verify', 'runtime container is not healthy')
        if current.get('Image') != expected.image_id:
            _fail('verify', 'runtime image ID does not match target.image_id')
        config = current.get('Config')
        if not isinstance(config, dict):
            _fail('verify', 'runtime Config is unavailable')
        if config.get('Image') != expected.image_tag:
            _fail('verify', 'runtime image tag does not match the bundle image')
        if expected.entrypoint is not None:
            if config.get('Entrypoint') != list(expected.entrypoint):
                _fail('verify', 'runtime entrypoint does not match compose')
        if expected.healthcheck_test is not None:
            healthcheck = config.get('Healthcheck')
            if (not isinstance(healthcheck, dict)
                    or healthcheck.get('Test') != list(expected.healthcheck_test)):
                _fail('verify', 'runtime healthcheck does not match compose')

        environment = self._parse_runtime_env(config.get('Env'))
        for key, value in expected.literal_environment.items():
            if environment.get(key) != value:
                _fail('verify', f'runtime environment {key} differs from compose')
        actual_key = environment.get('API_KEY')
        try:
            key_matches = (isinstance(actual_key, str)
                           and hmac.compare_digest(actual_key, api_key))
        except TypeError:
            key_matches = False
        if not key_matches:
            _fail('verify', 'runtime API_KEY does not match the provided secret')

        host_config = current.get('HostConfig')
        if not isinstance(host_config, dict):
            _fail('verify', 'runtime HostConfig is unavailable')
        for field, expected_value, label in (
            ('Memory', expected.memory, 'memory'),
            ('MemorySwap', expected.memory_swap, 'memory+swap'),
            ('CpuShares', expected.cpu_shares, 'CPU shares'),
        ):
            if host_config.get(field) != expected_value:
                _fail('verify', f'runtime {label} does not match compose')

        devices = host_config.get('Devices')
        if not isinstance(devices, list):
            _fail('verify', 'runtime devices are unavailable')
        actual_devices = set()
        for device in devices:
            if not isinstance(device, dict):
                _fail('verify', 'runtime devices contain a malformed entry')
            host = device.get('PathOnHost')
            target = device.get('PathInContainer') or host
            actual_devices.add((host, target))
        if actual_devices != set(expected.devices):
            _fail('verify', 'runtime devices do not match compose')

        mounts = current.get('Mounts')
        if not isinstance(mounts, list):
            _fail('verify', 'runtime mounts are unavailable')
        model_mounts = [
            mount for mount in mounts
            if isinstance(mount, dict) and mount.get('Destination') == expected.model_target
        ]
        if len(model_mounts) != 1:
            _fail('verify', 'runtime model mount is missing or duplicated')
        mount = model_mounts[0]
        if (mount.get('Type') != 'bind' or mount.get('Source') != expected.model_source
                or mount.get('RW') is not False):
            _fail('verify', 'runtime model mount is not the expected read-only bind')

        if config.get('Cmd') != list(expected.command):
            _fail('verify', 'runtime command does not match compose')

        bindings = host_config.get('PortBindings')
        if not isinstance(bindings, dict):
            _fail('verify', 'runtime published ports are unavailable')
        actual_ports = set()
        for container_port, entries in bindings.items():
            if entries is None:
                continue
            if not isinstance(entries, list):
                _fail('verify', 'runtime published ports are malformed')
            for entry in entries:
                if not isinstance(entry, dict):
                    _fail('verify', 'runtime published ports are malformed')
                actual_ports.add((
                    str(container_port),
                    str(entry.get('HostIp') or ''),
                    str(entry.get('HostPort') or ''),
                ))
        expected_ports = {
            (f'{binding.container_port}/{binding.protocol}',
             binding.host_ip, str(binding.host_port))
            for binding in expected.ports
        }
        if actual_ports != expected_ports:
            _fail('verify', 'runtime published ports do not match the loopback compose ports')
        self._say('runtime : image, environment, resources, devices, mount, '
                  'command and loopback ports verified')

    def _verify_shared_policy(self, expected, api_key):
        """Verify the adapter's declared shared-paged policy, not capacity."""
        runtime = expected.runtime
        data = self._read_policy_document(expected, api_key, 'verify', '/runtime')
        if data.get('loaded') is not True:
            _fail('verify', 'runtime reports the model is not loaded')
        keys = set(data)
        if keys != _RUNTIME_FIELDS:
            missing = sorted(_RUNTIME_FIELDS - keys)
            extra = sorted(keys - _RUNTIME_FIELDS)
            _fail('verify', '/runtime fields are unexpected; '
                            f'missing={missing} unsupported={extra}')
        if type(data['schema_version']) is not int or data['schema_version'] != 1:
            _fail('verify', '/runtime schema_version is not the integer 1')
        for field, expected_value in (
            ('engine', runtime.engine),
            ('context_mode', runtime.context_mode),
            ('max_context', runtime.max_context),
            ('parallel', runtime.parallel),
            ('kv_token_budget', runtime.kv_token_budget),
            ('short_context', runtime.short_context),
            ('long_slot', runtime.long_slot),
        ):
            actual = data[field]
            if (type(actual) is not int and field not in (
                    'engine', 'context_mode')) or actual != expected_value:
                _fail('verify', f'/runtime {field} does not match the '
                                'shared-paged policy')
        if data['slot_limits'] != list(runtime.slot_limits):
            _fail('verify', '/runtime slot_limits do not match the keyed '
                            'heterogeneous slots')
        if data['strict_device'] is not True:
            _fail('verify', '/runtime strict_device is not true')
        if data['preallocated'] is not True:
            _fail('verify', '/runtime preallocated is not true')
        if data['native_patch'] != runtime.native_patch:
            _fail('verify', '/runtime native_patch marker does not match')

        props = self._read_policy_document(expected, api_key, 'verify', '/props')
        settings = props.get('default_generation_settings')
        if (not isinstance(settings, dict)
                or type(settings.get('n_ctx')) is not int
                or settings['n_ctx'] != runtime.max_context):
            _fail('verify', '/props default_generation_settings.n_ctx does not '
                            'match MAX_CONTEXT')
        total_slots = props.get('total_slots')
        if type(total_slots) is not int or total_slots != runtime.parallel:
            _fail('verify', '/props total_slots does not match PARALLEL')
        if props.get('model_alias') != runtime.model_alias:
            _fail('verify', '/props model_alias does not match the literal '
                            'MODEL_ALIAS')
        self._say(f'runtime : shared-paged policy verified; /props reports '
                  f'n_ctx={runtime.max_context}, total_slots={runtime.parallel}, '
                  'and the literal MODEL_ALIAS')

    def _verify_slots(self, expected, slots):
        if expected.runtime is not None:
            runtime = expected.runtime
            if len(slots) != runtime.parallel:
                _fail('verify', f'/slots count is {len(slots)}; expected '
                                f'{runtime.parallel}')
            limits = runtime.slot_limits
            seen = set()
            for slot in slots:
                slot_id = slot['id']
                if slot_id in seen:
                    _fail('verify', '/slots contains duplicate slot ids')
                seen.add(slot_id)
                if slot_id >= len(limits):
                    _fail('verify', '/slots contains a slot id outside the '
                                    'declared shared-paged limits')
                if slot['n_ctx'] != limits[slot_id]:
                    _fail('verify', f'/slots n_ctx for slot {slot_id} does not '
                                    'match the shared-paged slot limits')
            if seen != set(range(len(limits))):
                _fail('verify', '/slots ids do not match the keyed '
                                'shared-paged slots')
            self._say(f'slots   : {len(slots)} keyed n_ctx='
                      f'{[limits[slot_id] for slot_id in sorted(seen)]}')
            return
        if len(slots) != expected.parallel:
            _fail('verify', f'/slots count is {len(slots)}; expected {expected.parallel}')
        for slot in slots:
            try:
                actual = int(slot.get('n_ctx'))
            except (TypeError, ValueError):
                _fail('verify', '/slots n_ctx is missing or invalid')
            if actual != expected.n_ctx:
                _fail('verify', f'/slots n_ctx does not match TOTAL_CONTEXT/PARALLEL '
                               f'({expected.n_ctx})')
        self._say(f'slots   : {len(slots)} x n_ctx={expected.n_ctx}')

    def _dry_run(self, expected):
        self._inspect_image(expected)
        self._say(f'image   : {expected.image_id} (local tag matches)')
        current = self._inspect_container(expected, 'preflight', required=True)
        running = self._check_existing_container(current, expected)
        self._say(f'container: {current["Id"]} '
                  f'{"running" if running else "stopped"}')
        if expected.runtime is not None:
            self._say('runtime : shared-paged descriptor validated; runtime '
                      'endpoint and slots are not checked')
        self._say('slots   : not checked (dry run; requires API_KEY and makes '
                  'no network calls)')
        self._say('deploy  : not attempted')
        self._say('readiness: incomplete (Coolify service, slots, and runtime '
                  'were not checked)')
        return {
            'status': 'dry-run',
            'container_id': current['Id'],
            'slots': None,
            'n_ctx': None,
        }

    def run(self, bundle, *, dry_run=False, timeout=DEFAULT_TIMEOUT,
            validator=None, allow_endpoint_change=False, sync_envs=False):
        timeout = validate_timeout(timeout)
        expected = self._validate(bundle, validator)
        self._say(f'bundle  : schema {expected.schema_version} recipe '
                  f'{expected.recipe} (validated)')
        self._check_host(expected)
        if dry_run:
            return self._dry_run(expected)

        token = self._require_secret('COOLIFY_TOKEN')
        api_key = self._require_secret('API_KEY')
        old, running, env_keys = self._preflight(
            expected, token, api_key, allow_endpoint_change)
        self._reassert_api_key(expected, token, api_key, env_keys)
        if sync_envs:
            self._sync_envs(expected, token, env_keys)
        self._patch_service(expected, token)
        self._start(expected, token, running, old['Id'])
        current = self._wait(expected, old, timeout)
        self._verify_runtime(expected, current, api_key)
        if expected.runtime is not None:
            self._verify_shared_policy(expected, api_key)
        slots = self._read_slots(expected, api_key, 'verify')
        self._verify_slots(expected, slots)
        self._service_metadata(expected, token, 'verify', require_fqdn=True)
        self._say('deploy  : OK')
        return {
            'status': 'deployed',
            'container_id': current['Id'],
            'old_container_id': old['Id'],
            'slots': len(slots),
            'n_ctx': (expected.runtime.max_context
                      if expected.runtime is not None else expected.n_ctx),
        }


def _read_bundle(path):
    try:
        text = Path(path).read_text(encoding='utf-8')
    except OSError:
        _fail('bundle', 'bundle file cannot be read')
    try:
        bundle = json.loads(text)
    except (TypeError, ValueError, UnicodeDecodeError):
        _fail('bundle', 'bundle file is not valid JSON')
    if not isinstance(bundle, dict):
        _fail('validate', 'bundle must be a JSON object')
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Apply a projected Coolify bundle to one existing service.')
    parser.add_argument('bundle', help='projected JSON bundle path')
    parser.add_argument('--dry-run', action='store_true',
                        help='validate and inspect locally; no network or mutation')
    parser.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT,
                        help='bounded wait for replacement readiness (seconds)')
    parser.add_argument(
        '--sync-envs', action='store_true',
        help='overwrite the service\'s declared environment with the bundle '
             'and delete stored keys the bundle no longer declares '
             '(API_KEY and Coolify injections are kept)')
    parser.add_argument(
        '--allow-endpoint-change', action='store_true',
        help='explicitly allow rewriting a populated, valid Coolify fqdn '
             'that differs from target.domain (otherwise refuse before any '
             'mutation)')
    args = parser.parse_args(argv)
    try:
        timeout = validate_timeout(args.timeout)
        bundle = _read_bundle(args.bundle)
        validator = load_validator()
        deployer = Deployer()
        deployer.run(bundle, dry_run=args.dry_run, timeout=timeout,
                     validator=validator,
                     allow_endpoint_change=args.allow_endpoint_change,
                     sync_envs=args.sync_envs)
    except DeployError as exc:
        print(f'deploy  : FAILED at {exc.stage}: {exc.message}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('deploy  : FAILED at interrupt: interrupted', file=sys.stderr)
        return 1
    except Exception as exc:
        print(f'deploy  : FAILED at internal: unexpected {type(exc).__name__}',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
