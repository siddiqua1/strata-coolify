#!/usr/bin/env python3
"""Project canonical machine Compose recipes into offline Coolify bundles.

A machine recipe is a directory ``recipes/<machine>/<recipe>/`` containing an
ordinary local ``compose.yaml`` and, only where a real Coolify resource exists,
a non-secret ``coolify.json`` target.  Projection is deliberately narrow: it
deep-copies the local Compose document, removes only its service ``build`` block
and any top-level ``name``, attaches the target metadata, and validates the
result.  Ports, resources, environment and every other Compose field pass
through untouched.

No Docker, network, credential file or process environment is consulted.  The
only inputs are the two recipe files; the only output is the returned bundle.
"""
from __future__ import annotations

import copy
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
BUNDLE_KEYS = frozenset({'schema_version', 'machine', 'recipe', 'compose', 'target'})
TARGET_KEYS = frozenset({
    'schema_version', 'service_uuid', 'service_name', 'container_name',
    'domain', 'local_url', 'image_id', 'api_url',
})
_NAME_RE = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
_UUID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}')
_IMAGE_ID_RE = re.compile(r'sha256:[0-9a-f]{64}')
_HOST_LABEL_RE = re.compile(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?')
_SECRET_PLACEHOLDER = '${API_KEY:?set API_KEY}'
_CANONICAL_INT_RE = re.compile(r'0|[1-9][0-9]*')

# Optional Compose service extension for a bounded shared-paged Strata
# runtime.  It stays inside the existing bundle schema; projections copy it
# literally, and Coolify/Compose ignore unknown ``x-`` metadata.
SHARED_CONTEXT_EXTENSION = 'x-inkling-runtime'
SHARED_CONTEXT_ENGINE = 'strata-inkling'
SHARED_CONTEXT_MODE = 'shared-paged'
SHARED_NATIVE_PATCH = 'bounded-kv-v1'
_SHARED_DESCRIPTOR_KEYS = frozenset({'engine', 'context_mode'})
_SHARED_POLICY_KEYS = (
    'MAX_CONTEXT',
    'PARALLEL',
    'STRATA_KV_TOKEN_BUDGET',
    'STRATA_KV_SHORT_CONTEXT',
    'STRATA_KV_LONG_SLOT',
    'STRATA_KV_STRICT_DEVICE',
    'STRATA_KV_PREALLOCATE',
    'MODEL_ALIAS',
)
_SHARED_PAGE_TOKENS = 64
# Native policy bounds: at most 64 batch slots, and per-slot context, short
# window and token budget are int32 quantities.
_MAX_PARALLEL = 64
_INT_MAX = (1 << 31) - 1


def _check_name(value, label):
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise ValueError(
            f'{label} must be a safe lowercase name (letters, digits, "_" and '
            f'"-"), got {value!r}')
    return value


def _check_uuid(value):
    if not isinstance(value, str) or not _UUID_RE.fullmatch(value):
        raise ValueError(
            'target service_uuid must be a non-empty safe identifier, got '
            f'{value!r}')
    return value


def _check_container_name(value, service_name, service_uuid):
    expected = f'{service_name}-{service_uuid}'
    if not isinstance(value, str) or value != expected:
        raise ValueError(
            'target container_name must belong to the service UUID '
            f'({expected!r}), got {value!r}')
    return value


def _url_parts(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f'target {field} must be a non-empty URL')
    if value != value.strip() or any(character.isspace() for character in value):
        raise ValueError(f'target {field} must not contain whitespace')
    if '\\' in value or any(ord(character) < 32 for character in value):
        raise ValueError(f'target {field} contains unsafe characters')
    # Strict origins and API bases never have a query or fragment, not even
    # the empty literal delimiters.  Do not echo the supplied URL.
    if '?' in value or '#' in value:
        raise ValueError(f'target {field} must not contain a query or fragment')
    parsed = None
    try:
        candidate = urlsplit(value)
        parsed = (candidate, candidate.hostname, candidate.port)
    except ValueError:
        pass
    if parsed is None:
        raise ValueError(f'target {field} is not a valid URL')
    parts, host, port = parsed
    if parts.scheme not in ('http', 'https'):
        raise ValueError(f'target {field} must use http or https')
    if not parts.netloc or not host:
        raise ValueError(f'target {field} must include a host')
    if (parts.username is not None or parts.password is not None
            or '@' in parts.netloc):
        raise ValueError(f'target {field} must not contain user information')
    if parts.query or parts.fragment:
        raise ValueError(f'target {field} must not contain a query or fragment')
    if parts.netloc.endswith(':'):
        raise ValueError(f'target {field} has an invalid port')
    if port is not None and not 0 < port < 65536:
        raise ValueError(f'target {field} has an invalid port')
    _validate_host(host, field)
    return parts, host, port


def _validate_host(host, field):
    if not host or not host.isascii() or '%' in host:
        raise ValueError(f'target {field} has an invalid host')
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return host
    if ':' in host:
        raise ValueError(f'target {field} has an invalid host')
    if (len(host) > 253 or host.startswith('.') or host.endswith('.')
            or '..' in host):
        raise ValueError(f'target {field} has an invalid host')
    labels = host.split('.')
    if not all(_HOST_LABEL_RE.fullmatch(label) for label in labels):
        raise ValueError(f'target {field} has an invalid host')
    if host.replace('.', '').isdigit():
        raise ValueError(f'target {field} has an invalid host')
    return host


def _is_loopback(host):
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_domain(value):
    parts, _host, _port = _url_parts(value, 'domain')
    # This is the route origin, not the client API base: no path of any kind.
    if parts.path:
        raise ValueError(
            'target domain must be a bare origin with no path; public /v1 '
            'clients use the HTTPS client endpoint')
    return value


def _validate_local_url(value):
    parts, host, port = _url_parts(value, 'local_url')
    if not _is_loopback(host):
        raise ValueError(
            'target local_url must be a host-local diagnostic endpoint')
    if parts.path not in ('', '/'):
        raise ValueError('target local_url must not contain a path')
    if port is None:
        raise ValueError('target local_url must include an explicit port')
    return value


def _validate_api_url(value):
    parts, host, _port = _url_parts(value, 'api_url')
    # HTTP is only acceptable for a loopback API; remote APIs must use HTTPS.
    if parts.scheme == 'http' and not _is_loopback(host):
        raise ValueError(
            'target api_url may use HTTP only for a loopback host')
    path = parts.path
    if not path or path == '/' or path.endswith('/'):
        raise ValueError('target api_url must include an API path')
    segments = path.split('/')[1:]
    if any(segment in ('', '.', '..') for segment in segments):
        raise ValueError('target api_url has an invalid path')
    return value


def _validate_target(target):
    if not isinstance(target, dict):
        raise ValueError('bundle target must be a mapping')
    keys = set(target)
    if keys != TARGET_KEYS:
        missing = sorted(TARGET_KEYS - keys)
        extra = sorted(keys - TARGET_KEYS)
        raise ValueError(
            'target must contain exactly the Coolify metadata fields; '
            f'missing={missing}, unsupported={extra}')
    if type(target['schema_version']) is not int or target['schema_version'] != 1:
        raise ValueError('target schema_version must be the integer 1')
    service_name = _check_name(target['service_name'], 'target service_name')
    service_uuid = _check_uuid(target['service_uuid'])
    _check_container_name(target['container_name'], service_name, service_uuid)
    _validate_domain(target['domain'])
    _validate_local_url(target['local_url'])
    image_id = target['image_id']
    if not isinstance(image_id, str) or not _IMAGE_ID_RE.fullmatch(image_id):
        raise ValueError(
            'target image_id must be a pinned sha256 digest with 64 lowercase '
            f'hex characters, got {image_id!r}')
    _validate_api_url(target['api_url'])


def _is_required_api_key(value):
    if not isinstance(value, str):
        return False
    if not value.startswith('${API_KEY') or not value.endswith('}'):
        return False
    body = value[2:-1]
    return body == 'API_KEY' or body.startswith('API_KEY:?')


def _environment(service):
    environment = service.get('environment')
    if isinstance(environment, dict):
        normalized = {}
        for key, value in environment.items():
            if not isinstance(key, str) or not key:
                raise ValueError('service environment keys must be non-empty strings')
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f'service environment value for {key!r} must be a scalar')
            normalized[key] = value
    elif isinstance(environment, list):
        normalized = {}
        for entry in environment:
            if not isinstance(entry, str) or '=' not in entry:
                raise ValueError(
                    'service environment list entries must be NAME=value strings')
            key, value = entry.split('=', 1)
            if not key:
                raise ValueError('service environment keys must not be empty')
            if key in normalized:
                raise ValueError(f'duplicate service environment key: {key!r}')
            normalized[key] = value
    else:
        raise ValueError('service environment must be a mapping or a list')
    api_key = normalized.get('API_KEY')
    if api_key is None:
        raise ValueError('service environment must keep the required API_KEY placeholder')
    if not _is_required_api_key(api_key):
        raise ValueError(
            'service API_KEY must remain a required interpolation such as '
            f'{_SECRET_PLACEHOLDER}; a literal or defaulted value is not allowed')
    for key, value in normalized.items():
        if key == 'API_KEY':
            continue
        if isinstance(value, str) and '$' in value:
            raise ValueError(
                f'service environment key {key!r} must be a literal value; '
                'interpolation is not allowed')
    return normalized


def _shared_descriptor(service):
    """Return the optional shared-paged descriptor, rejecting every other kind.

    ``None`` means the service is a legacy uniform-context runtime.  Any
    present descriptor must be exactly the metadata declared here; unknown
    keys, kinds or context modes are refused rather than ignored.
    """
    if SHARED_CONTEXT_EXTENSION not in service:
        return None
    descriptor = service[SHARED_CONTEXT_EXTENSION]
    if not isinstance(descriptor, dict):
        raise ValueError(
            f'service {SHARED_CONTEXT_EXTENSION} must be a mapping')
    keys = set(descriptor)
    if keys != _SHARED_DESCRIPTOR_KEYS:
        missing = sorted(_SHARED_DESCRIPTOR_KEYS - keys)
        extra = sorted(keys - _SHARED_DESCRIPTOR_KEYS)
        raise ValueError(
            f'service {SHARED_CONTEXT_EXTENSION} must contain exactly engine '
            f'and context_mode; missing={missing}, unsupported={extra}')
    if descriptor['engine'] != SHARED_CONTEXT_ENGINE:
        raise ValueError(
            f'service {SHARED_CONTEXT_EXTENSION} engine is not the supported '
            'Strata runtime')
    if descriptor['context_mode'] != SHARED_CONTEXT_MODE:
        raise ValueError(
            f'service {SHARED_CONTEXT_EXTENSION} context_mode is not the '
            'supported shared-paged mode')
    return descriptor


def _canonical_integer(value, label, *, allow_zero=False, maximum=None):
    """Parse a bounded canonical decimal/integer.

    Rejects values beyond the native bound *before* converting arbitrary
    length strings or doing range/slot arithmetic, so an oversized recipe
    cannot force a huge ``int`` conversion or ``range`` allocation.
    """
    maximum = _INT_MAX if maximum is None else maximum
    if isinstance(value, bool):
        raise ValueError(f'{label} must be a canonical integer')
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and _CANONICAL_INT_RE.fullmatch(value):
        if len(value) > len(str(maximum)):
            raise ValueError(f'{label} must be at most {maximum}')
        number = int(value)
    else:
        raise ValueError(f'{label} must be a canonical integer')
    if number < 0 or (number == 0 and not allow_zero):
        qualifier = ('a non-negative integer' if allow_zero
                     else 'a positive integer')
        raise ValueError(f'{label} must be {qualifier}')
    if number > maximum:
        raise ValueError(f'{label} must be at most {maximum}')
    return number


def _shared_policy(service, environment):
    """Validate and derive the shared-paged policy from one service."""
    descriptor = _shared_descriptor(service)
    if descriptor is None:
        return None
    missing = [key for key in _SHARED_POLICY_KEYS if key not in environment]
    if missing:
        raise ValueError(
            'shared-paged service environment must define '
            f'{", ".join(missing)}')
    maximum = _canonical_integer(
        environment['MAX_CONTEXT'], 'MAX_CONTEXT', maximum=_INT_MAX)
    workers = _canonical_integer(
        environment['PARALLEL'], 'PARALLEL', maximum=_MAX_PARALLEL)
    budget = _canonical_integer(
        environment['STRATA_KV_TOKEN_BUDGET'], 'STRATA_KV_TOKEN_BUDGET',
        maximum=_INT_MAX)
    short = _canonical_integer(
        environment['STRATA_KV_SHORT_CONTEXT'], 'STRATA_KV_SHORT_CONTEXT',
        maximum=_INT_MAX)
    # Slot ids are zero-based: STRATA_KV_LONG_SLOT=0 is the valid, explicit
    # first-slot case.  It is the sole zero-allowed policy count; the other
    # counts above remain strictly positive.
    long_slot = _canonical_integer(
        environment['STRATA_KV_LONG_SLOT'], 'STRATA_KV_LONG_SLOT',
        allow_zero=True, maximum=_MAX_PARALLEL - 1)
    for key in ('STRATA_KV_STRICT_DEVICE', 'STRATA_KV_PREALLOCATE'):
        if _canonical_integer(environment[key], key) != 1:
            raise ValueError(
                f'{key} must be 1 for the production shared-paged candidate')
    alias = environment['MODEL_ALIAS']
    if not isinstance(alias, str) or not alias.strip():
        raise ValueError('MODEL_ALIAS must be a non-empty literal string')
    if short > maximum:
        raise ValueError(
            'STRATA_KV_SHORT_CONTEXT must not exceed MAX_CONTEXT')
    if budget != maximum + (workers - 1) * short:
        raise ValueError(
            'STRATA_KV_TOKEN_BUDGET must equal MAX_CONTEXT + '
            '(PARALLEL - 1) * STRATA_KV_SHORT_CONTEXT')
    if not 0 <= long_slot < workers:
        raise ValueError('STRATA_KV_LONG_SLOT must name one configured slot')
    for label, value in (
        ('MAX_CONTEXT', maximum),
        ('STRATA_KV_SHORT_CONTEXT', short),
        ('STRATA_KV_TOKEN_BUDGET', budget),
    ):
        if value % _SHARED_PAGE_TOKENS:
            raise ValueError(
                f'{label} must be aligned to {_SHARED_PAGE_TOKENS}-token pages')
    slot_limits = tuple(
        maximum if slot == long_slot else short for slot in range(workers))
    return {
        'schema_version': 1,
        'engine': descriptor['engine'],
        'context_mode': descriptor['context_mode'],
        'max_context': maximum,
        'parallel': workers,
        'kv_token_budget': budget,
        'short_context': short,
        'long_slot': long_slot,
        'slot_limits': slot_limits,
        'strict_device': True,
        'preallocated': True,
        'native_patch': SHARED_NATIVE_PATCH,
        'model_alias': alias,
    }


def shared_runtime_policy(service, environment=None):
    """Return the validated shared-paged policy, or ``None`` for legacy.

    The descriptor checks are centralized here so projection and deployment
    cannot drift.  This does not derive a uniform per-slot context: the
    returned ``slot_limits`` are keyed by slot id and may be heterogeneous.
    """
    if not isinstance(service, dict):
        raise ValueError('compose service must be a mapping')
    if environment is None:
        environment = _environment(service)
    return _shared_policy(service, environment)


def _port_number(value, label):
    if isinstance(value, bool):
        raise ValueError(f'{label} must be a numeric port')
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.isdigit():
        number = int(value)
    else:
        raise ValueError(f'{label} must be a numeric port, got {value!r}')
    if not 0 < number < 65536:
        raise ValueError(f'{label} must be between 1 and 65535')
    return number


def _short_port(entry):
    text = entry.strip()
    if not text:
        raise ValueError('service ports must not contain an empty entry')
    text, separator, protocol = text.partition('/')
    if separator and protocol not in ('tcp', 'udp'):
        raise ValueError(f'unsupported service port protocol: {entry!r}')
    if text.startswith('['):
        end = text.find(']')
        if end < 0 or not text[end + 1:].startswith(':'):
            raise ValueError(f'invalid IPv6 service port: {entry!r}')
        host = text[1:end]
        fields = text[end + 2:].split(':')
        if len(fields) != 2:
            raise ValueError(f'invalid IPv6 service port: {entry!r}')
        published, target = fields
    else:
        fields = text.split(':')
        if len(fields) != 3:
            raise ValueError(
                'service ports must publish on an explicit loopback host '
                f'(127.0.0.1:HOST:CONTAINER), got {entry!r}')
        host, published, target = fields
    if not host or not _is_loopback(host):
        raise ValueError(
            f'service port must bind a loopback host, got {entry!r}')
    return host, _port_number(published, 'published port'), _port_number(
        target, 'container port')


def _long_port(entry):
    if 'published' not in entry or 'target' not in entry:
        raise ValueError('service long-form ports need published and target')
    host = entry.get('host_ip')
    if not isinstance(host, str) or not host or not _is_loopback(host):
        raise ValueError(
            'service long-form ports must bind an explicit loopback host_ip')
    return (host, _port_number(entry['published'], 'published port'),
            _port_number(entry['target'], 'container port'))


def _validate_ports(service, local_url):
    ports = service.get('ports')
    if not isinstance(ports, list) or not ports:
        raise ValueError('service must publish at least one host-local diagnostic port')
    published = set()
    for entry in ports:
        if isinstance(entry, dict):
            _host, host_port, _target = _long_port(entry)
        elif isinstance(entry, str):
            _host, host_port, _target = _short_port(entry)
        else:
            raise ValueError(
                'service ports must use short strings or long-form mappings')
        published.add(host_port)
    local_port = urlsplit(local_url).port
    if local_port not in published:
        raise ValueError(
            'target local_url port must match a published loopback service '
            f'port; {local_port!r} is not in {sorted(published)}')


def _validate_image(image):
    if not isinstance(image, str) or not image.strip():
        raise ValueError('projected service image must be a non-empty string')
    if image != image.strip() or any(character.isspace() for character in image):
        raise ValueError('projected service image must not contain whitespace')
    if '${' in image or '}' in image:
        raise ValueError('projected service image must be literal, not interpolated')
    return image


def _validate_compose(compose, target):
    if not isinstance(compose, dict):
        raise ValueError('bundle compose must be a mapping')
    if 'name' in compose:
        raise ValueError('projected compose must not carry a top-level name')
    if SHARED_CONTEXT_EXTENSION in compose:
        raise ValueError(
            f'{SHARED_CONTEXT_EXTENSION} is a service extension and must not '
            'appear at the top level')
    if 'labels' in compose or 'networks' in compose:
        raise ValueError(
            'projected compose must not define labels or custom networks; '
            'Coolify owns routing')
    if 'secrets' in compose:
        raise ValueError('projected compose must not define secrets overrides')
    services = compose.get('services')
    if not isinstance(services, dict):
        raise ValueError('projected compose must contain a services mapping')
    if len(services) != 1:
        raise ValueError(
            'multi-service recipes are unsupported for Coolify projection; '
            f'got {len(services)} services')
    service_name = next(iter(services))
    if service_name != target['service_name']:
        raise ValueError(
            'compose service does not match target service_name: '
            f'{service_name!r} != {target["service_name"]!r}')
    service = services[service_name]
    if not isinstance(service, dict):
        raise ValueError('compose service must be a mapping')
    if 'build' in service:
        raise ValueError('projected service must not contain a build block')
    if 'labels' in service or 'networks' in service:
        raise ValueError(
            'projected service must not define labels or custom networks; '
            'Coolify owns routing')
    if 'network_mode' in service:
        raise ValueError(
            'projected service must not set network_mode; Coolify owns routing')
    if 'env_file' in service:
        raise ValueError(
            'projected service must not use env_file; environment must be literal')
    if 'secrets' in service:
        raise ValueError(
            'projected service must not define secrets overrides')
    _validate_image(service.get('image'))
    if service.get('pull_policy') != 'never':
        raise ValueError('projected service pull_policy must be "never"')
    environment = _environment(service)
    _shared_policy(service, environment)
    _validate_ports(service, target['local_url'])


def validate_bundle(bundle):
    """Validate an independent bundle and return a deep copy of it.

    Raises ``ValueError`` with a human-readable diagnostic for any structural,
    target, or projection problem.  The deploy path calls this before acting.
    """
    if not isinstance(bundle, dict):
        raise ValueError('bundle must be a mapping')
    keys = set(bundle)
    if keys != BUNDLE_KEYS:
        missing = sorted(BUNDLE_KEYS - keys)
        extra = sorted(keys - BUNDLE_KEYS)
        raise ValueError(
            f'bundle fields are invalid; missing={missing}, unsupported={extra}')
    if type(bundle['schema_version']) is not int or bundle['schema_version'] != 1:
        raise ValueError('bundle schema_version must be the integer 1')
    _check_name(bundle['machine'], 'bundle machine')
    _check_name(bundle['recipe'], 'bundle recipe')
    target = bundle['target']
    _validate_target(target)
    _validate_compose(bundle['compose'], target)
    return copy.deepcopy(bundle)


def _read_compose(path):
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise ValueError(f'cannot read Compose recipe {path}: {exc}') from exc
    try:
        compose = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f'invalid YAML in {path}: {exc}') from exc
    if not isinstance(compose, dict):
        raise ValueError(f'Compose recipe {path} must contain a mapping')
    return compose


def _read_target(path):
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise ValueError(f'cannot read Coolify target {path}: {exc}') from exc
    try:
        target = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid JSON in {path}: {exc}') from exc
    if not isinstance(target, dict):
        raise ValueError(f'Coolify target {path} must contain a mapping')
    return target


def project(machine, recipe):
    """Return the validated Coolify bundle for ``recipes/<machine>/<recipe>``.

    The local Compose document is deep-copied and only the service ``build``
    block and a top-level ``name`` are removed.  The directory must contain
    ``compose.yaml`` and ``coolify.json``; a recipe without target metadata is
    an error rather than an invented deployment.
    """
    machine = _check_name(machine, 'machine')
    recipe = _check_name(recipe, 'recipe')
    directory = ROOT / 'recipes' / machine / recipe
    compose_path = directory / 'compose.yaml'
    target_path = directory / 'coolify.json'
    if not compose_path.is_file():
        raise ValueError(
            f'no canonical Compose recipe for {machine}/{recipe}: expected '
            f'{compose_path.relative_to(ROOT)}')
    if not target_path.is_file():
        raise ValueError(
            f'no Coolify target metadata for {machine}/{recipe}: expected '
            f'{target_path.relative_to(ROOT)}; refusing to invent a deployment')
    compose = _read_compose(compose_path)
    target = _read_target(target_path)
    _validate_target(target)

    projected = copy.deepcopy(compose)
    projected.pop('name', None)
    services = projected.get('services')
    if not isinstance(services, dict):
        raise ValueError('Compose recipe must contain a services mapping')
    if len(services) != 1:
        raise ValueError(
            'multi-service recipes are unsupported for Coolify projection; '
            f'got {len(services)} services')
    service_name = next(iter(services))
    if service_name != target['service_name']:
        raise ValueError(
            'Compose recipe service does not match target service_name: '
            f'{service_name!r} != {target["service_name"]!r}')
    service = services[service_name]
    if not isinstance(service, dict):
        raise ValueError('Compose recipe service must be a mapping')
    service.pop('build', None)

    bundle = {
        'schema_version': SCHEMA_VERSION,
        'machine': machine,
        'recipe': recipe,
        'compose': projected,
        'target': copy.deepcopy(target),
    }
    return validate_bundle(bundle)
