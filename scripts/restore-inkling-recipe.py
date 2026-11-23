#!/usr/bin/env python3
"""Re-apply the qualified Inkling recipe to the existing Coolify service.

This is the rollback path used after a cross-test (for example the Strata
engine). It never touches other services, never prints secrets, and refuses to
run while the inference server has active requests.

    python3 scripts/restore-inkling-recipe.py --dry-run
    python3 scripts/restore-inkling-recipe.py

Exit codes: 0 restored and verified, 1 refused or failed verification.
"""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / '.scratch' / 'inkling'
RECIPE = ROOT / 'experiments' / 'inkling' / 'recipes' / 'qualified-llamacpp-hip-q3.json'
COMPOSE = ROOT / 'docker-compose.inkling.yml'
SERVICE_NAME = 'inkling-7apmlm8onj5j6qzy9gfrnrwr'
LOCAL = 'http://127.0.0.1:18080'
# Coolify wants a bare FQDN here; a path produces a Traefik redirect loop.
PUBLIC_HOST = 'https://inkling.ash-siddiqui.com'
PUBLIC = PUBLIC_HOST + '/v1'
# Container environment name -> Coolify key, where they differ.
COOLIFY_KEYS = {'LLAMA_ARG_MOE_CACHE_CPU_SHARE': 'MOE_CPU_SHARE'}


def api(base, token, path, payload=None, method=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={'Authorization': 'Bearer ' + token,
                                          'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        body = response.read()
    return json.loads(body) if body else None


def inspect(name):
    result = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True)
    return json.loads(result.stdout)[0] if result.returncode == 0 else None


def waits_for_new_container(old_id, image_id, deadline):
    while time.monotonic() < deadline:
        current = inspect(SERVICE_NAME)
        if current and current['Id'] != old_id and current['State']['Running']:
            if current['Image'] != image_id:
                raise SystemExit('Restored container runs an unexpected image')
            return current
        time.sleep(2)
    raise SystemExit('Restored container did not appear in time')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args()
    recipe = json.loads(RECIPE.read_text())
    service = json.loads((SCRATCH / 'coolify-service.json').read_text())['uuid']
    token = (SCRATCH.parent / 'coolify.token').read_text().strip()

    current = inspect(SERVICE_NAME)
    if current is None:
        raise SystemExit('Inference container is missing; start it from Coolify first')
    key = (SCRATCH.parent / 'strata.key').read_text().strip()
    running = current['State']['Running']
    if running:
        slots = api(LOCAL, key, '/slots')
        if any(slot.get('is_processing') for slot in slots):
            raise SystemExit('Active requests; refusing to restart')

    compose = yaml.safe_load(COMPOSE.read_text())
    linux = compose['services']['inkling']
    linux.pop('build')
    linux.update(image=recipe['image']['tag'], pull_policy='never', restart='unless-stopped',
                 ports=['127.0.0.1:18080:8080'], command=['-lv', '4'])
    for name in linux['environment']:
        if name == 'API_KEY':
            linux['environment'][name] = '${API_KEY}'
        elif name == 'MOE_PLACEMENT':
            linux['environment'][name] = recipe['environment'].get('MOE_PLACEMENT', 'cpu-experts')
        else:
            linux['environment'][name] = recipe['environment'].get(name, linux['environment'][name])
    raw = yaml.safe_dump(compose, sort_keys=False)

    existing = {e['key'] for e in api('http://127.0.0.1:8000/api/v1/services/' + service, token, '/envs')}
    # The API masks stored values, so no trustworthy diff is possible; re-assert
    # every key instead of guessing which ones drifted.
    changes = [(COOLIFY_KEYS.get(name, name), value) for name, value in recipe['environment'].items()]
    print('image    :', recipe['image']['id'])
    print('env      :', len(changes), 'keys re-asserted (values masked by the API)')
    print('compose  :', len(raw), 'bytes; public URL', PUBLIC)
    if args.dry_run:
        print('dry run: nothing applied')
        return 0

    base = 'http://127.0.0.1:8000/api/v1/services/' + service
    for coolify, value in changes:
        if coolify in existing:
            api(base, token, '/envs', {'key': coolify, 'value': value, 'is_literal': True}, 'PATCH')
        else:
            api(base, token, '/envs', {'key': coolify, 'value': value, 'is_literal': True}, 'POST')
    api(base, token, '', {'docker_compose_raw': base64.b64encode(raw.encode()).decode(),
                          'instant_deploy': False,
                          'urls': [{'name': 'inkling', 'url': PUBLIC_HOST}],
                          'description': 'Inkling2Mini Q3 qualified four256K windows. HDD weights. Bounded RAM.'},
        'PATCH')
    api(base, token, '/restart' if running else '/start', {}, 'POST')
    restored = waits_for_new_container(current['Id'], recipe['image']['id'], time.monotonic() + args.timeout)

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        state = inspect(SERVICE_NAME)['State']
        if state.get('Health', {}).get('Status') == 'healthy' and state.get('Running'):
            break
        if not state.get('Running'):
            raise SystemExit('Restored container stopped during startup')
        time.sleep(3)
    else:
        raise SystemExit('Restored container did not become healthy')

    slots = api(LOCAL, key, '/slots')
    expected = int(recipe['environment']['TOTAL_CONTEXT']) // int(recipe['environment']['PARALLEL'])
    if len(slots) != int(recipe['environment']['PARALLEL']) or any(s['n_ctx'] != expected for s in slots):
        raise SystemExit('Restored context does not match the recipe')
    print('restored:', restored['Id'])
    print('slots   :', [(s['id'], s['n_ctx']) for s in slots])
    return 0


if __name__ == '__main__':
    sys.exit(main())
