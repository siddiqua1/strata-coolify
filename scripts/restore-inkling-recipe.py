#!/usr/bin/env python3
"""Compatibility wrapper: restore the qualified Inkling recipe.

This thin CLI exists for the old rollback command. It projects the canonical
``archlinux/inkling`` recipe with the same :func:`deployment_recipe.project`
machinery used by the other helpers, writes a temporary JSON bundle, then runs
``scripts/deploy-coolify.py`` with the current Python interpreter.

Credentials are now environment-only: a real deploy needs both
``COOLIFY_TOKEN`` and ``API_KEY`` in the environment. This wrapper reads no
credential files, and contains no Coolify constants, recipe values, or
environment logic of its own.

    python3 scripts/restore-inkling-recipe.py --dry-run
    python3 scripts/restore-inkling-recipe.py --timeout 900
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from deployment_recipe import project  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dry-run', action='store_true',
                        help='validate and print the plan without deploying')
    parser.add_argument('--timeout', type=float, default=900.0,
                        help='deployment wait timeout in seconds (default: 900)')
    args = parser.parse_args()

    bundle = project('archlinux', 'inkling')
    with tempfile.TemporaryDirectory(prefix='inkling-restore-') as temporary:
        path = Path(temporary) / 'inkling.json'
        path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + '\n')
        command = [sys.executable, str(ROOT / 'scripts' / 'deploy-coolify.py'),
                   str(path)]
        if args.dry_run:
            command.append('--dry-run')
        command.extend(['--timeout', f'{args.timeout:g}'])
        return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    sys.exit(main())
