#!/usr/bin/env python3
"""Project a canonical machine recipe into a deterministic Coolify bundle.

    python3 scripts/project-coolify.py --machine archlinux --recipe inkling
    python3 scripts/project-coolify.py --machine archlinux --recipe inkling \
        --output .generated/inkling.json

The projection is offline and expands no environment variables.  Errors are
reported on stderr without a traceback; exit code 0 means success, 2 means the
recipe or output path was rejected.
"""
import argparse
import json
import sys
from pathlib import Path

import deployment_recipe


PROTECTED_DIRECTORIES = (
    '.git', '.scratch', 'recipes', 'scripts', 'tests', 'docs', 'experiments',
    'prompts',
)
PROTECTED_FILES = (
    '.dockerignore', '.gitignore', 'AGENTS.md', 'README.md',
    'Dockerfile.inkling', 'Dockerfile.inkling-vulkan', 'Dockerfile.rocm',
)
_SECRET_SUFFIXES = (
    '.key', '.token', '.pem', '.key.json', '.token.json', '.pem.json',
)


def _serialize(bundle):
    return json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def _is_secret_filename(name):
    lowered = name.lower()
    return (lowered == '.env' or lowered.startswith('.env.')
            or lowered.endswith(_SECRET_SUFFIXES))


def _refuse_source_overwrite(output):
    resolved = output.resolve()
    root = deployment_recipe.ROOT.resolve()
    if _is_secret_filename(output.name) or _is_secret_filename(resolved.name):
        raise ValueError('refusing to write a credential-like output filename')
    for name in PROTECTED_DIRECTORIES:
        directory = (root / name).resolve()
        try:
            resolved.relative_to(directory)
        except ValueError:
            continue
        raise ValueError(
            f'refusing to overwrite source files under {name}/: {output}')
    for name in PROTECTED_FILES:
        if resolved == (root / name).resolve():
            raise ValueError(f'refusing to overwrite source file: {output}')
    if output.suffix != '.json':
        raise ValueError('output must use the .json extension')


def _write(bundle, output):
    path = Path(output)
    _refuse_source_overwrite(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_serialize(bundle), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Project a machine Compose recipe into a Coolify bundle.')
    parser.add_argument('--machine', required=True,
                        help='machine directory under recipes/')
    parser.add_argument('--recipe', required=True,
                        help='recipe directory under recipes/<machine>/')
    parser.add_argument('--output',
                        help='write the bundle here instead of stdout')
    args = parser.parse_args(argv)
    try:
        bundle = deployment_recipe.project(args.machine, args.recipe)
        if args.output is None:
            sys.stdout.write(_serialize(bundle))
        else:
            _write(bundle, args.output)
    except Exception as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
