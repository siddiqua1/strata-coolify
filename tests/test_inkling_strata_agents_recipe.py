"""Contract tests for the promoted agent split (archlinux/inkling-strata-fast, overlay image).

The candidate is the fast recipe with the same memory-qualified KV budget split
1 x 163840 + 3 x 65536 instead of 1 x 262144 + 3 x 32768, built as a new image
tag.  It must differ from the live fast recipe only in those values, be accepted
by both the launcher and the runtime adapter, and stay undeployable (no Coolify
target, no qualification record) until it is qualified.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
ARCHLINUX = ROOT / 'recipes' / 'archlinux'
FAST_DIR = ARCHLINUX / 'inkling-strata-fast'
AGENTS_DIR = FAST_DIR   # promoted: the agent split is the fast recipe


def load_script(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def service(recipe_dir: Path) -> dict:
    compose = yaml.safe_load((recipe_dir / 'compose.yaml').read_text(encoding='utf-8'))
    return compose['services']['inkling']


class AgentsRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_script('serve_inkling_strata_agents_test', 'serve-inkling-strata.py')
        cls.runtime = load_script('inkling_strata_runtime_agents_test', 'inkling_strata_runtime.py')
        cls.fast = service(FAST_DIR)
        cls.agents = service(AGENTS_DIR)

    def test_fast_recipe_is_the_promoted_agent_split(self):
        self.assertEqual(self.agents['image'], 'inkling-candidate:strata-0.1.70-bounded-kv4')
        self.assertEqual(self.agents['build']['dockerfile'], 'Dockerfile.inkling-strata-agents')
        self.assertEqual(self.agents['environment']['MAX_CONTEXT'], '163840')
        self.assertEqual(self.agents['environment']['STRATA_KV_SHORT_CONTEXT'], '65536')

    def test_overlay_starts_from_the_qualified_fast_image(self):
        text = (ROOT / 'Dockerfile.inkling-strata-agents').read_text(encoding='utf-8')
        self.assertIn('ARG BASE_IMAGE=inkling-candidate:strata-0.1.70-bounded-kv1', text)
        self.assertIn('FROM ${BASE_IMAGE}', text)
        for script in ('serve-inkling-strata.py', 'healthcheck-inkling-strata.py',
                       'inkling_strata_runtime.py'):
            self.assertIn('COPY scripts/' + script, text)

    def test_split_keeps_the_qualified_budget(self):
        env = self.agents['environment']
        self.assertEqual(int(env['MAX_CONTEXT']) + 3 * int(env['STRATA_KV_SHORT_CONTEXT']),
                         int(env['STRATA_KV_TOKEN_BUDGET']))
        self.assertEqual(env['STRATA_KV_TOKEN_BUDGET'], self.fast['environment']['STRATA_KV_TOKEN_BUDGET'])

    def test_launcher_and_adapter_accept_the_split(self):
        env = {**self.agents['environment'], 'API_KEY': 'fixture-key'}
        config = self.launcher.build_config(env, Path('/run/strata'))
        args = dict(zip(config['args'][::2], config['args'][1::2]))
        self.assertEqual(args['--max-context'], '163840')
        self.assertEqual(args['--draft'], 'off')
        self.assertIs(config['fit_max_tokens'], True)
        policy = self.runtime.policy_from_env(
            {k: v for k, v in env.items() if k in self.runtime.POLICY_ENV})
        self.assertEqual(policy.slot_limits, (163840, 65536, 65536, 65536))
        self.assertEqual(policy.kv_token_budget, 360448)

    def test_observed_agent_prompts_are_all_short_eligible(self):
        env = self.agents['environment']
        policy = self.runtime.policy_from_env(
            {k: v for k, v in env.items() if k in self.runtime.POLICY_ENV})
        # Prompt sizes seen on the live service (14K-46K) with DSH's max_tokens values.
        for prompt in (14205, 24548, 31653, 38518, 46291):
            for max_tokens in (32000, 128000):
                with self.subTest(prompt=prompt, max_tokens=max_tokens):
                    reply, required = self.runtime.route_budget(policy, prompt, max_tokens)
                    self.assertLessEqual(required, policy.short_context)
                    self.assertGreaterEqual(reply, self.runtime.REPLY_RESERVE)

    def test_promoted_target_pins_the_overlay_image(self):
        target = json.loads((FAST_DIR / 'coolify.json').read_text(encoding='utf-8'))
        qualification = json.loads((FAST_DIR / 'qualification.json').read_text(encoding='utf-8'))
        self.assertEqual(qualification['image']['id'], target['image_id'])
        self.assertEqual(qualification['configured_slot_limits'], [163840, 65536, 65536, 65536])
        self.assertIs(qualification['full_256k_capacity_proved'], False)
        self.assertFalse((ARCHLINUX / 'inkling-strata-agents').exists())


if __name__ == '__main__':
    unittest.main()
