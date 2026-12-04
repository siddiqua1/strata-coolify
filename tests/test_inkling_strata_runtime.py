"""Offline contract tests for the Inkling/Strata serving adapter.

The tests build a fake ``serve.server`` module: they never import the pinned
upstream package, start an engine, load a model, touch a GPU, or contact the
network.  A tiny fake HTTP handler stands in for the official nested handler;
the adapter must delegate every path it does not own.
"""
from __future__ import annotations

import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess as real_subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'scripts' / 'inkling_strata_runtime.py'
SECRET = 'fixture-sensitive-bearer-value'
CANDIDATE_ENV = {
    'STRATA_KV_TOKEN_BUDGET': '360448',
    'STRATA_KV_SHORT_CONTEXT': '65536',
    'STRATA_KV_LONG_SLOT': '0',
    'STRATA_KV_STRICT_DEVICE': '1',
    'STRATA_KV_PREALLOCATE': '1',
    'MAX_CONTEXT': '163840',
    'PARALLEL': '4',
}
# The earlier one-long-256K split of the same qualified budget stays valid.
LEGACY_SPLIT_ENV = {**CANDIDATE_ENV, 'MAX_CONTEXT': '262144', 'STRATA_KV_SHORT_CONTEXT': '32768'}
LONG_ONLY = 70000   # does not fit a 65536 short window with any reply


def load_runtime(module_name='inkling_strata_runtime_test'):
    spec = importlib.util.spec_from_file_location(module_name, RUNTIME)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class FakeEngine:
    batch = 4
    slot_order = [0, 1, 2, 3]
    slot_gs = 0
    slot_groups = 1
    SLOT_PREFIX_MIN = 1
    SLOT0_PREFIX_MAX = 512
    SIDE_REQUEST_MIN = 2048
    OWN_SLOT_WAIT_S = 5.0
    max_context = 163840
    info = {'batch_slots': 4, 'slot_read': 1, 'drafting': 'off'}
    inkling_engine = True

    def __init__(self):
        self.slot_busy = [False] * 4
        self.slot_claims = set()
        self.slot_held = [[], [], [], []]
        self.slot_prompt = [[], [], [], []]
        self.slot_used = [0.0, 1.0, 2.0, 3.0]
        self.slot_live = [None] * 4
        self.calls = []
        self.released = []
        self.view = [
            {'slot': 0, 'state': 'idle', 'held_tokens': 0},
            {'slot': 1, 'state': 'idle', 'held_tokens': 0},
            {'slot': 2, 'state': 'idle', 'held_tokens': 0},
            {'slot': 3, 'state': 'idle', 'held_tokens': 0},
        ]
        self.failure = None

    def _slot_prefix(self, slot, prompt, agreed):
        held = self.slot_held[slot]
        count = 0
        for old, new in zip(held, prompt):
            if old != new:
                break
            count += 1
        return count

    def inkling_keep_chats(self):
        return True

    def _keeps_slot0_chat(self):
        return bool(self.inkling_keep_chats() and len(self.slot_held[0]) >= self.SIDE_REQUEST_MIN
                    and time.time() - self.slot_used[0] <= 600)

    def drafter_in_slot_zero(self):
        return False

    def _inkling_route(self, prompt):
        return 0

    def pick_slot(self, prompt, patience_until=None):
        if (patience_until is not None and self.inkling_engine
                and time.monotonic() < patience_until):
            for b in range(self.batch):
                sp = self.slot_prompt[b]
                if self.slot_busy[b] and sp and len(prompt) > len(sp) and prompt[:len(sp)] == sp:
                    return None
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        agreed = {}
        best = max(free, key=lambda b: self._slot_prefix(b, prompt, agreed))
        if self._slot_prefix(best, prompt, agreed) >= 1:
            return best
        return min(free, key=lambda b: (bool(self.slot_held[b]), self.slot_used[b]))

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append({'ids': list(ids), 'max_new': max_new,
                           'preslot': getattr(cancel, '_strata_preslot', None)})
        yield 41
        if self.failure is not None:
            raise self.failure
        yield 42

    def _release_preslot(self, cancel):
        slot = getattr(cancel, '_strata_preslot', None)
        if slot is None:
            return
        cancel._strata_preslot = None
        self.released.append(slot)
        self.slot_busy[slot] = False
        self.slot_claims.discard(slot)

    def slots_view(self):
        return list(self.view)


class WireEngine(FakeEngine):
    """A small source-shaped emitter: solo GEN or BGEN, then a PP pause."""

    info = {'batch_slots': 4, 'slot_read': 1}

    def __init__(self):
        super().__init__()
        self.events = []
        self.waiting = 0

    def _turn_in_slot(self, prompt):
        return False

    def _may_go_solo(self, left, times, embeddings):
        return True

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        self.events.append(('start', len(ids)))
        alone = not any(self.slot_busy) and self.waiting == 0
        if self.inkling_engine and self.batch > 1:
            solo = alone and max_new > 1 and not embeddings and self._inkling_route(ids) == 0
        else:
            solo = alone and max_new > 1 and not (not embeddings and self._turn_in_slot(ids))
        if solo:
            self.events.append(('GEN', len(ids)))
            yield 'gen-pp'
            self.events.append(('GEN-done', len(ids)))
            return
        slot = self.pick_slot(ids, patience_until=time.monotonic() + self.OWN_SLOT_WAIT_S)
        if slot is None:
            self.events.append(('QUEUE', len(ids)))
            return
        self.slot_busy[slot] = True
        self.slot_claims.add(slot)
        self.slot_prompt[slot] = list(ids)
        self.slot_live[slot] = {'slot': slot, 'state': 'reading', 'prompt_tokens': len(ids)}
        self.events.append(('BGEN', slot, len(ids)))
        try:
            yield 'bgen-pp'
            self.events.append(('BGEN-done', slot))
        finally:
            self.slot_busy[slot] = False
            self.slot_claims.discard(slot)
            self.slot_live[slot] = None


class FakeService:
    ids_len = 100
    forced_result = None
    prepare_raises = None
    loaded_value = True

    def __init__(self, engine=None, *args, **kwargs):
        self.engine = engine or FakeEngine()
        self.model = kwargs.get('model_name', 'inkling-2-mini')
        self.fit_max_tokens = True
        self.ran = False
        self.embeddings = types.SimpleNamespace(path=None, hy4=None, inkling=None, keys=None)

    def loaded(self):
        return self.loaded_value

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        if self.prepare_raises is not None:
            raise self.prepare_raises
        if self.forced_result is not None:
            return self.forced_result
        ids = list(range(self.ids_len))
        room = 163840 - len(ids)
        if max_new is None or max_new <= 0:
            return ids, True, room
        return ids, True, min(max_new, room) if max_new > room else max_new

    def run(self, *args, **kwargs):
        self.ran = True
        cancel = threading.Event()
        yield from self.engine.generate_batched([1, 2, 3], 4, {}, cancel)


class ChangedRunService(FakeService):
    """Service.run that asks the engine for a different, larger prompt/reply."""

    run_ids_len = LONG_ONLY
    run_max_new = 100

    def run(self, *args, **kwargs):
        yield from self.engine.generate_batched(
            [1] * self.run_ids_len, self.run_max_new, {}, threading.Event())


class FakeHandlerBase:
    def __init__(self):
        self.path = '/'
        self.authorized = True
        self.responses = []
        self.delegated = []
        self.post_delegated = []
        self.body_read = False

    def _authorized(self):
        if self.authorized:
            return True
        self.responses.append((401, {'error': {'type': 'authentication_error',
                                                'message': 'missing or wrong API key'}}))
        return False

    def _json(self, status, payload):
        self.responses.append((status, payload))

    def do_GET(self):
        self.delegated.append(self.path)

    def do_POST(self):
        self.post_delegated.append(self.path)

    def _body(self):
        self.body_read = True
        raise AssertionError('a blocked admin request must not read its body')


def fake_server(engine_cls=FakeEngine, service_cls=FakeService):
    module = types.ModuleType('serve.server')
    module.COALESCE_PREFILL = 0
    module.StrataEngine = type('StrataEngine', (engine_cls,), {})
    module.Service = type('Service', (service_cls,), {})
    module.make_handler = lambda svc: FakeHandlerBase
    module.main_calls = []

    def main(argv=None):
        module.main_calls.append(list(argv) if argv is not None else None)
        return 0

    module.main = main
    return module


class RuntimeTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_runtime()

    def setUp(self):
        self.runtime._clear_context() if hasattr(self.runtime, '_clear_context') else None

    def install(self, policy=None):
        policy = policy or self.runtime.policy_from_env(CANDIDATE_ENV)
        self.server = fake_server()
        self.runtime.install_hooks(self.server, policy)
        self.service = self.server.Service(self.server.StrataEngine())
        return self.server, self.service


class PolicyTests(RuntimeTestCase):
    def test_candidate_policy_and_descriptor_are_exact(self):
        policy = self.runtime.policy_from_env(CANDIDATE_ENV)
        self.assertEqual(policy.max_context, 163840)
        self.assertEqual(policy.parallel, 4)
        self.assertEqual(policy.kv_token_budget, 360448)
        self.assertEqual(policy.short_context, 65536)
        self.assertEqual(policy.long_slot, 0)
        self.assertEqual(policy.slot_limits, (163840, 65536, 65536, 65536))
        self.assertTrue(policy.strict_device)
        self.assertTrue(policy.preallocated)
        self.assertEqual(self.runtime.runtime_descriptor(policy, True), {
            'schema_version': 1,
            'engine': 'strata-inkling',
            'context_mode': 'shared-paged',
            'max_context': 163840,
            'parallel': 4,
            'kv_token_budget': 360448,
            'short_context': 65536,
            'long_slot': 0,
            'slot_limits': [163840, 65536, 65536, 65536],
            'strict_device': True,
            'preallocated': True,
            'native_patch': 'bounded-kv-v1',
            'loaded': True,
        })
        self.assertEqual(self.runtime.runtime_descriptor(policy, False)['loaded'], False)

    def test_invalid_or_unknown_policy_fails_closed_redacted(self):
        cases = [
            {'MAX_CONTEXT': SECRET},
            {'PARALLEL': '4.0'},
            {'STRATA_KV_MISSING': '0'},
            {'PARALLEL': 'true'},
            {'PARALLEL': True},
            {'STRATA_KV_TOKEN_BUDGET': '360447'},
            {'STRATA_KV_TOKEN_BUDGET': '360448', 'STRATA_KV_SHORT_CONTEXT': '32767'},
            {'STRATA_KV_LONG_SLOT': '1'},
            {'STRATA_KV_STRICT_DEVICE': '0'},
            {'STRATA_KV_PREALLOCATE': 'false'},
            {'STRATA_KV_MYSTERY': SECRET},
        ]
        for override in cases:
            with self.subTest(override=sorted(override)):
                env = {**CANDIDATE_ENV, **override}
                with self.assertRaises(self.runtime.PolicyError) as caught:
                    self.runtime.policy_from_env(env)
                self.assertNotIn(SECRET, str(caught.exception))

    def test_any_aligned_split_of_the_qualified_budget_is_accepted(self):
        for max_context, short in ((163840, 65536), (262144, 32768), (90112, 90112), (196608, 54592)):
            with self.subTest(max_context=max_context, short=short):
                env = {**CANDIDATE_ENV, 'MAX_CONTEXT': str(max_context),
                       'STRATA_KV_SHORT_CONTEXT': str(short),
                       'STRATA_KV_TOKEN_BUDGET': str(max_context + 3 * short)}
                if max_context + 3 * short != 360448:
                    with self.assertRaises(self.runtime.PolicyError):
                        self.runtime.policy_from_env(env)
                    continue
                policy = self.runtime.policy_from_env(env)
                self.assertEqual(policy.slot_limits, (max_context, short, short, short))
                self.assertEqual(policy.kv_token_budget, 360448)

    def test_budget_is_pinned_and_short_window_is_bounded(self):
        cases = [
            # a larger total is not the measured VRAM fit, even when consistent
            {'MAX_CONTEXT': '262144', 'STRATA_KV_SHORT_CONTEXT': '65536', 'STRATA_KV_TOKEN_BUDGET': '458752'},
            # short longer than the long slot
            {'MAX_CONTEXT': '65536', 'STRATA_KV_SHORT_CONTEXT': '98304'},
            # short below the 32K floor
            {'MAX_CONTEXT': '262144', 'STRATA_KV_SHORT_CONTEXT': '32704'},
            # not 64-token aligned
            {'MAX_CONTEXT': '163846', 'STRATA_KV_SHORT_CONTEXT': '65534'},
        ]
        for override in cases:
            with self.subTest(override=override):
                with self.assertRaises(self.runtime.PolicyError):
                    self.runtime.policy_from_env({**CANDIDATE_ENV, **override})

    def test_kv_group_alone_uses_the_default_max_and_parallel(self):
        env = {name: value for name, value in LEGACY_SPLIT_ENV.items()
               if name.startswith('STRATA_KV_')}
        policy = self.runtime.policy_from_env(env)
        self.assertEqual((policy.max_context, policy.parallel), (262144, 4))
        agent_group = {name: value for name, value in CANDIDATE_ENV.items()
                       if name.startswith('STRATA_KV_')}
        with self.assertRaises(self.runtime.PolicyError):
            self.runtime.policy_from_env(agent_group)   # its split needs MAX_CONTEXT=163840

    def test_incomplete_policy_group_fails_closed(self):
        for missing in CANDIDATE_ENV:
            if not missing.startswith('STRATA_KV_'):
                continue
            env = dict(CANDIDATE_ENV)
            env.pop(missing)
            with self.subTest(missing=missing):
                with self.assertRaises(self.runtime.PolicyError):
                    self.runtime.policy_from_env(env)

    def test_install_refuses_an_enabled_coalescing_module(self):
        policy = self.runtime.policy_from_env(CANDIDATE_ENV)
        server = fake_server()
        server.COALESCE_PREFILL = 2
        with self.assertRaises(self.runtime.PolicyError):
            self.runtime.install_hooks(server, policy)

    def test_coalescing_is_forced_off_and_unexpected_values_are_refused(self):
        env = {}
        self.runtime.disable_coalescing(env)
        self.assertEqual(env['STRATA_COALESCE_PREFILL'], '0')
        for value in ('2', '3', SECRET):
            with self.subTest(value=value):
                with self.assertRaises(self.runtime.PolicyError) as caught:
                    self.runtime.disable_coalescing({'STRATA_COALESCE_PREFILL': value})
                self.assertNotIn(value, str(caught.exception))


class PrepareTests(RuntimeTestCase):
    def test_prepare_records_total_and_preserves_result(self):
        _, service = self.install()
        service.forced_result = ([1] * 100, True, 200)
        ids, thinking, max_new = service.prepare([], None, {}, 200, cancel=threading.Event())
        self.assertEqual(len(ids), 100)
        self.assertTrue(thinking)
        self.assertEqual(max_new, 200)
        self.assertEqual(self.runtime._current_required(), 300)
        self.assertTrue(service.fit_max_tokens)
        self.assertEqual(service.model, 'inkling-2-mini')

    def test_official_fit_may_shorten_but_never_lengthen(self):
        _, service = self.install()
        service.forced_result = ([1] * 100, True, 99)
        _, _, max_new = service.prepare([], None, {}, 100, cancel=threading.Event())
        self.assertEqual(max_new, 99)
        service.forced_result = ([1] * 100, True, 101)
        with self.assertRaises(self.runtime.ContextLimitError) as caught:
            service.prepare([], None, {}, 100, cancel=threading.Event())
        self.assertIn('context_limit', str(caught.exception))
        self.assertIsNone(self.runtime._current_required())

    def test_max_tokens_above_the_whole_context_is_refused_before_official(self):
        _, service = self.install()
        service.prepare_raises = AssertionError('official prepare must not run')
        with self.assertRaises(self.runtime.ContextLimitError) as caught:
            service.prepare([], None, {}, 163841, cancel=threading.Event())
        self.assertIn('163840', str(caught.exception))
        self.assertIsNone(self.runtime._current_required())

    def test_short_eligible_reply_is_capped_to_the_short_window(self):
        _, service = self.install()
        # DSH sends max_tokens 128000; the official fit leaves it, the prompt is 40K.
        service.forced_result = ([1] * 40000, True, 123000)
        _, _, max_new = service.prepare([], None, {}, 128000, cancel=threading.Event())
        self.assertEqual(max_new, 65536 - 40000)
        self.assertEqual(self.runtime._current_required(), 65536)

    def test_long_request_keeps_the_long_window_budget(self):
        _, service = self.install()
        service.forced_result = ([1] * 60000, True, 100000)
        _, _, max_new = service.prepare([], None, {}, 100000, cancel=threading.Event())
        self.assertEqual(max_new, 100000)
        self.assertEqual(self.runtime._current_required(), 160000)

    def test_rendered_prompt_plus_reply_must_fit_global_context(self):
        _, service = self.install()
        service.forced_result = ([1] * 262000, True, 200)
        with self.assertRaises(self.runtime.ContextLimitError):
            service.prepare([], None, {}, 200, cancel=threading.Event())

    def test_absent_reply_budget_uses_official_positive_room(self):
        _, service = self.install()
        service.forced_result = ([1] * 100, True, 1234)
        _, _, max_new = service.prepare([], None, {}, None, cancel=threading.Event())
        self.assertEqual(max_new, 1234)
        self.assertEqual(self.runtime._current_required(), 1334)

    def test_zero_reply_budget_is_unlimited_but_never_nonpositive(self):
        _, service = self.install()
        service.forced_result = ([1] * 100, True, 0)
        with self.assertRaises(self.runtime.ContextLimitError):
            service.prepare([], None, {}, 0, cancel=threading.Event())


class SlotRoutingTests(RuntimeTestCase):
    def set_required(self, required):
        self.runtime._set_context(required)

    def test_four_short_requests_fill_four_slots(self):
        _, service = self.install()
        engine = service.engine
        chosen = []
        for _ in range(4):
            self.set_required(1100)
            slot = engine.pick_slot(list(range(1000)))
            self.assertIsNotNone(slot)
            chosen.append(slot)
            engine.slot_busy[slot] = True
            engine.slot_claims.add(slot)
        self.assertEqual(chosen, [1, 2, 3, 0])    # the long slot is the last resort

    def test_long_request_only_ever_uses_slot_zero(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_held[2] = list(range(200))
        self.set_required(LONG_ONLY)
        self.assertEqual(engine.pick_slot(list(range(200)) + [999]), 0)
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        self.assertIsNone(engine.pick_slot(list(range(LONG_ONLY))))
        self.assertFalse(engine.slot_busy[1] or engine.slot_busy[2] or engine.slot_busy[3])
        engine.slot_busy[0] = False
        engine.slot_claims.discard(0)
        self.assertEqual(engine.pick_slot(list(range(LONG_ONLY))), 0)

    def test_cached_short_prefix_stays_eligible(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_held[2] = [7, 8, 9]
        self.set_required(1000)
        self.assertEqual(engine.pick_slot([7, 8, 9, 10]), 2)

    def test_long_does_not_use_short_slots_even_with_a_prefix(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_held[2] = [7, 8, 9]
        self.set_required(LONG_ONLY)
        self.assertEqual(engine.pick_slot([7, 8, 9, 10]), 0)


    def test_one_long_and_three_short_affinity(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        self.set_required(LONG_ONLY)
        self.assertIsNone(engine.pick_slot(list(range(LONG_ONLY))))
        chosen = []
        for _ in range(3):
            self.set_required(1100)
            slot = engine.pick_slot(list(range(1000)))
            self.assertIn(slot, (1, 2, 3))
            chosen.append(slot)
            engine.slot_busy[slot] = True
            engine.slot_claims.add(slot)
        self.assertEqual(sorted(chosen), [1, 2, 3])

    def test_repeated_different_long_prompts_never_use_short_slots(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_held[3] = [1, 2, 3]
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        self.set_required(LONG_ONLY)
        for prompt in ([1, 2, 3, 4], list(range(LONG_ONLY)), [99] * LONG_ONLY):
            self.assertIsNone(engine.pick_slot(prompt))
        engine.slot_busy[0] = False
        engine.slot_claims.discard(0)
        self.assertEqual(engine.pick_slot(list(range(LONG_ONLY))), 0)


class RouteBudgetTests(RuntimeTestCase):
    def test_route_budget_on_the_default_split(self):
        policy = self.runtime.policy_from_env(CANDIDATE_ENV)
        route = self.runtime.route_budget
        self.assertEqual(route(policy, 40000, 128000), (25536, 65536))       # short, capped
        self.assertEqual(route(policy, 49152, 128000), (16384, 65536))       # boundary: reserve fits
        self.assertEqual(route(policy, 49153, 128000), (114687, 163840))     # long, capped to long room
        self.assertEqual(route(policy, 60000, 4096), (4096, 64096))          # small reply stays short
        self.assertEqual(route(policy, 100, 200), (200, 300))
        for prompt, reply in ((163840, 1), (0, 10), (10, 0)):
            with self.subTest(prompt=prompt, reply=reply):
                with self.assertRaises(self.runtime.ContextLimitError):
                    route(policy, prompt, reply)

    def test_route_budget_on_other_splits(self):
        legacy = self.runtime.policy_from_env(LEGACY_SPLIT_ENV)
        self.assertEqual(self.runtime.route_budget(legacy, 16000, 128000), (16768, 32768))
        self.assertEqual(self.runtime.route_budget(legacy, 20000, 128000), (128000, 148000))
        equal = self.runtime.policy_from_env({**CANDIDATE_ENV, 'MAX_CONTEXT': '90112',
                                              'STRATA_KV_SHORT_CONTEXT': '90112'})
        self.assertEqual(self.runtime.route_budget(equal, 60000, 128000), (30112, 90112))

    def test_agent_sessions_with_huge_max_tokens_spread_over_all_slots(self):
        server = fake_server(WireEngine, FakeService)
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        engine = server.Service(server.StrataEngine()).engine
        sessions = {}
        # first turns are cold: each reads alone and completes (BDONE keeps the prompt held)
        for token, prompt in ((1, 30000), (2, 40000), (3, 46000), (4, 20000)):
            ids = [token] * prompt
            request = engine.generate_batched(ids, 128000, {}, threading.Event())
            self.assertEqual(next(request), 'bgen-pp')
            slot = engine.events[-1][1]
            request.close()
            engine.slot_held[slot] = list(ids)
            sessions[token] = (slot, ids)
        self.assertEqual(sorted(slot for slot, _ in sessions.values()), [0, 1, 2, 3])
        # later turns are warm: all four run at once, each in its own conversation's slot
        requests = []
        for token, (slot, ids) in sessions.items():
            request = engine.generate_batched(ids + [9] * 500, 128000, {}, threading.Event())
            self.assertEqual(next(request), 'bgen-pp')
            self.assertEqual(engine.events[-1][1], slot)
            requests.append(request)
        self.assertNotIn('QUEUE', [event[0] for event in engine.events])
        for request in requests:
            request.close()

    def test_cold_reads_are_exclusive_and_waiting_cold_holds_new_warm_turns(self):
        server = fake_server(WireEngine, FakeService)
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        engine = server.Service(server.StrataEngine()).engine
        first = engine.generate_batched([1] * 30000, 128000, {}, threading.Event())
        self.assertEqual(next(first), 'bgen-pp')
        first_slot = engine.events[-1][1]
        second = engine.generate_batched([2] * 40000, 128000, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(second)                     # the first cold read is still reading
        self.assertEqual(engine.events[-1], ('QUEUE', 40000))
        engine.slot_live[first_slot]['state'] = 'decoding'
        second = engine.generate_batched([2] * 40000, 128000, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(second)                     # cold waits for the decoding slot to drain
        warm = engine.generate_batched([3] * 100, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(warm)                       # a cold prompt is waiting: new work holds back
        self.assertEqual(engine.events[-1], ('QUEUE', 100))
        first.close()                        # the first request completes
        retry = engine.generate_batched([2] * 40000, 128000, {}, threading.Event())
        self.assertEqual(next(retry), 'bgen-pp')
        self.assertEqual(engine.events[-1][0], 'BGEN')
        retry.close()

    def test_cold_request_starts_after_the_maximum_wait(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_busy[1] = True
        engine.slot_claims.add(1)
        engine.slot_live[1] = {'slot': 1, 'state': 'decoding', 'prompt_tokens': 900}
        self.runtime._set_context(31000)
        self.assertIsNone(engine.pick_slot([9] * 30000, patience_until=time.monotonic() + 5.0))
        waited_long = time.monotonic() + 5.0 - self.runtime.COLD_WAIT_MAX_S - 1.0
        self.assertIsNotNone(engine.pick_slot([9] * 30000, patience_until=waited_long))

    def test_drain_valve_counts_from_the_end_of_the_last_cold_read(self):
        _, service = self.install()
        engine = service.engine
        # slot 1 is reading a cold prompt; a cold request that arrived long ago polls
        engine.slot_busy[1] = True
        engine.slot_claims.add(1)
        engine.slot_live[1] = {'slot': 1, 'state': 'reading', 'prompt_tokens': 37000}
        engine._adapter_read_kind = {1: 'cold'}
        arrived_long_ago = time.monotonic() + 5.0 - self.runtime.COLD_WAIT_MAX_S - 30.0
        self.runtime._set_context(31000)
        self.assertIsNone(engine.pick_slot([9] * 30000, patience_until=arrived_long_ago))
        # slot 1's read ends (first token) and it decodes: the queued cold prompt
        # must still wait for it to drain - its long queue time is not drain time
        engine.slot_live[1]['state'] = 'decoding'
        self.assertIsNone(engine.pick_slot([9] * 30000, patience_until=arrived_long_ago))
        engine._adapter_cold_end -= self.runtime.COLD_WAIT_MAX_S + 1.0   # the drain took too long
        self.assertIsNotNone(engine.pick_slot([9] * 30000, patience_until=arrived_long_ago))

    def test_waiting_marker_expires(self):
        _, service = self.install()
        engine = service.engine
        engine._adapter_cold_waiting = time.monotonic()
        self.runtime._set_context(1100)
        self.assertIsNone(engine.pick_slot([7] * 1000))
        engine._adapter_cold_waiting = time.monotonic() - self.runtime.COLD_MARKER_TTL_S - 0.1
        self.assertIsNotNone(engine.pick_slot([7] * 1000))

    def test_warm_and_small_prompts_run_beside_a_warm_read_but_not_a_cold_one(self):
        _, service = self.install()
        engine = service.engine
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        engine.slot_live[0] = {'slot': 0, 'state': 'reading', 'prompt_tokens': 39000}
        engine._adapter_read_kind = {0: 'warm'}
        conversation = [5] * 30000
        engine.slot_held[2] = conversation[:29500]
        self.runtime._set_context(31000)
        self.assertEqual(engine.pick_slot(conversation), 2)          # warm: 500 new tokens
        self.runtime._set_context(1200)
        self.assertIsNotNone(engine.pick_slot([7] * 1000))            # small prompt
        self.runtime._set_context(31000)
        self.assertIsNone(engine.pick_slot([9] * 30000))              # big cold prompt waits for slot 0
        engine._adapter_cold_waiting = float('-inf')
        engine._adapter_read_kind = {0: 'cold'}                       # slot 0's read is a cold one
        self.assertIsNone(engine.pick_slot(conversation))            # even warm turns wait
        self.runtime._set_context(1200)
        self.assertIsNone(engine.pick_slot([7] * 1000))
        engine.slot_live[0]['state'] = 'decoding'
        self.runtime._set_context(31000)
        self.assertEqual(engine.pick_slot(conversation), 2)

    def test_the_legacy_split_funnels_the_same_sessions_into_slot_zero(self):
        server = fake_server(WireEngine, FakeService)
        self.runtime.install_hooks(server, self.runtime.policy_from_env(LEGACY_SPLIT_ENV))
        engine = server.Service(server.StrataEngine()).engine
        first = engine.generate_batched([1] * 30000, 128000, {}, threading.Event())
        self.assertEqual(next(first), 'bgen-pp')
        second = engine.generate_batched([2] * 40000, 128000, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(second)
        self.assertEqual(engine.events[-1], ('QUEUE', 40000))
        first.close()


class GeneratorGuardTests(RuntimeTestCase):
    def test_unexpected_preslot_is_released_before_bgen(self):
        _, service = self.install()
        self.runtime._set_context(100)
        cancel = threading.Event()
        cancel._strata_preslot = 1
        generator = service.engine.generate_batched([1] * 10, 20, {}, cancel)
        with self.assertRaises(self.runtime.RuntimeGuardError):
            next(generator)
        self.assertEqual(service.engine.released, [1])
        self.assertFalse(service.engine.slot_busy[1])
        self.assertEqual(service.engine.calls, [])
        self.assertEqual(self.runtime._current_required(), 100)

    def test_direct_generation_over_limit_is_rejected(self):
        _, service = self.install()
        with self.assertRaises(self.runtime.ContextLimitError):
            next(service.engine.generate_batched([1] * 262144, 1, {}, threading.Event()))

    def test_generator_context_is_restored_on_cancel_and_error(self):
        _, service = self.install()
        service.engine.failure = RuntimeError('engine failed')
        self.runtime._set_context(100)
        generator = service.engine.generate_batched([1] * 10, 20, {}, threading.Event())
        self.assertEqual(next(generator), 41)
        generator.close()
        self.assertEqual(self.runtime._current_required(), 100)

        self.runtime._set_context(100)
        generator = service.engine.generate_batched([1] * 10, 20, {}, threading.Event())
        with self.assertRaises(RuntimeError):
            list(generator)
        self.assertEqual(self.runtime._current_required(), 100)

    def test_run_scope_clears_context_after_iteration(self):
        _, service = self.install()
        service.forced_result = ([1] * 10, True, 20)
        service.prepare([], None, {}, 20, cancel=threading.Event())
        generator = service.run([1] * 10, True, None, 20, {}, threading.Event())
        self.assertEqual(next(generator), 41)
        generator.close()
        self.assertIsNone(self.runtime._current_required())


class HandlerTests(RuntimeTestCase):
    def handler(self, service):
        return self.server.make_handler(service)()

    def test_runtime_requires_auth_and_reports_configured_limits(self):
        self.server, service = self.install()
        handler = self.handler(service)
        handler.authorized = False
        handler.path = '/runtime'
        handler.do_GET()
        self.assertEqual(handler.responses[0][0], 401)
        self.assertEqual(handler.delegated, [])

        handler = self.handler(service)
        handler.path = '/runtime'
        handler.do_GET()
        status, payload = handler.responses[0]
        self.assertEqual(status, 200)
        self.assertEqual(payload['max_context'], 163840)
        self.assertEqual(payload['parallel'], 4)
        self.assertEqual(payload['slot_limits'], [163840, 65536, 65536, 65536])
        self.assertEqual(payload['native_patch'], 'bounded-kv-v1')
        self.assertTrue(payload['loaded'])
        self.assertNotIn(SECRET, json.dumps(payload))

    def test_runtime_is_503_when_not_loaded(self):
        self.server, service = self.install()
        service.loaded_value = False
        handler = self.handler(service)
        handler.path = '/runtime'
        handler.do_GET()
        status, payload = handler.responses[0]
        self.assertEqual(status, 503)
        self.assertFalse(payload['loaded'])

    def test_slots_uses_role_limits_and_truthful_state(self):
        self.server, service = self.install()
        service.engine.view = [
            {'slot': 0, 'state': 'decoding', 'prompt_tokens': 50000},
            {'slot': 1, 'state': 'reading', 'prompt_tokens': 20000},
            {'slot': 2, 'state': 'idle', 'prompt_tokens': 0, 'held_tokens': 1234},
            {'slot': 3, 'state': 'idle', 'held_tokens': 0},
        ]
        handler = self.handler(service)
        handler.path = '/slots'
        handler.do_GET()
        status, payload = handler.responses[0]
        self.assertEqual(status, 200)
        self.assertEqual([item['id'] for item in payload], [0, 1, 2, 3])
        self.assertEqual([item['n_ctx'] for item in payload],
                         [163840, 65536, 65536, 65536])
        self.assertEqual([item['is_processing'] for item in payload],
                         [True, True, False, False])
        self.assertEqual([item['n_prompt_tokens'] for item in payload],
                         [50000, 20000, 1234, 0])
        self.assertEqual(set(payload[0]), {'id', 'n_ctx', 'is_processing',
                                           'n_prompt_tokens'})

    def test_slots_is_empty_when_not_loaded(self):
        self.server, service = self.install()
        service.loaded_value = False
        handler = self.handler(service)
        handler.path = '/slots'
        handler.do_GET()
        self.assertEqual(handler.responses, [(200, [])])

    def test_other_routes_are_delegated_and_health_stays_upstream(self):
        self.server, service = self.install()
        service.loaded_value = False
        handler = self.handler(service)
        for path in ('/health', '/props', '/v1/models', '/unknown'):
            handler.path = path
            handler.do_GET()
        self.assertEqual(handler.delegated,
                         ['/health', '/props', '/v1/models', '/unknown'])
        self.assertEqual(handler.responses, [])


class SourceShapeTests(RuntimeTestCase):
    def wire(self):
        server = fake_server(WireEngine, FakeService)
        policy = self.runtime.policy_from_env(CANDIDATE_ENV)
        self.runtime.install_hooks(server, policy)
        service = server.Service(server.StrataEngine())
        return server, service

    def test_source_emitter_would_choose_gen_without_the_hook(self):
        raw = WireEngine()
        request = raw.generate_batched([1] * 100, 100, {}, threading.Event())
        self.assertEqual(next(request), 'gen-pp')
        self.assertEqual(raw.events[1], ('GEN', 100))
        request.close()

    def test_short_side_request_keeps_a_long_chat_in_slot_zero(self):
        _, service = self.wire()
        engine = service.engine
        engine.slot_held[0] = [1] * 3000
        engine.slot_used[0] = time.time()
        self.runtime._set_context(1000)
        self.assertNotEqual(engine.pick_slot([9] * 10), 0)

    def test_drafter_preference_for_slot_zero_is_preserved(self):
        _, service = self.wire()
        engine = service.engine
        engine.drafter_in_slot_zero = lambda: True
        engine.slot_held[2] = [1, 2, 3]
        self.runtime._set_context(1000)
        self.assertEqual(engine.pick_slot([1, 2, 3, 4]), 0)

    def test_inkling_route_hook_forces_bgen_without_claiming_a_slot(self):
        _, service = self.wire()
        engine = service.engine
        raw_route = engine._inkling_route([1] * 100)
        self.assertNotEqual(raw_route, 0)   # the installed hook, from this module
        busy = list(engine.slot_busy)
        claims = set(engine.slot_claims)
        self.assertNotEqual(engine._inkling_route([1] * 40000), 0)
        self.assertEqual(engine.slot_busy, busy)
        self.assertEqual(engine.slot_claims, claims)

    def test_pick_slot_accepts_patience_until_and_waits_for_own_slot(self):
        _, service = self.wire()
        engine = service.engine
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        engine.slot_prompt[0] = [1, 2, 3]
        self.runtime._set_context(1000)
        prompt = [1, 2, 3, 4]
        self.assertIsNone(engine.pick_slot(prompt, patience_until=time.monotonic() + 5.0))
        self.assertIn(engine.pick_slot(prompt, patience_until=time.monotonic() - 1.0),
                      (1, 2, 3))
        self.assertIn(engine.pick_slot(prompt), (1, 2, 3))

    def test_first_fresh_text_request_emits_bgen_not_solo_gen(self):
        _, service = self.wire()
        engine = service.engine
        self.runtime._set_context(100000)
        long_request = engine.generate_batched([1] * 1000, 5000, {}, threading.Event())
        self.assertEqual(next(long_request), 'bgen-pp')
        self.assertEqual(engine.events[0], ('start', 1000))
        self.assertEqual(engine.events[1], ('BGEN', 1, 1000))
        self.assertNotIn('GEN', [event[0] for event in engine.events])
        self.assertEqual(engine._may_go_solo(1000, 0, None), False)
        self.assertTrue(engine._turn_in_slot([1]))
        long_request.close()

    def test_cold_long_read_holds_short_bgens_until_its_first_token(self):
        _, service = self.wire()
        engine = service.engine
        long_request = engine.generate_batched([1] * LONG_ONLY, 5000, {}, threading.Event())
        self.assertEqual(next(long_request), 'bgen-pp')
        self.assertEqual(engine.events[-1], ('BGEN', 0, LONG_ONLY))
        waiting = engine.generate_batched([2] * 100, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(waiting)                      # the cold read has the engine to itself
        self.assertEqual(engine.events[-1], ('QUEUE', 100))
        engine.slot_live[0]['state'] = 'decoding'
        shorts = []
        for _ in range(3):
            short = engine.generate_batched([2] * 100, 100, {}, threading.Event())
            self.assertEqual(next(short), 'bgen-pp')
            shorts.append(short)
        begins = [event for event in engine.events if event[0] == 'BGEN']
        self.assertEqual(begins, [('BGEN', 0, LONG_ONLY), ('BGEN', 1, 100),
                                  ('BGEN', 2, 100), ('BGEN', 3, 100)])
        self.assertNotIn('GEN', [event[0] for event in engine.events])
        for short in shorts:
            short.close()
        long_request.close()
        self.assertEqual(engine.slot_busy, [False, False, False, False])

    def test_warm_long_read_does_not_hold_short_bgens(self):
        _, service = self.wire()
        engine = service.engine
        conversation = [1] * LONG_ONLY
        engine.slot_held[0] = conversation[:-500]     # slot 0 holds the conversation
        long_request = engine.generate_batched(conversation, 5000, {}, threading.Event())
        self.assertEqual(next(long_request), 'bgen-pp')
        shorts = []
        for _ in range(3):
            short = engine.generate_batched([2] * 100, 100, {}, threading.Event())
            self.assertEqual(next(short), 'bgen-pp')
            shorts.append(short)
        begins = [event for event in engine.events if event[0] == 'BGEN']
        self.assertEqual(begins, [('BGEN', 0, LONG_ONLY), ('BGEN', 1, 100),
                                  ('BGEN', 2, 100), ('BGEN', 3, 100)])
        for short in shorts:
            short.close()
        long_request.close()

    def test_engine_contract_requires_four_slots_and_slot_read(self):
        server, service = self.wire()
        engine = server.StrataEngine()
        engine.batch = 2
        with self.assertRaises(RuntimeError):
            server.Service(engine)
        engine = server.StrataEngine()
        engine.info = {'batch_slots': 4, 'slot_read': 0}
        with self.assertRaises(RuntimeError):
            server.Service(engine)
        engine = server.StrataEngine()
        engine.info = {}
        with self.assertRaises(RuntimeError):
            server.Service(engine)
        engine = server.StrataEngine()
        engine.info = {'batch_slots': 4, 'slot_read': 1}
        self.assertEqual(server.Service(engine).model, 'inkling-2-mini')

    def test_wrong_configured_alias_fails_closed(self):
        server, _ = self.wire()
        engine = server.StrataEngine()
        with self.assertRaises(RuntimeError):
            server.Service(engine, model_name='other-alias')

    def test_multimodal_generation_and_prepare_are_rejected(self):
        _, service = self.wire()
        self.runtime._set_context(100)
        for kwargs in ({'embeddings': 'image.bin'},
                       {'sampling': {'strata_inkling_images': ['image.bin']}},
                       {'sampling': {'strata_hy4_images': ['image.bin']}},
                       {'sampling': {'image': 'image.bin'}}):
            with self.subTest(kwargs=sorted(kwargs)):
                args = {'ids': [1] * 10, 'max_new': 20, 'sampling': {}, 'cancel': threading.Event()}
                args.update(kwargs)
                with self.assertRaises(self.runtime.MultimodalUnsupportedError):
                    next(service.engine.generate_batched(**args))
        self.assertEqual(service.engine.events, [])
        for name, value in (('path', '/tmp/fixture-embedding'),
                            ('inkling', ['/tmp/fixture-image.png']),
                            ('hy4', ['/tmp/fixture-image.png'])):
            with self.subTest(embedding=name):
                setattr(service.embeddings, name, value)
                with self.assertRaises(self.runtime.MultimodalUnsupportedError):
                    service.prepare([], None, {}, 20, cancel=threading.Event())
                self.assertIsNone(getattr(service.embeddings, name))


class GeneratorContextTests(RuntimeTestCase):
    def wire(self):
        server = fake_server(WireEngine, FakeService)
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        return server.Service(server.StrataEngine())

    def test_changed_long_generate_is_never_routed_to_a_short_slot(self):
        service = self.wire()
        engine = service.engine
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        self.runtime._set_context(1000)
        request = engine.generate_batched([1] * LONG_ONLY, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(request)
        self.assertEqual(engine.events[-1][0], 'QUEUE')
        self.assertEqual([event for event in engine.events if event[0] == 'BGEN'], [])
        self.assertEqual(self.runtime._current_required(), 1000)

    def test_changed_long_generate_uses_slot_zero_when_free(self):
        service = self.wire()
        engine = service.engine
        self.runtime._set_context(1000)
        request = engine.generate_batched([1] * LONG_ONLY, 100, {}, threading.Event())
        self.assertEqual(next(request), 'bgen-pp')
        self.assertEqual([event for event in engine.events if event[0] == 'BGEN'],
                         [('BGEN', 0, LONG_ONLY)])
        request.close()

    def test_changed_generate_over_global_is_rejected_even_with_small_context(self):
        service = self.wire()
        self.runtime._set_context(1000)
        request = service.engine.generate_batched([1] * 262144, 1, {}, threading.Event())
        with self.assertRaises(self.runtime.ContextLimitError):
            next(request)
        self.assertEqual(service.engine.events, [])
        self.assertEqual(self.runtime._current_required(), 1000)

    def test_service_run_changed_generate_is_routed_by_its_actual_need(self):
        server = fake_server(WireEngine, ChangedRunService)
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        service = server.Service(server.StrataEngine())
        service.engine.slot_busy[0] = True
        service.engine.slot_claims.add(0)
        service.forced_result = ([1] * 1000, True, 100)
        service.prepare([], None, {}, 100, cancel=threading.Event())
        self.assertEqual(self.runtime._current_required(), 1100)
        request = service.run([1] * 1000, True, None, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(request)
        self.assertEqual(service.engine.events[-1][0], 'QUEUE')
        self.assertEqual([event for event in service.engine.events if event[0] == 'BGEN'], [])
        self.assertIsNone(self.runtime._current_required())

    def test_generator_context_is_scoped_and_restored(self):
        service = self.wire()
        engine = service.engine
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)
        self.runtime._clear_context()
        request = engine.generate_batched([1] * LONG_ONLY, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(request)
        self.assertIsNone(self.runtime._current_required())
        self.runtime._set_context(1000)
        request = engine.generate_batched([1] * LONG_ONLY, 100, {}, threading.Event())
        with self.assertRaises(StopIteration):
            next(request)
        self.assertEqual(self.runtime._current_required(), 1000)


class AdminBlockTests(RuntimeTestCase):
    def handler(self, service):
        return self.server.make_handler(service)()

    def test_mutating_admin_routes_are_denied_before_base(self):
        self.server, service = self.install()
        for path in ('/settings', '/config', '/mcp', '/load', '/unload',
                     '/v1/load', '/v1/unload', '/v1/vram', '/slots/0',
                     '/slots/0?action=save', '/v1/vram?x=1'):
            with self.subTest(path=path):
                handler = self.handler(service)
                handler.path = path
                handler.do_POST()
                self.assertEqual(handler.responses[0][0], 403)
                self.assertEqual(handler.post_delegated, [])
                self.assertFalse(handler.body_read)
                self.assertTrue(handler.close_connection)
                self.assertNotIn(SECRET, json.dumps(handler.responses[0][1]))

    def test_admin_denial_requires_auth_first(self):
        self.server, service = self.install()
        for method, path in (('POST', '/settings'), ('POST', '/v1/vram'),
                             ('GET', '/config'), ('GET', '/mcp'),
                             ('GET', '/settings'), ('GET', '/')):
            with self.subTest(method=method, path=path):
                handler = self.handler(service)
                handler.authorized = False
                handler.path = path
                getattr(handler, 'do_' + method)()
                self.assertEqual(handler.responses[0][0], 401)
                self.assertEqual(handler.delegated, [])
                self.assertEqual(handler.post_delegated, [])

    def test_private_admin_documents_are_not_exposed(self):
        self.server, service = self.install()
        for path in ('/', '/settings', '/config', '/mcp', '/api-monitor',
                     '/api/requests', '/api/expert-heat'):
            with self.subTest(path=path):
                handler = self.handler(service)
                handler.path = path
                handler.do_GET()
                self.assertEqual(handler.responses[0][0], 403)
                self.assertEqual(handler.delegated, [])

    def test_normal_api_routes_still_delegate(self):
        self.server, service = self.install()
        for path in ('/v1/chat/completions', '/v1/messages',
                     '/v1/messages/count_tokens', '/v1/responses',
                     '/v1/v1/messages', '/v1/v1/messages/count_tokens'):
            with self.subTest(path=path):
                handler = self.handler(service)
                handler.path = path
                handler.do_POST()
                self.assertEqual(handler.post_delegated, [path])
                self.assertEqual(handler.responses, [])
        for path in ('/health', '/props', '/v1/models', '/metrics', '/status'):
            with self.subTest(path=path):
                handler = self.handler(service)
                handler.path = path
                handler.do_GET()
                self.assertEqual(handler.delegated, [path])
                self.assertEqual(handler.responses, [])


class LoopbackHTTPTests(RuntimeTestCase):
    def make_base(self, service):
        class Base(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.0'
            timeout = 5

            def log_message(self, *args):
                pass

            def _authorized(self):
                if not service.api_key:
                    return True
                if self.headers.get('Authorization', '') == f'Bearer {service.api_key}':
                    return True
                self._json(401, {'error': {'type': 'authentication_error',
                                           'message': 'missing or wrong API key'}})
                return False

            def _json(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                service.base_get.append(self.path)
                self._json(200, {'base': self.path})

            def do_POST(self):
                length = int(self.headers.get('Content-Length') or 0)
                if length:
                    self.rfile.read(length)
                service.base_post.append(self.path)
                self._json(200, {'base_post': self.path})

        return Base

    def start(self):
        server = fake_server()
        server.make_handler = self.make_base
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        service = server.Service(server.StrataEngine())
        service.api_key = 'fixture-key'
        service.base_get = []
        service.base_post = []
        handler = server.make_handler(service)
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f'http://127.0.0.1:{httpd.server_address[1]}'
        return service

    def request(self, method, path, body=None, key=None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {'Content-Type': 'application/json'}
        if key is not None:
            headers['Authorization'] = f'Bearer {key}'
        request = urllib.request.Request(self.url + path, data=data, headers=headers,
                                         method=method)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                return error.code, json.loads(error.read())
            finally:
                error.close()

    def test_http_admin_auth_runtime_and_normal_routes(self):
        service = self.start()
        self.assertEqual(self.request('GET', '/runtime')[0], 401)
        self.assertEqual(self.request('GET', '/runtime', key='wrong')[0], 401)
        status, payload = self.request('GET', '/runtime', key='fixture-key')
        self.assertEqual(status, 200)
        self.assertEqual(set(payload), {
            'schema_version', 'engine', 'context_mode', 'max_context', 'parallel',
            'kv_token_budget', 'short_context', 'long_slot', 'slot_limits',
            'strict_device', 'preallocated', 'native_patch', 'loaded'})
        self.assertEqual(payload['slot_limits'], [163840, 65536, 65536, 65536])
        for admin in ('/settings', '/config', '/mcp', '/api-monitor',
                      '/api/requests', '/api/expert-heat'):
            with self.subTest(admin=admin):
                self.assertEqual(self.request('GET', admin, key='fixture-key')[0], 403)
        self.assertEqual(service.base_get, [])
        self.assertEqual(self.request('POST', '/v1/vram', {'reserve_mib': 0},
                                      key='fixture-key')[0], 403)
        self.assertEqual(service.base_post, [])
        tools = [{'type': 'function', 'function': {'name': 'fixture'}}]
        self.assertEqual(self.request('POST', '/v1/chat/completions',
                                      {'tools': tools, 'strata_mcp': True},
                                      key='fixture-key')[0], 200)
        self.assertEqual(service.base_post, ['/v1/chat/completions'])
        self.assertEqual(self.request('GET', '/health', key='fixture-key')[0], 200)
        self.assertEqual(service.base_get, ['/health'])
        status, slots = self.request('GET', '/slots', key='fixture-key')
        self.assertEqual(status, 200)
        self.assertEqual([slot['n_ctx'] for slot in slots],
                         [163840, 65536, 65536, 65536])
        service.loaded_value = False
        self.assertEqual(self.request('GET', '/runtime', key='fixture-key')[0], 503)
        self.assertEqual(self.request('GET', '/slots', key='fixture-key'), (200, []))


class FakeSubprocess:
    DEVNULL = -3
    PIPE = -1
    STDOUT = -2

    class TimeoutExpired(Exception):
        pass

    def __init__(self):
        self.calls = []
        self.run_marker = object()
        self.run = self.run_marker

    def Popen(self, args, *pargs, **kwargs):
        self.calls.append((list(args), dict(kwargs)))
        return 'child-process'


def stderr_server():
    server = fake_server()
    real = FakeSubprocess()
    lifeline = types.SimpleNamespace(subprocess=real)

    def lifeline_popen(args, role='engine', **kwargs):
        return lifeline.subprocess.Popen(args, **kwargs)

    lifeline.popen = lifeline_popen
    server.subprocess = real
    server.lifeline = lifeline

    def server_popen(what, args, role='engine', **kwargs):
        return lifeline.popen(args, role=role, **kwargs)

    server.popen = server_popen
    return server, real


class NativeStderrTests(RuntimeTestCase):
    def test_proxy_remaps_only_native_devnull_and_forwards_everything_else(self):
        real = FakeSubprocess()
        target = io.StringIO()
        proxy = self.runtime._NativeStderrProxy(real, target=target)
        self.assertEqual(proxy.DEVNULL, real.DEVNULL)
        self.assertEqual(proxy.PIPE, real.PIPE)
        self.assertIs(proxy.run, real.run)
        child = proxy.Popen([str(self.runtime.NATIVE_BIN), '--serve'],
                            stdin=real.PIPE, stdout=real.PIPE, stderr=real.DEVNULL,
                            text=True, encoding='utf-8', errors='replace', bufsize=1,
                            env={'A': 'B'})
        self.assertEqual(child, 'child-process')
        args, kwargs = real.calls[-1]
        self.assertEqual(args, [str(self.runtime.NATIVE_BIN), '--serve'])
        self.assertIs(kwargs['stderr'], target)
        self.assertEqual(kwargs['stdin'], real.PIPE)
        self.assertEqual(kwargs['stdout'], real.PIPE)
        self.assertEqual(kwargs['env'], {'A': 'B'})
        self.assertTrue(kwargs['text'])
        self.assertEqual(kwargs['encoding'], 'utf-8')
        self.assertEqual(kwargs['errors'], 'replace')
        self.assertEqual(kwargs['bufsize'], 1)
        self.assertEqual(target.getvalue(), '')

        proxy.Popen(['/usr/bin/python3', '-c', 'pass'], stderr=real.DEVNULL)
        self.assertEqual(real.calls[-1][1]['stderr'], real.DEVNULL)

        log = io.StringIO()
        proxy.Popen([str(self.runtime.NATIVE_BIN), '--serve'], stderr=log)
        self.assertIs(real.calls[-1][1]['stderr'], log)

        proxy.Popen([str(self.runtime.NATIVE_BIN), '--serve'], stderr=None)
        self.assertIsNone(real.calls[-1][1]['stderr'])

    def test_install_replaces_only_module_references_and_preserves_global(self):
        server, real = stderr_server()
        before = real_subprocess.Popen
        self.runtime.install_hooks(server, self.runtime.policy_from_env(CANDIDATE_ENV))
        self.assertIsInstance(server.subprocess, self.runtime._NativeStderrProxy)
        self.assertIs(server.lifeline.subprocess, server.subprocess)
        self.assertIs(real_subprocess.Popen, before)
        self.assertIs(sys.modules['subprocess'], real_subprocess)

        target = io.StringIO()
        env = {'A': 'B', 'STRATA_API_KEY': 'fixture-key'}
        with mock.patch.object(sys, 'stderr', target):
            child = server.popen('engine', [str(self.runtime.NATIVE_BIN), '--serve'],
                                 stdin=real.PIPE, stdout=real.PIPE, stderr=real.DEVNULL,
                                 text=True, env=env)
        self.assertEqual(child, 'child-process')
        args, kwargs = real.calls[-1]
        self.assertEqual(args[0], str(self.runtime.NATIVE_BIN))
        self.assertIs(kwargs['stderr'], target)
        self.assertIs(kwargs['env'], env)
        self.assertEqual(kwargs['env'], {'A': 'B', 'STRATA_API_KEY': 'fixture-key'})
        self.assertEqual(target.getvalue(), '')

        server.popen('other', ['/usr/bin/python3', '-c', 'pass'], stderr=real.DEVNULL)
        self.assertEqual(real.calls[-1][1]['stderr'], real.DEVNULL)

        log = io.StringIO()
        server.popen('engine', [str(self.runtime.NATIVE_BIN), '--serve'], stderr=log)
        self.assertIs(real.calls[-1][1]['stderr'], log)


NEW_SOURCE = (ROOT / '.generated' / 'strata-update-check' / 'src-4560d03'
              / 'terminal')
PACKAGED_PYTHON = (ROOT / '.generated' / 'strata-serving-inputs' / 'control'
                   / 'python' / 'bin' / 'python3')


@unittest.skipUnless(NEW_SOURCE.is_dir() and PACKAGED_PYTHON.is_file(),
                     '0.1.70 source snapshot or packaged Python is not present')
class Official0170ProbeTests(unittest.TestCase):
    def test_hooks_install_on_the_public_0_1_70_source(self):
        probe = f"""
import importlib.util, inspect, os, subprocess as real, sys
sys.path.insert(0, os.getcwd())
import serve.server as server
spec = importlib.util.spec_from_file_location(
    'inkling_strata_runtime_0170_probe', {str(RUNTIME)!r})
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
policy = runtime.policy_from_env({{
    'MAX_CONTEXT': '163840', 'PARALLEL': '4',
    'STRATA_KV_TOKEN_BUDGET': '360448', 'STRATA_KV_SHORT_CONTEXT': '65536',
    'STRATA_KV_LONG_SLOT': '0', 'STRATA_KV_STRICT_DEVICE': '1',
    'STRATA_KV_PREALLOCATE': '1',
}})
assert list(inspect.signature(server.Service.prepare).parameters) == ['self', 'messages', 'tools', 'kwargs', 'max_new', 'force', 'req', 'cancel']
assert list(inspect.signature(server.Service.run).parameters) == ['self', 'ids', 'thinking', 'tools', 'max_new', 'sampling', 'cancel', 'force', 'declared_only', 'deferred']
assert list(inspect.signature(server.StrataEngine.generate_batched).parameters) == ['self', 'ids', 'max_new', 'sampling', 'cancel', 'embeddings']
assert 'patience_until' in inspect.signature(server.StrataEngine.pick_slot).parameters
assert hasattr(server.StrataEngine, '_inkling_route')
before = real.Popen
runtime.install_hooks(server, policy)
assert server._inkling_strata_installed
assert 'patience_until' in str(inspect.signature(server.StrataEngine.pick_slot))
assert server.StrataEngine._inkling_route(None, [1] * 100) != 0
assert type(server.subprocess).__name__ == '_NativeStderrProxy'
assert server.lifeline.subprocess is server.subprocess
assert real.Popen is before
assert len(runtime.runtime_descriptor(policy, True)) == 13
print('probe-ok')
"""
        result = real_subprocess.run(
            [str(PACKAGED_PYTHON), '-c', probe], cwd=str(NEW_SOURCE),
            text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('probe-ok', result.stdout)


class NativeAndMainTests(RuntimeTestCase):
    def test_native_version_marker_is_checked_without_gpu(self):
        completed = mock.Mock(returncode=0, stdout='strata-inkling 0.2.20\nkv_budget_patch=1\n', stderr='')
        with mock.patch.object(self.runtime.subprocess, 'run', return_value=completed) as run:
            self.runtime.check_native_version()
        self.assertEqual(run.call_args[0][0], [str(self.runtime.NATIVE_BIN), '--version'])
        self.assertEqual(run.call_args[1]['timeout'], 10)

    def test_missing_native_marker_refuses_start(self):
        completed = mock.Mock(returncode=0, stdout='strata-inkling 0.2.20\n', stderr='')
        with mock.patch.object(self.runtime.subprocess, 'run', return_value=completed):
            with self.assertRaises(self.runtime.NativeCheckError) as caught:
                self.runtime.check_native_version()
        self.assertIn('kv_budget_patch=1', str(caught.exception))

    def test_native_check_failure_is_redacted(self):
        with mock.patch.object(self.runtime.subprocess, 'run', side_effect=OSError(SECRET)):
            with self.assertRaises(self.runtime.NativeCheckError) as caught:
                self.runtime.check_native_version()
        self.assertNotIn(SECRET, str(caught.exception))

    def main_env(self):
        return {
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
            'STRATA_KV_PREALLOCATE': '1',
            'MAX_CONTEXT': '262144',
            'PARALLEL': '4',
            'STRATA_API_KEY': SECRET,
        }

    def test_main_checks_native_then_forwards_argv_to_official_main(self):
        server = fake_server()
        with mock.patch.dict(os.environ, self.main_env(), clear=True), \
                mock.patch.object(self.runtime, 'check_native_version') as check, \
                mock.patch.object(self.runtime, 'import_official_server', return_value=server):
            code = self.runtime.main(['--engine', 'strata', '--config', '/run/strata/server.json',
                                      '--host', '0.0.0.0', '--port', '8080',
                                      '--no-fit-max-tokens'])
            self.assertEqual(os.environ['STRATA_COALESCE_PREFILL'], '0')
        self.assertEqual(code, 0)
        check.assert_called_once_with()
        self.assertEqual(server.main_calls, [['--engine', 'strata', '--config',
                                              '/run/strata/server.json', '--host', '0.0.0.0',
                                              '--port', '8080', '--no-fit-max-tokens']])
        self.assertNotIn(SECRET, json.dumps(server.main_calls))

    def test_main_refuses_missing_marker_before_official_main(self):
        server = fake_server()
        with mock.patch.dict(os.environ, self.main_env(), clear=True), \
                mock.patch.object(self.runtime, 'check_native_version',
                                  side_effect=self.runtime.NativeCheckError('missing')), \
                mock.patch.object(self.runtime, 'import_official_server', return_value=server):
            with mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                code = self.runtime.main(['--engine', 'strata'])
        self.assertEqual(code, 2)
        self.assertEqual(server.main_calls, [])
        self.assertNotIn(SECRET, err.getvalue())

    def test_main_rejects_invalid_policy_redacted_and_never_calls_official(self):
        server = fake_server()
        env = self.main_env()
        env['MAX_CONTEXT'] = SECRET
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(self.runtime, 'import_official_server', return_value=server):
            with mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                code = self.runtime.main([])
        self.assertEqual(code, 2)
        self.assertEqual(server.main_calls, [])
        self.assertNotIn(SECRET, err.getvalue())

    def test_official_main_keyword_only_argv_is_supported(self):
        server = fake_server()
        seen = []

        def main(*, argv=None):
            seen.append(list(argv))
            return 0

        server.main = main
        with mock.patch.dict(os.environ, self.main_env(), clear=True), \
                mock.patch.object(self.runtime, 'check_native_version'), \
                mock.patch.object(self.runtime, 'import_official_server', return_value=server):
            code = self.runtime.main(['--engine', 'strata'])
        self.assertEqual(code, 0)
        self.assertEqual(seen, [['--engine', 'strata']])

    def test_official_main_without_argv_gets_sys_argv_temporarily(self):
        server = fake_server()
        seen = []
        server.main = lambda: seen.append(list(sys.argv)) or 0
        with mock.patch.dict(os.environ, self.main_env(), clear=True), \
                mock.patch.object(self.runtime, 'check_native_version'), \
                mock.patch.object(self.runtime, 'import_official_server', return_value=server):
            code = self.runtime.main(['--engine', 'strata'])
        self.assertEqual(code, 0)
        self.assertEqual(seen[0][1:], ['--engine', 'strata'])
        self.assertNotEqual(sys.argv[1:], ['--engine', 'strata'])


if __name__ == '__main__':
    unittest.main()
