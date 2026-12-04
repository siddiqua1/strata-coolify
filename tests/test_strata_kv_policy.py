"""Focused CPU checks for the scoped Strata 0.1.70 bounded-KV patch.

The native HIP binary cannot be built or run without a GPU/ROCm SDK, so these
tests exercise the pure policy header, verify the patch applies to the pinned
source archive, and audit the build recipe. Nothing here starts Docker, a GPU,
or an inference process.
"""
from __future__ import annotations

import atexit
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / 'native' / 'strata-kv-policy.hpp'
PATCH = ROOT / 'patches' / 'strata-0.1.70-bounded-kv.patch'
OLD_PATCH = ROOT / 'patches' / 'strata-0.1.66-bounded-kv.patch'
DOCKERFILE = ROOT / 'Dockerfile.inkling-strata-engine'
DOCS = ROOT / 'docs' / 'strata-kv-build.md'

SOURCE_ROOT = ROOT / '.generated' / 'strata-engine-src' / 'src-4560d03'
SOURCE_ARCHIVE = ROOT / '.generated' / 'strata-engine-src' / 'strata-4560d03.tar.gz'

PINNED_COMMIT = '4560d03793482ef367294cfbd86a4df8d5679e72'
SOURCE_ARCHIVE_SHA256 = '218fbc70f96f74e404d4597647d5d9405b7ce8f40590965bee11d7d915888d9f'
PATCHED_FILES = {
    'engine/src/inkling2/ink_main.cpp':
        '399dadf941846f4ef19bde797391aaf042c1e804bec2df904340af160925c52c',
    'engine/src/inkling2/hip/ink_hip_backend.hip.cpp':
        '30c810166a6efaddbb8f8d98d15590cd2fc303b4aa8d5bcef22d899077fad60b',
    'engine/src/inkling2/hip/CMakeLists.txt':
        '6ebe67c4bced93601b085b16548ff745c16efaec96656e4940a3c3e7f10d65ca',
}
ROCM_IMAGE = 'rocm/dev-ubuntu-24.04:7.2.4-complete@sha256:92f309c51b52cef8762867848f1529dee821624f23cd5df38455e819538f762f'

ENV_KEYS = (
    'STRATA_KV_TOKEN_BUDGET',
    'STRATA_KV_SHORT_CONTEXT',
    'STRATA_KV_LONG_SLOT',
    'STRATA_KV_STRICT_DEVICE',
    'STRATA_KV_PREALLOCATE',
)

# The header is deliberately standalone; this harness is the only test source.
HARNESS = r'''
#include "native/strata-kv-policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

using ink_kv_budget::Policy;

static Policy policy_32k() {
    Policy p;
    p.enabled = true;
    p.strict_device = true;
    p.preallocate = true;
    p.parallel = 4;
    p.long_slot = 0;
    p.max_ctx = 262144;
    p.short_ctx = 32768;
    p.budget_tokens = 360448;
    p.budget_pages = 5632;
    p.long_pages = 4096;
    p.short_pages = 512;
    p.required_pages = 5632;
    p.global_cap_pages = 5632;
    return p;
}

static int policy_mode(int argc, char** argv) {
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 262144;
    const int parallel = argc > 3 ? std::atoi(argv[3]) : 4;
    Policy p;
    std::string err;
    if (!Policy::from_env(ctx, parallel, p, err)) {
        std::printf("ERR %s\n", err.c_str());
        return 0;
    }
    std::printf("OK enabled=%d strict=%d prealloc=%d budget_tokens=%d budget_pages=%d "
                "parallel=%d long_slot=%d max_ctx=%d short_ctx=%d long_pages=%d "
                "short_pages=%d required_pages=%d global_cap_pages=%d "
                "force_spill=%d host_fallback=%d\n",
                (int)p.enabled, (int)p.strict_device, (int)p.preallocate,
                p.budget_tokens, p.budget_pages, p.parallel, p.long_slot,
                p.max_ctx, p.short_ctx, p.long_pages, p.short_pages,
                p.required_pages, p.global_cap_pages,
                (int)ink_kv_budget::force_spill_allowed(p),
                (int)ink_kv_budget::host_fallback_allowed(p));
    std::printf("SUMMARY %s\n", p.summary().c_str());
    std::printf("MARKER %s\n", ink_kv_budget::version_marker());
    return 0;
}

#define CHECK(cond, name) do { if (!(cond)) { std::printf("FAIL %s\n", name); return 1; } } while (0)

static int selftest() {
    Policy off;
    CHECK(!off.enabled, "default-disabled");
    CHECK(ink_kv_budget::effective_max_pages(off, 4097, 16384) == 16384,
          "default-effective-max");
    CHECK(ink_kv_budget::planned_growth_pages(off, 4096, 4097, 16384, 0) == 8192,
          "default-growth-doubles");
    CHECK(ink_kv_budget::prealloc_pages(off, 16384) == 0, "default-no-prealloc");
    CHECK(ink_kv_budget::host_fallback_allowed(off), "default-host-fallback");

    const Policy p = policy_32k();
    CHECK(p.global_cap_pages == 5632, "cap-5632");
    CHECK(p.required_pages == 5632, "required-5632");
    CHECK(ink_kv_budget::role_pages(p, 0) == 4096, "long-role-pages");
    CHECK(ink_kv_budget::role_pages(p, 1) == 512, "short-role-pages");
    CHECK(ink_kv_budget::role_pages(p, 3) == 512, "short-role-pages-3");
    CHECK(ink_kv_budget::planned_growth_pages(p, 4096, 4097, 16384, 0) == 5632,
          "bounded-doubling-clamps-5632-not-8192");
    CHECK(ink_kv_budget::planned_growth_pages(p, 5600, 5601, 16384, 0) == 5632,
          "bounded-high-clamp");
    CHECK(ink_kv_budget::planned_growth_pages(p, 5600, 5601, 16384, 32) == 5632,
          "bounded-step-clamp");
    CHECK(ink_kv_budget::planned_growth_pages(p, 5632, 5633, 16384, 0) == -1,
          "refuse-over-cap");
    CHECK(ink_kv_budget::effective_max_pages(p, 1, 16384) == 5632,
          "bounded-effective-max");
    CHECK(ink_kv_budget::prealloc_pages(p, 4 * 24) == 96, "swa-prealloc-96");
    CHECK(ink_kv_budget::prealloc_pages(p, 4 * 4096) == 5632, "global-prealloc-5632");
    CHECK(ink_kv_budget::effective_max_pages(p, 1, 96) == 96, "swa-cap-unaffected");
    CHECK(ink_kv_budget::planned_growth_pages(p, 80, 81, 96, 0) == 96,
          "swa-growth-capped-at-96");
    CHECK(!ink_kv_budget::host_fallback_allowed(p), "strict-denies-host");
    CHECK(!ink_kv_budget::force_spill_allowed(p), "strict-disables-force-spill");

    Policy relaxed = p;
    relaxed.strict_device = false;
    CHECK(ink_kv_budget::host_fallback_allowed(relaxed), "nonstrict-allows-host");
    CHECK(ink_kv_budget::force_spill_allowed(relaxed), "nonstrict-allows-force-spill");
    CHECK(ink_kv_budget::force_spill_allowed(off), "default-allows-force-spill");

    Policy small = p;
    small.global_cap_pages = 8;
    CHECK(ink_kv_budget::planned_growth_pages(small, 0, 8, 16384, 0) == 8,
          "small-prealloc-clamps-16-to-cap");

    Policy legacy = p;
    legacy.short_ctx = 8192;
    legacy.budget_tokens = 286720;
    legacy.budget_pages = 4480;
    legacy.short_pages = 128;
    legacy.required_pages = 4480;
    legacy.global_cap_pages = 4480;
    CHECK(ink_kv_budget::planned_growth_pages(legacy, 4096, 4097, 16384, 0) == 4480,
          "legacy-clamps-4480");
    CHECK(ink_kv_budget::prealloc_pages(legacy, 4 * 4096) == 4480,
          "legacy-prealloc-4480");
    CHECK(ink_kv_budget::prealloc_pages(legacy, 4 * 16) == 64,
          "legacy-swa-64");

    size_t bytes = 0;
    CHECK(ink_kv_budget::pool_bytes(5632, 1024, 1, bytes), "size-fits");
    CHECK(bytes == 738197504u, "size-704-mib-per-visit");
    CHECK(ink_kv_budget::pool_bytes(96, 1024, 1, bytes), "swa-size-fits");
    CHECK(bytes == 12582912u, "swa-size-12-mib-per-visit");
    CHECK(!ink_kv_budget::pool_bytes(std::numeric_limits<int>::max(),
                                     std::numeric_limits<int>::max(), 4, bytes),
          "size-overflow-refused");

    const std::string summary = p.summary();
    CHECK(summary.find("long_slot=0") != std::string::npos, "summary-long-slot");
    CHECK(summary.find("long_ctx=262144") != std::string::npos, "summary-long-ctx");
    CHECK(summary.find("short_ctx=32768") != std::string::npos, "summary-short-ctx");
    CHECK(summary.find("strict_device=1") != std::string::npos, "summary-strict");
    CHECK(std::strcmp(ink_kv_budget::version_marker(), " kv_budget_patch=1") == 0,
          "version-marker");

    std::printf("OK selftest\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "policy") == 0) return policy_mode(argc, argv);
    if (argc > 1 && std::strcmp(argv[1], "selftest") == 0) return selftest();
    std::printf("usage: harness policy <max_ctx> <parallel> | selftest\n");
    return 2;
}
'''


class CompiledHarness:
    """Compile the header once per test process and reuse the binary."""

    _tmp = None
    _binary = None
    _ubsan_binary = None
    _error = None
    _ubsan_error = None

    @classmethod
    def binary(cls):
        if cls._binary is not None:
            return cls._binary
        if cls._error is not None:
            raise unittest.SkipTest(cls._error)
        cxx = shutil.which('c++') or shutil.which('g++')
        if not HEADER.is_file():
            cls._error = f'{HEADER} is missing'
            raise unittest.SkipTest(cls._error)
        if not cxx:
            cls._error = 'no CPU C++ compiler (c++/g++) on PATH'
            raise unittest.SkipTest(cls._error)
        if cls._tmp is None:
            cls._tmp = tempfile.TemporaryDirectory()
            atexit.register(cls._tmp.cleanup)
        source = Path(cls._tmp.name) / 'harness.cpp'
        binary = Path(cls._tmp.name) / 'harness'
        source.write_text(HARNESS, encoding='utf-8')
        result = subprocess.run(
            [cxx, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
             '-I', str(ROOT), str(source), '-o', str(binary)],
            text=True, capture_output=True)
        if result.returncode != 0:
            cls._error = 'header harness did not compile:\n' + result.stderr[-4000:]
            raise AssertionError(cls._error)
        cls._binary = binary
        return binary

    @classmethod
    def ubsan_binary(cls):
        if cls._ubsan_binary is not None:
            return cls._ubsan_binary
        if cls._ubsan_error is not None:
            raise unittest.SkipTest(cls._ubsan_error)
        cxx = shutil.which('c++') or shutil.which('g++')
        if not HEADER.is_file():
            cls._ubsan_error = f'{HEADER} is missing'
            raise unittest.SkipTest(cls._ubsan_error)
        if not cxx:
            cls._ubsan_error = 'no CPU C++ compiler (c++/g++) on PATH'
            raise unittest.SkipTest(cls._ubsan_error)
        if cls._tmp is None:
            cls._tmp = tempfile.TemporaryDirectory()
            atexit.register(cls._tmp.cleanup)
        source = Path(cls._tmp.name) / 'harness-ubsan.cpp'
        binary = Path(cls._tmp.name) / 'harness-ubsan'
        source.write_text(HARNESS, encoding='utf-8')
        result = subprocess.run(
            [cxx, '-std=c++20', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
             '-fsanitize=float-cast-overflow,undefined', '-fno-sanitize-recover=all',
             '-I', str(ROOT), str(source), '-o', str(binary)],
            text=True, capture_output=True)
        if result.returncode != 0:
            cls._ubsan_error = 'UBSan harness did not compile:\n' + result.stderr[-4000:]
            raise unittest.SkipTest(cls._ubsan_error)
        cls._ubsan_binary = binary
        return binary


class PolicyEnvironmentTests(unittest.TestCase):
    def run_policy(self, values, *, ctx=262144, parallel=4):
        env = os.environ.copy()
        for key in ENV_KEYS:
            env.pop(key, None)
        env.update(values)
        result = subprocess.run(
            [str(CompiledHarness.binary()), 'policy', str(ctx), str(parallel)],
            text=True, capture_output=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def fields(self, stdout):
        first = stdout.splitlines()[0]
        if first.startswith('ERR '):
            return None, first[4:]
        self_prefix = 'OK '
        self.assertTrue(first.startswith(self_prefix), first)
        return dict(part.split('=', 1) for part in first[len(self_prefix):].split()), None

    def assert_error(self, values, needle, *, ctx=262144, parallel=4, raw=None):
        _, err = self.fields(self.run_policy(values, ctx=ctx, parallel=parallel))
        self.assertIsNotNone(err)
        self.assertIn(needle, err)
        if raw:
            self.assertNotIn(raw, err)

    def test_all_vars_absent_is_upstream_default(self):
        values, err = self.fields(self.run_policy({}))
        self.assertIsNone(err)
        self.assertEqual(values['enabled'], '0')
        self.assertEqual(values['strict'], '0')
        self.assertEqual(values['prealloc'], '0')
        self.assertEqual(values['global_cap_pages'], '0')
        self.assertEqual(values['required_pages'], '0')
        self.assertEqual(values['force_spill'], '1')
        self.assertEqual(values['host_fallback'], '1')
        self.assertIn('disabled', self.run_policy({}))

    def test_32k_policy_5632_pages(self):
        stdout = self.run_policy({
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
            'STRATA_KV_PREALLOCATE': '1',
        })
        values, err = self.fields(stdout)
        self.assertIsNone(err)
        self.assertEqual(values['enabled'], '1')
        self.assertEqual(values['strict'], '1')
        self.assertEqual(values['prealloc'], '1')
        self.assertEqual(values['budget_tokens'], '360448')
        self.assertEqual(values['budget_pages'], '5632')
        self.assertEqual(values['long_pages'], '4096')
        self.assertEqual(values['short_pages'], '512')
        self.assertEqual(values['required_pages'], '5632')
        self.assertEqual(values['global_cap_pages'], '5632')
        self.assertEqual(values['force_spill'], '0')
        self.assertEqual(values['host_fallback'], '0')
        self.assertIn('long_slot=0', stdout)
        self.assertIn('long_ctx=262144', stdout)
        self.assertIn('short_ctx=32768', stdout)
        self.assertIn('strict_device=1', stdout)
        self.assertIn('MARKER  kv_budget_patch=1', stdout)

    def test_strict_flag_controls_force_spill_at_public_seam(self):
        values = {
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '0',
        }
        parsed, err = self.fields(self.run_policy(values))
        self.assertIsNone(err)
        self.assertEqual(parsed['strict'], '0')
        self.assertEqual(parsed['force_spill'], '1')
        self.assertEqual(parsed['host_fallback'], '1')
        values['STRATA_KV_STRICT_DEVICE'] = '1'
        parsed, err = self.fields(self.run_policy(values))
        self.assertIsNone(err)
        self.assertEqual(parsed['force_spill'], '0')
        self.assertEqual(parsed['host_fallback'], '0')

    def test_legacy_8k_policy_still_parses(self):
        values, err = self.fields(self.run_policy({
            'STRATA_KV_TOKEN_BUDGET': '286720',
            'STRATA_KV_SHORT_CONTEXT': '8192',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }))
        self.assertIsNone(err)
        self.assertEqual(values['budget_pages'], '4480')
        self.assertEqual(values['short_pages'], '128')
        self.assertEqual(values['global_cap_pages'], '4480')
        self.assertEqual(values['prealloc'], '0')

    def test_partial_configuration_fails_closed(self):
        self.assert_error({'STRATA_KV_TOKEN_BUDGET': '360448'}, 'incomplete', raw='360448')
        self.assert_error({'STRATA_KV_PREALLOCATE': '1'}, 'incomplete', raw='1')

    def test_invalid_values_fail_closed_without_echo(self):
        valid = {
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }
        cases = [
            ('STRATA_KV_TOKEN_BUDGET', 'nan', 'invalid', 'nan'),
            ('STRATA_KV_TOKEN_BUDGET', 'inf', 'invalid', 'inf'),
            ('STRATA_KV_TOKEN_BUDGET', '-1', 'invalid', '-1'),
            ('STRATA_KV_TOKEN_BUDGET', '0', 'invalid', '0'),
            ('STRATA_KV_TOKEN_BUDGET', '987654321012345', 'invalid', '987654321012345'),
            ('STRATA_KV_TOKEN_BUDGET', '360449', 'page aligned', '360449'),
            ('STRATA_KV_SHORT_CONTEXT', '', 'invalid', ''),
            ('STRATA_KV_LONG_SLOT', '9', 'out of range', '9'),
            ('STRATA_KV_LONG_SLOT', '-1', 'invalid', '-1'),
            ('STRATA_KV_LONG_SLOT', '-1e100', 'invalid', '-1e100'),
            ('STRATA_KV_LONG_SLOT', '-2147483649', 'invalid', '-2147483649'),
            ('STRATA_KV_LONG_SLOT', '00', 'invalid', '00'),
            ('STRATA_KV_TOKEN_BUDGET', '1e3', 'invalid', '1e3'),
            ('STRATA_KV_TOKEN_BUDGET', '1.0', 'invalid', '1.0'),
            ('STRATA_KV_TOKEN_BUDGET', '01', 'invalid', '01'),
            ('STRATA_KV_TOKEN_BUDGET', '+360448', 'invalid', '+360448'),
            ('STRATA_KV_TOKEN_BUDGET', ' 360448', 'invalid', ' 360448'),
            ('STRATA_KV_TOKEN_BUDGET', '360448 ', 'invalid', '360448 '),
            ('STRATA_KV_TOKEN_BUDGET', '0x10', 'invalid', '0x10'),
            ('STRATA_KV_TOKEN_BUDGET', '2147483648', 'invalid', '2147483648'),
            ('STRATA_KV_SHORT_CONTEXT', '032768', 'invalid', '032768'),
            ('STRATA_KV_STRICT_DEVICE', '2', 'flag', '2'),
        ]
        for key, bad, needle, raw in cases:
            with self.subTest(key=key, bad=bad):
                values = dict(valid)
                values[key] = bad
                self.assert_error(values, needle, raw=raw)

    def test_budget_too_small_fails_closed(self):
        self.assert_error({
            'STRATA_KV_TOKEN_BUDGET': '286720',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }, 'too small', raw='286720')

    def test_short_context_above_long_context_fails(self):
        self.assert_error({
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '524288',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }, 'short context', raw='524288')

    def test_cfg_context_and_parallel_must_be_positive(self):
        valid = {
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }
        self.assert_error(valid, 'context', ctx=0, raw='0')
        self.assert_error(valid, 'parallel', parallel=0, raw='0')

    def test_preallocate_flag_is_optional_but_validated(self):
        values, err = self.fields(self.run_policy({
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }))
        self.assertIsNone(err)
        self.assertEqual(values['prealloc'], '0')
        self.assert_error({
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
            'STRATA_KV_PREALLOCATE': 'yes',
        }, 'PREALLOCATE', raw='yes')

    def test_header_growth_prealloc_strict_and_size_math(self):
        result = subprocess.run([str(CompiledHarness.binary()), 'selftest'],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('OK selftest', result.stdout)


class ParserSanitizerTests(unittest.TestCase):
    def test_out_of_range_negative_tokens_do_not_cast_float_to_int(self):
        binary = CompiledHarness.ubsan_binary()
        valid = {
            'STRATA_KV_TOKEN_BUDGET': '360448',
            'STRATA_KV_SHORT_CONTEXT': '32768',
            'STRATA_KV_LONG_SLOT': '0',
            'STRATA_KV_STRICT_DEVICE': '1',
        }
        for bad in ('-1e100', '-2147483649'):
            with self.subTest(bad=bad):
                env = os.environ.copy()
                for key in ENV_KEYS:
                    env.pop(key, None)
                env.update(valid)
                env['STRATA_KV_LONG_SLOT'] = bad
                result = subprocess.run(
                    [str(binary), 'policy', '262144', '4'],
                    text=True, capture_output=True, env=env)
                self.assertEqual(result.returncode, 0,
                                 result.stdout + result.stderr)
                self.assertNotIn('runtime error', result.stderr)
                self.assertNotIn('float-cast-overflow', result.stderr)
                self.assertIn('ERR ', result.stdout)


class PatchTests(unittest.TestCase):
    def test_patch_contains_actual_integration_branches(self):
        self.assertTrue(PATCH.is_file(), f'{PATCH} is missing')
        text = PATCH.read_text(encoding='utf-8')
        for token in (
            'Policy::from_env',
            'set_kv_budget_policy',
            'role_pages',
            'effective_max_pages',
            'planned_growth_pages',
            'prealloc_pages',
            'host_fallback_allowed',
            'force_spill_allowed',
            'min_vram_headroom',
            'version_marker()',
        ):
            self.assertIn(token, text)
        for branch in (
            'min_pages > max_total_pages',
            'logical_page >= role_pages',
            'if (strict_device) {',
            'force_spill = false',
            'if (kv_budget_.enabled && kv_budget_.preallocate)',
            'max_slots_ * max_swa_pages',
            'pool.grow_pool(glob_prealloc_pages, stream_, err)',
        ):
            self.assertIn(branch, text)
        self.assertNotIn('TODO', text)
        self.assertNotIn('FIXME', text)

    @unittest.skipUnless(SOURCE_ROOT.is_dir(), 'pinned source archive is not extracted')
    def test_patch_applies_cleanly_to_pinned_source_and_hashes_are_fixed(self):
        for rel, expected in PATCHED_FILES.items():
            path = SOURCE_ROOT / rel
            self.assertTrue(path.is_file(), path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, rel)
        if SOURCE_ARCHIVE.is_file():
            self.assertEqual(hashlib.sha256(SOURCE_ARCHIVE.read_bytes()).hexdigest(),
                             SOURCE_ARCHIVE_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for rel in PATCHED_FILES:
                destination = tmp_path / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(SOURCE_ROOT / rel, destination)
            before = {rel: hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()
                      for rel in PATCHED_FILES}
            dry = subprocess.run(['patch', '-p1', '--batch', '--forward', '--dry-run',
                                  '-d', str(tmp_path), '-i', str(PATCH)],
                                 text=True, capture_output=True)
            self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
            self.assertNotIn('FAILED', dry.stdout)
            self.assertNotIn('fuzz', dry.stdout.lower())
            self.assertNotIn('offset', dry.stdout.lower())
            after_dry = {rel: hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()
                         for rel in PATCHED_FILES}
            self.assertEqual(before, after_dry, 'patch --dry-run changed source files')
            real = subprocess.run(['patch', '-p1', '--batch', '--forward',
                                   '-d', str(tmp_path), '-i', str(PATCH)],
                                  text=True, capture_output=True)
            self.assertEqual(real.returncode, 0, real.stdout + real.stderr)
            for rel in PATCHED_FILES:
                self.assertNotEqual(
                    hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest(),
                    before[rel], f'{rel} was not modified')
            main = (tmp_path / 'engine/src/inkling2/ink_main.cpp').read_text(encoding='utf-8')
            hip = (tmp_path / 'engine/src/inkling2/hip/ink_hip_backend.hip.cpp').read_text(encoding='utf-8')
            self.assertIn('#define INKLING_VERSION "0.1.70"', main)
            self.assertIn('version_marker()', main)
            self.assertNotIn('INKLING_VERSION "0.1.66"', main)
            self.assertIn('Policy::from_env', hip)
            self.assertIn('role_pages', hip)
            self.assertIn('prealloc_pages', hip)
            self.assertIn('host_fallback_allowed', hip)
            self.assertIn('force_spill_allowed', hip)
            self.assertIn('min_vram_headroom', hip)


class BuildRecipeTests(unittest.TestCase):
    def test_dockerfile_is_pinned_and_builds_only_the_engine(self):
        text = DOCKERFILE.read_text(encoding='utf-8')
        self.assertIn(ROCM_IMAGE, text)
        self.assertIn(PINNED_COMMIT, text)
        self.assertIn(SOURCE_ARCHIVE_SHA256, text)
        self.assertIn('codeload.github.com/Niko1221/Strata/tar.gz', text)
        self.assertIn('patches/strata-0.1.70-bounded-kv.patch', text)
        self.assertNotIn('patches/strata-0.1.66-bounded-kv.patch', text)
        self.assertTrue(OLD_PATCH.is_file(), 'the historical 0.1.66 patch must remain')
        self.assertIn('-DSTRATA_INK_HIP_EXTRA_FLAGS=-fPIC', text)
        self.assertIn('strata-inkling 0.1.70 kv_budget_patch=1', text)
        self.assertIn('native/strata-kv-policy.hpp', text)
        self.assertIn('engine/src/inkling2/ink_kv_budget.hpp', text)
        self.assertIn('CMAKE_HIP_ARCHITECTURES=gfx1100', text)
        self.assertIn('-DCMAKE_BUILD_TYPE=Release', text)
        self.assertIn('--target strata-inkling', text)
        self.assertIn('--parallel 1', text)
        self.assertIn('patch -p1', text)
        self.assertIn('patchelf --set-rpath', text)
        self.assertIn('ldd', text)
        self.assertIn('readelf', text)
        self.assertIn('FROM scratch', text)
        self.assertIn('COPY --from=strata-engine-build /out/ /out/', text)

    def test_dynamic_comgr_entrypoint_is_packaged(self):
        text = DOCKERFILE.read_text(encoding='utf-8')
        # The first 0.1.70 build failed at "COMGR was not packaged into
        # /out": the seed path was queued but the collector copies only ldd
        # dependencies.  The seed must be installed as the /out self copy and
        # queued as that copy.
        self.assertIn('/opt/rocm/lib/libamd_comgr.so.3', text)
        self.assertIn('/out/DYNAMIC.txt', text)
        self.assertIn('install -m 0755 "$comgr" /out/libamd_comgr.so.3', text)
        self.assertIn(
            "patchelf --set-rpath '$ORIGIN' /out/libamd_comgr.so.3", text)
        self.assertIn('queue="/out/strata-inkling /out/libamd_comgr.so.3"', text)
        self.assertNotIn('queue="/out/strata-inkling $comgr"', text)
        self.assertIn('test -f /out/libamd_comgr.so.3 || {', text)
        self.assertIn('LD_LIBRARY_PATH=/out ldd /out/libamd_comgr.so.3', text)
        self.assertIn('dynamic_entrypoints', text)
        self.assertIn('libamd_comgr.so.3', text)
        self.assertIn('ld-linux-x86-64.so.2', text)

    def test_docs_record_build_and_runtime_semantics(self):
        text = DOCS.read_text(encoding='utf-8')
        for token in (
            '4560d03793482ef367294cfbd86a4df8d5679e72',
            SOURCE_ARCHIVE_SHA256,
            '7.2.4-complete',
            '92f309c51b52cef8762867848f1529dee821624f23cd5df38455e819538f762f',
            'STRATA_KV_TOKEN_BUDGET',
            'STRATA_KV_PREALLOCATE',
            'kv_budget_patch=1',
            '5632',
            '96',
            'force_spill',
            '0.1.70',
            'not built',
            'libamd_comgr.so.3',
            'hipGetDeviceCount',
            'ctypes.CDLL',
            'DYNAMIC.txt',
            'dynamic_entrypoints',
            'libhiprtc',
        ):
            self.assertIn(token, text)


if __name__ == '__main__':
    unittest.main()
