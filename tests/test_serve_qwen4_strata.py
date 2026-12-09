"""Offline contract tests for the pinned, unqualified Qwen4 Strata candidate.

These tests parse files, use temporary fixtures, and (for the readiness check)
a loopback HTTP server only.  They never start Docker, touch a GPU, load the
model, read a credential file, or contact an external network.  The literal
``/models`` host path is configuration text; this module never stats or reads
it outside a mocked or temporary root.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RECIPE_DIR = ROOT / "recipes" / "archlinux" / "qwen4-strata"
RECIPE = RECIPE_DIR / "compose.yaml"
DOCKERFILE = ROOT / "Dockerfile.qwen4-strata"
LAUNCHER = SCRIPTS / "serve-qwen4-strata.py"
TEST_FILE = Path(__file__).resolve()

BASE_DIGEST = "sha256:9c7f200c07e3d4a03e7249d2c16bf66a51120fb876aa2242cf31451412543289"
ENGINE_URL = (
    "https://github.com/Niko1221/Strata/releases/download/v0.2.28/"
    "strata-q4-lite-0.1.75.1-linux-x86_64-hip-rx7900.tar.gz"
)
CONTROL_URL = (
    "https://github.com/Niko1221/Strata/releases/download/v0.2.28/"
    "strata-control-0.1.75.2-linux-x86_64.tar.gz"
)
ENGINE_SHA256 = "2e592fd534ccb19210fc41e7b5be964de907ceef26fad7308448347947edb807"
CONTROL_SHA256 = "f642c09664d6fc4fb8cfea597d933537c5cfc0626ac410881b36f1399ae4998b"
ENGINE_BYTES = "214382454"
CONTROL_BYTES = "96533474"

EXPECTED_ARGS = [
    "--model", "/models/Qwen4-35B-A3B-Balanced.strata",
    "--ple-gguf", "/models/Qwen4-35B-A3B-PLE-Q4.gguf",
    "--ple-io", "direct",
    "--max-ctx", "262144",
    "--parallel", "4",
    "--kv", "q4_0",
    "--elastic", "on",
    "--kv-init-cells", "8192",
    "--vram-reserve", "3200",
    "--ram-reserve-mib", "22528",
    "--mtp", "/models/Qwen4-35B-A3B-MTP.strata",
    "--spec", "2",
    "--chunk", "512",
]

EXPECTED_CONFIG = {
    "exe": "/opt/strata-engine/strata-q4-lite",
    "args": EXPECTED_ARGS,
    "cwd": "/opt/strata-control",
    "tokenizer": "/models/pack/tokenizer",
    "model_name": "qwen4-35b-a3b-balanced",
    "aliases": ["qwen4-35b-a3b"],
    "arch": "qwen4exp_q4_lite",
    "backend": "hip",
    "parallel": 4,
    "reasoning_effort": "low",
    "drafting": "off",
    "fit_max_tokens": True,
    "host": "0.0.0.0",
    "port": 8080,
    "open_browser": False,
    "strict_model": True,
    "engine_ready_s": 900,
    "log": "/var/log/strata-native.log",
    "env": {
        "ROCR_VISIBLE_DEVICES": "0",
    },
    "lib_dirs": ["/opt/strata-engine"],
}


def load_launcher(module_name: str = "serve_qwen4_strata"):
    spec = importlib.util.spec_from_file_location(module_name, LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LauncherConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_config")

    def test_default_config_is_the_fixed_e33b_profile(self):
        config = self.launcher.build_config({}, Path("/run/strata"))
        self.assertEqual(config, EXPECTED_CONFIG)
        self.assertEqual(config["args"][7], "262144")
        self.assertIs(config["fit_max_tokens"], True)
        self.assertIs(config["strict_model"], True)
        self.assertEqual(config["aliases"], ["qwen4-35b-a3b"])
        self.assertNotIn("qwen4_loop", config)
        self.assertNotIn("qwen4_mtp", config)
        self.assertNotIn("api_key", config)
        self.assertNotIn("api-key", json.dumps(config))

    def test_every_fixed_policy_value_is_pinned(self):
        args = dict(zip(EXPECTED_ARGS[::2], EXPECTED_ARGS[1::2]))
        expected = {
            "--model": "/models/Qwen4-35B-A3B-Balanced.strata",
            "--ple-gguf": "/models/Qwen4-35B-A3B-PLE-Q4.gguf",
            "--ple-io": "direct",
            "--max-ctx": "262144",
            "--parallel": "4",
            "--kv": "q4_0",
            "--elastic": "on",
            "--kv-init-cells": "8192",
            "--vram-reserve": "3200",
            "--ram-reserve-mib": "22528",
            "--mtp": "/models/Qwen4-35B-A3B-MTP.strata",
            "--spec": "2",
            "--chunk": "512",
        }
        for flag, value in expected.items():
            with self.subTest(flag=flag):
                self.assertEqual(args[flag], value)
        self.assertEqual(self.launcher.PARALLEL, 4)
        self.assertEqual(self.launcher.REASONING_EFFORT, "low")
        self.assertEqual(self.launcher.DRAFTING, "off")

    def test_environment_cannot_override_the_fixed_profile(self):
        for name in sorted(self.launcher.FIXED_OVERRIDE_ENV):
            with self.subTest(variable=name):
                with self.assertRaises(self.launcher.ConfigError) as caught:
                    self.launcher.build_config({name: "sensitive-value"},
                                               Path("/run/strata"))
                self.assertNotIn("sensitive-value", str(caught.exception))

    def test_loop_and_mtp_are_rejected(self):
        for name in ("LOOP", "MTP", "DRAFT_MODE", "DRAFT", "DRAFTING"):
            with self.subTest(variable=name):
                with self.assertRaises(self.launcher.ConfigError):
                    self.launcher.build_config({name: "on"}, Path("/run/strata"))

    def test_rocr_visibility_is_gpu_zero_only(self):
        self.assertEqual(self.launcher.rocr_visible_devices({}), "0")
        self.assertEqual(
            self.launcher.rocr_visible_devices({"ROCR_VISIBLE_DEVICES": "0"}), "0")
        for value in ("1", "0,1", "0;rm -rf /", "", "all"):
            with self.subTest(value=value):
                with self.assertRaises(self.launcher.ConfigError) as caught:
                    self.launcher.rocr_visible_devices(
                        {"ROCR_VISIBLE_DEVICES": value})
                if value:
                    self.assertNotIn(value, str(caught.exception))

    def test_fixed_launch_environment_values_accept_only_the_pins(self):
        config = self.launcher.build_config(
            {"ROCR_VISIBLE_DEVICES": "0",
             "TOTAL_CONTEXT": "1048576", "PARALLEL": "4", "KV_UNIFIED": "0"},
            Path("/run/strata"))
        self.assertEqual(config["env"], {"ROCR_VISIBLE_DEVICES": "0"})
        with self.assertRaises(self.launcher.ConfigError):
            self.launcher.build_config(
                {"ROCR_VISIBLE_DEVICES": "1"}, Path("/run/strata"))

    def test_inherited_legacy_variables_are_reported_never_applied(self):
        inherited = {"BATCH_SIZE": "512", "UBATCH_SIZE": "256", "KV_K": "q4_0",
                     "KV_V": "q4_0", "THREADS": "6", "TOTAL_CONTEXT": "262144",
                     "PARALLEL": "8", "KV_UNIFIED": "1",
                     "MODEL_FILE": "legacy.gguf",
                     "STRATA_SLOT_RAM_RESERVE_GIB": "3"}
        config = self.launcher.build_config(inherited, Path("/run/strata"))
        self.assertEqual(config, self.launcher.build_config({}, Path("/run/strata")))
        self.assertEqual(
            self.launcher.retired_env(inherited),
            sorted({"BATCH_SIZE", "UBATCH_SIZE", "KV_K", "KV_V", "THREADS",
                    "MODEL_FILE", "STRATA_SLOT_RAM_RESERVE_GIB"}))
        self.assertEqual(self.launcher.retired_env({}), [])

    def test_capacity_contract_keys_are_silent_metadata(self):
        for key, value in (("TOTAL_CONTEXT", "1048576"), ("PARALLEL", "4"),
                           ("KV_UNIFIED", "0")):
            with self.subTest(key=key):
                config = self.launcher.build_config({key: value}, Path("/run/strata"))
                self.assertEqual(config, self.launcher.build_config({}, Path("/run/strata")))
                self.assertEqual(self.launcher.retired_env({key: value}), [])

    def test_verify_hashes_is_an_opt_in_boolean(self):
        self.assertIs(self.launcher.verify_hashes_enabled({}), False)
        self.assertIs(
            self.launcher.verify_hashes_enabled({"STRATA_VERIFY_HASHES": "0"}), False)
        self.assertIs(
            self.launcher.verify_hashes_enabled({"STRATA_VERIFY_HASHES": "1"}), True)
        for value in ("2", "true", "sensitive-hash-flag"):
            with self.subTest(value=value):
                with self.assertRaises(self.launcher.ConfigError) as caught:
                    self.launcher.verify_hashes_enabled(
                        {"STRATA_VERIFY_HASHES": value})
                self.assertNotIn(value, str(caught.exception))

    def test_api_key_is_required_single_line_and_env_only(self):
        with self.assertRaises(self.launcher.ConfigError) as caught:
            self.launcher.api_key_from_env({})
        self.assertIn("API_KEY", str(caught.exception))
        for value in ("", "   ", "line\nbreak", "line\rbreak", "nul\x00key"):
            with self.subTest(value=value):
                with self.assertRaises(self.launcher.ConfigError) as caught:
                    self.launcher.api_key_from_env({"API_KEY": value})
                if value:
                    self.assertNotIn(value, str(caught.exception))
        with self.assertRaises(self.launcher.ConfigError) as caught:
            self.launcher.api_key_from_env(
                {"API_KEY": "fixture-key", "STRATA_API_KEY": "fixture-other"})
        self.assertNotIn("fixture-other", str(caught.exception))

    def test_secret_never_enters_the_run_config(self):
        secret = "fixture-bearer-sensitive-value"
        config = self.launcher.build_config({"API_KEY": secret},
                                            Path("/run/strata"))
        self.assertNotIn(secret, json.dumps(config))
        self.assertNotIn("API_KEY", json.dumps(config))
        self.assertNotIn("STRATA_API_KEY", json.dumps(config))

    def test_child_environment_transfers_the_bearer_and_pins(self):
        secret = "fixture-bearer-sensitive-value"
        child = self.launcher.child_env(
            secret, {"API_KEY": "old", "STRATA_API_KEY": "old-child",
                     "PATH": "/usr/bin"})
        self.assertEqual(child["STRATA_API_KEY"], secret)
        self.assertNotIn("API_KEY", child)
        self.assertEqual(child["ROCR_VISIBLE_DEVICES"], "0")
        self.assertNotIn("STRATA_SLOT_RAM_RESERVE_GIB", child)
        self.assertEqual(child["PATH"], "/usr/bin")

    def test_server_args_use_the_official_control_and_explicit_port(self):
        args = self.launcher.server_args(Path("/run/strata/run.json"))
        self.assertEqual(args, [
            "--engine", "strata",
            "--config", "/run/strata/run.json",
            "--host", "0.0.0.0",
            "--port", "8080",
        ])
        self.assertNotIn("--api-key", args)
        self.assertNotIn("api_key", " ".join(args))

    def test_config_port_is_not_the_launch_interface(self):
        config = self.launcher.build_config({}, Path("/run/strata"))
        self.assertEqual(config["port"], 8080)
        args = self.launcher.server_args(Path("/run/strata/run.json"))
        self.assertIn("--port", args)
        self.assertEqual(args[args.index("--port") + 1], "8080")
        self.assertEqual(args[args.index("--host") + 1], "0.0.0.0")


class LauncherMainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_main")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.control = self.root / "control"
        (self.control / "serve").mkdir(parents=True)
        (self.control / "serve" / "server.py").write_text("# fixture server\n")
        self.python = self.control / "python" / "bin" / "python3"
        self.python.parent.mkdir(parents=True)
        self.python.write_text("#!/bin/sh\n")
        self.engine = self.root / "strata-q4-lite"
        self.engine.write_text("#!/bin/sh\n")
        self.manifest = self.root / "no-manifest"

        self.validate = mock.Mock()
        self.check_engine = mock.Mock(return_value="strata-q4-lite 0.1.75.1")
        self.enable_q4lite_flags = mock.Mock()
        self.run_calls = []

        def fake_run_server(config_path, key, env):
            self.run_calls.append((config_path, key, dict(env)))
            return 0

        self.run_server = mock.Mock(side_effect=fake_run_server)
        self.patches = [
            mock.patch.object(self.launcher, "RUN_DIR", self.run_dir),
            mock.patch.object(self.launcher, "CONTROL_DIR", self.control),
            mock.patch.object(self.launcher, "PYTHON", self.python),
            mock.patch.object(self.launcher, "ENGINE_EXE", self.engine),
            mock.patch.object(self.launcher, "MANIFEST", self.manifest),
            mock.patch.object(self.launcher, "validate_model_files", self.validate),
            mock.patch.object(self.launcher, "check_engine", self.check_engine),
            mock.patch.object(self.launcher, "enable_q4lite_flags_for_this_build",
                              self.enable_q4lite_flags),
            mock.patch.object(self.launcher, "run_server", self.run_server),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, argv, env):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = self.launcher.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_serve_writes_private_config_and_launches(self):
        key = "fixture-bearer-not-a-real-secret"
        code, out, err = self.run_main(["--serve"], {"API_KEY": key})
        self.assertEqual(code, 0, err)
        config_path = self.run_dir / "run.json"
        self.assertTrue(config_path.is_file())
        self.assertEqual(stat.S_IMODE(config_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.run_dir.stat().st_mode), 0o700)
        config = json.loads(config_path.read_text())
        expected = {**EXPECTED_CONFIG,
                    "exe": str(self.engine),
                    "cwd": str(self.control)}
        self.assertEqual(config, expected)
        self.assertNotIn(key, config_path.read_text())

        self.validate.assert_called_once()
        root, kwargs = self.validate.call_args.args[0], self.validate.call_args.kwargs
        self.assertEqual(root, Path("/models"))
        self.assertIs(kwargs["verify_hashes"], False)
        self.assertIsNone(kwargs["manifest"])
        self.check_engine.assert_called_once_with(self.engine)
        self.enable_q4lite_flags.assert_called_once_with()
        self.run_server.assert_called_once()
        config_path, run_key, run_env = self.run_calls[0]
        self.assertEqual(config_path, self.run_dir / "run.json")
        self.assertEqual(run_key, key)
        self.assertEqual(run_env["API_KEY"], key)
        self.assertNotIn(key, out + err)

    def test_verify_hashes_opt_in_reaches_validation(self):
        code, _out, err = self.run_main(
            ["--serve"], {"API_KEY": "fixture-key", "STRATA_VERIFY_HASHES": "1"})
        self.assertEqual(code, 0, err)
        self.assertIs(self.validate.call_args.kwargs["verify_hashes"], True)

    def test_a_required_mode_must_be_chosen(self):
        code, out, err = self.run_main([], {"API_KEY": "fixture-key"})
        self.assertEqual(code, 2)
        self.assertIn("--serve", err)
        self.run_server.assert_not_called()
        self.assertFalse((self.run_dir / "run.json").exists())

    def test_missing_api_key_fails_without_launch_or_config(self):
        code, _out, err = self.run_main(["--serve"], {})
        self.assertEqual(code, 2)
        self.assertIn("API_KEY", err)
        self.run_server.assert_not_called()
        self.validate.assert_not_called()
        self.assertFalse((self.run_dir / "run.json").exists())

    def test_malformed_key_is_redacted(self):
        marker = "sensitive-key-value"
        code, out, err = self.run_main(
            ["--serve"], {"API_KEY": "line\n" + marker})
        self.assertEqual(code, 2)
        self.assertNotIn(marker, out + err)
        self.run_server.assert_not_called()

    def test_strata_api_key_at_launch_is_refused(self):
        marker = "sensitive-child-key"
        code, out, err = self.run_main(
            ["--serve"], {"API_KEY": "fixture-key", "STRATA_API_KEY": marker})
        self.assertEqual(code, 2)
        self.assertNotIn(marker, out + err)
        self.run_server.assert_not_called()

    def test_missing_control_or_engine_fails_closed(self):
        self.python.unlink()
        code, _out, err = self.run_main(["--serve"], {"API_KEY": "fixture-key"})
        self.assertEqual(code, 2, err)
        self.run_server.assert_not_called()
        self.assertFalse((self.run_dir / "run.json").exists())


class FakeBaseHandler:
    """The small seam the admin wrapper needs from Control's handler."""

    def __init__(self):
        self.path = ""
        self.calls = []
        self.close_connection = False
        self.allow = True

    def _authorized(self):
        if self.allow:
            return True
        self._json(401, {"error": {"type": "authentication_error"}})
        return False

    def _json(self, status, payload):
        self.calls.append(("json", status, payload))

    def do_GET(self):
        self.calls.append(("get", self.path))

    def do_POST(self):
        self.calls.append(("post", self.path))


class FakeServer:
    """A stand-in for the official ``serve.server`` module (no engine)."""

    V1_V1_ALIASES = {
        "/v1/v1/messages": "/v1/messages",
        "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens",
    }

    def __init__(self):
        self.main_argv = None

    def make_handler(self, service):
        return FakeBaseHandler

    def main(self, argv):
        self.main_argv = argv
        return 0


class AdminGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_admin")

    def handler(self, path, *, allowed=True):
        server = FakeServer()
        self.launcher.install_admin_guard(server)
        handler_class = server.make_handler(None)
        handler = handler_class()
        handler.path = path
        handler.allow = allowed
        return handler

    def test_admin_get_routes_are_refused_for_a_keyholder(self):
        for path in sorted(self.launcher.BLOCKED_GET):
            with self.subTest(path=path):
                handler = self.handler(path)
                handler.do_GET()
                self.assertEqual([call[0] for call in handler.calls], ["json"])
                self.assertEqual(handler.calls[0][1], 403)
                self.assertFalse(handler.close_connection)
        for path in ("/", "//"):
            with self.subTest(path=path):
                handler = self.handler(path)
                handler.do_GET()
                self.assertEqual(handler.calls[0][1], 403)

    def test_admin_post_routes_are_refused_and_close_the_body(self):
        paths = (*sorted(self.launcher.BLOCKED_POST),
                 "/slots/0", "/slots/2?action=save",
                 "/slots/0?action=restore")
        for path in paths:
            with self.subTest(path=path):
                handler = self.handler(path)
                handler.do_POST()
                self.assertEqual([call[0] for call in handler.calls], ["json"])
                self.assertEqual(handler.calls[0][1], 403)
                self.assertTrue(handler.close_connection)

    def test_denial_authenticates_before_refusing(self):
        for method in ("do_GET", "do_POST"):
            with self.subTest(method=method):
                handler = self.handler("/config", allowed=False)
                getattr(handler, method)()
                self.assertEqual(handler.calls[0][1], 401)
                self.assertEqual(len(handler.calls), 1)
                self.assertEqual(handler.close_connection, method == "do_POST")

    def test_api_routes_still_reach_stock_control(self):
        get_paths = ("/health", "/models", "/v1/models", "/slots",
                     "/props", "/status", "/metrics", "/api/health")
        for path in get_paths:
            with self.subTest(path=path):
                handler = self.handler(path)
                handler.do_GET()
                self.assertEqual(handler.calls, [("get", path)])
        post_paths = (
            "/v1/chat/completions", "/v1/messages",
            "/v1/messages/count_tokens", "/v1/responses",
            "/completion", "/tokenize", "/detokenize", "/apply-template",
            "/v1/v1/messages", "/v1/v1/messages/count_tokens",
        )
        for path in post_paths:
            with self.subTest(path=path):
                handler = self.handler(path)
                handler.do_POST()
                self.assertEqual(handler.calls, [("post", path)])
                self.assertFalse(handler.close_connection)

    def test_install_marks_the_handler_and_leaves_the_engine_path_alone(self):
        server = FakeServer()
        self.assertFalse(hasattr(server, "_qwen4_admin_guard_installed"))
        self.launcher.install_admin_guard(server)
        self.assertTrue(server._qwen4_admin_guard_installed)
        self.assertIsNot(server.make_handler, FakeServer.make_handler)


class RunServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_run")

    def test_run_server_installs_the_guard_and_calls_official_main(self):
        server = FakeServer()
        with tempfile.TemporaryDirectory() as temporary:
            control = Path(temporary)
            with mock.patch.dict(
                    os.environ,
                    {"API_KEY": "fixture-bearer", "PATH": "/usr/bin"}, clear=True):
                with mock.patch.object(self.launcher, "import_official_server",
                                       return_value=server), \
                        mock.patch.object(self.launcher, "CONTROL_DIR", control), \
                        mock.patch.object(self.launcher.os, "chdir") as chdir:
                    code = self.launcher.run_server(
                        Path("/run/strata/run.json"), "fixture-bearer",
                        dict(os.environ))
                self.assertEqual(code, 0)
                self.assertTrue(server._qwen4_admin_guard_installed)
                self.assertEqual(
                    server.main_argv,
                    self.launcher.server_args(Path("/run/strata/run.json")))
                self.assertEqual(os.environ["STRATA_API_KEY"], "fixture-bearer")
                self.assertNotIn("API_KEY", os.environ)
                self.assertEqual(os.environ["ROCR_VISIBLE_DEVICES"], "0")
                self.assertNotIn("STRATA_SLOT_RAM_RESERVE_GIB", os.environ)
                chdir.assert_called_once_with(str(control))


class Q4LiteFlagPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_flags")

    def test_enable_q4lite_flags_patches_stub_qwen4_family(self):
        with tempfile.TemporaryDirectory() as temporary:
            control = Path(temporary)
            pkg = control / "strata_control"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("")
            (pkg / "qwen4_family.py").write_text(
                "STRATA_BUILD_FLAG_READY = {'parallel': False, 'ram_reserve': False, 'other': True}\n"
                "STRATA_SERVE_FLAGS = {'--existing': 1}\n"
                "STRATA_SERVE_IGNORED = frozenset({'--ple-io', '--other-ignored'})\n"
            )
            saved_modules = {
                name: sys.modules.get(name)
                for name in ("strata_control", "strata_control.qwen4_family")
            }
            for name in list(saved_modules):
                sys.modules.pop(name, None)
            try:
                with mock.patch.object(self.launcher, "CONTROL_DIR", control), \
                        mock.patch.object(sys, "path", list(sys.path)):
                    self.launcher.enable_q4lite_flags_for_this_build()
                    import strata_control.qwen4_family as patched
                    self.assertEqual(
                        patched.STRATA_BUILD_FLAG_READY,
                        {"parallel": True, "ram_reserve": True, "other": True},
                    )
                    self.assertEqual(
                        patched.STRATA_SERVE_FLAGS,
                        {
                            "--existing": 1,
                            "--ple-io": 1,
                            "--ram-budget-mib": 1,
                            "--elastic": 1,
                            "--kv-init-cells": 1,
                        },
                    )
                    self.assertEqual(
                        patched.STRATA_SERVE_IGNORED,
                        frozenset({"--other-ignored"}),
                    )
            finally:
                for name, mod in saved_modules.items():
                    if mod is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = mod


class ModelValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_models")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tokenizer_dir = self.root / "pack" / "tokenizer"
        self.tokenizer_dir.mkdir(parents=True)
        self.model = b"balanced-fixture-bytes"
        self.mtp = b"mtp-fixture-bytes"
        self.ple = b"ple-fixture-bytes"
        self.files = (
            (self.launcher.MODEL_FILE, len(self.model), digest(self.model)),
            (self.launcher.MTP_FILE, len(self.mtp), digest(self.mtp)),
            (self.launcher.PLE_FILE, len(self.ple), digest(self.ple)),
        )
        self.write_all()
        self.patches = [
            mock.patch.object(self.launcher, "MODEL_FILES", self.files),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def write_all(self):
        for name, data in ((self.launcher.MODEL_FILE, self.model),
                           (self.launcher.MTP_FILE, self.mtp),
                           (self.launcher.PLE_FILE, self.ple)):
            (self.root / name).write_bytes(data)
        for name in self.launcher.TOKENIZER_FILES:
            (self.tokenizer_dir / name).write_bytes(b"tokenizer-fixture")

    def test_complete_tree_passes_with_and_without_full_hashes(self):
        self.launcher.validate_model_files(self.root)
        self.launcher.validate_model_files(self.root, verify_hashes=True)

    def test_missing_model_file_fails_closed(self):
        (self.root / self.launcher.MODEL_FILE).unlink()
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.validate_model_files(self.root)

    def test_missing_tokenizer_file_fails_closed(self):
        (self.tokenizer_dir / "chat_template.jinja").unlink()
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.validate_model_files(self.root)

    def test_wrong_size_fails_closed(self):
        (self.root / self.launcher.MODEL_FILE).write_bytes(self.model + b"x")
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.validate_model_files(self.root)

    def test_files_are_not_fully_hashed_unless_opted_in(self):
        wrong = ("0" * 64,)
        files = (self.files[0][:2] + wrong, self.files[1], self.files[2])
        with mock.patch.object(self.launcher, "MODEL_FILES", files):
            self.launcher.validate_model_files(self.root)
            with self.assertRaises(self.launcher.PrepError):
                self.launcher.validate_model_files(self.root, verify_hashes=True)

    def test_manifest_is_checked_when_present(self):
        manifest = self.root / "SHA256SUMS"
        manifest.write_text(
            f"{self.files[0][2]}  {self.launcher.MODEL_FILE}\n"
            f"{self.files[1][2]}  {self.launcher.MTP_FILE}\n")
        self.launcher.validate_model_files(self.root, manifest=manifest)
        manifest.write_text(f"{'0' * 64}  {self.launcher.MODEL_FILE}\n")
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.validate_model_files(self.root, manifest=manifest)

    def test_malformed_manifest_fails_closed(self):
        manifest = self.root / "SHA256SUMS"
        manifest.write_text("not-a-checksum\n")
        with self.assertRaises(self.launcher.PrepError):
            self.launcher.validate_model_files(self.root, manifest=manifest)

    def test_absent_manifest_is_not_an_error(self):
        self.launcher.validate_model_files(
            self.root, manifest=self.root / "missing-SHA256SUMS")


class EngineCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_engine")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = Path(self.tmp.name) / "strata-q4-lite"
        self.engine.write_text("#!/bin/sh\n")

    def result(self, stdout="strata-q4-lite 0.1.75.1\n", returncode=0):
        return mock.Mock(returncode=returncode, stdout=stdout, stderr="")

    def test_accepts_the_pinned_q4_lite_engine(self):
        with mock.patch.object(self.launcher.subprocess, "run",
                               return_value=self.result()) as run:
            self.assertEqual(self.launcher.check_engine(self.engine),
                             "strata-q4-lite 0.1.75.1")
        self.assertEqual(run.call_args.args[0][0], str(self.engine))
        self.assertIn("--version", run.call_args.args[0])

    def test_rejects_wrong_binary_or_wrong_version(self):
        for output in ("strata 0.1.74\n", "strata-q4-lite 0.1.74\n", ""):
            with self.subTest(output=output):
                with mock.patch.object(self.launcher.subprocess, "run",
                                       return_value=self.result(stdout=output)):
                    with self.assertRaises(self.launcher.PrepError):
                        self.launcher.check_engine(self.engine)

    def test_rejects_a_failed_version_command(self):
        with mock.patch.object(self.launcher.subprocess, "run",
                               return_value=self.result(returncode=1)):
            with self.assertRaises(self.launcher.PrepError):
                self.launcher.check_engine(self.engine)


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_storage")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.models = self.base / "models"
        self.models.mkdir()
        self.sysfs = self.base / "sys"
        self.mountinfo = self.base / "mountinfo"

    def write_device(self, rotational, device="259:3", *, partition=False):
        node = self.sysfs / "dev" / "block" / device
        if partition:
            # The partition node's parent is the whole disk, which owns queue/.
            node.mkdir(parents=True)
            (node / "partition").write_text("3\n")
            node = node.parent
        else:
            node.mkdir(parents=True)
        (node / "queue").mkdir(parents=True, exist_ok=True)
        (node / "queue" / "rotational").write_text(rotational + "\n")

    def mount(self, device="259:3", mount=None):
        if mount is None:
            mount = str(self.base)
        self.mountinfo.write_text(
            f"36 35 {device} / {mount} rw,noatime - ext4 /dev/sda rw\n")

    def check(self):
        return self.launcher.require_non_rotational_storage(
            self.models, sysfs=self.sysfs, mountinfo=self.mountinfo)

    def test_accepts_nvme_and_reports_the_device(self):
        self.write_device("0")
        self.mount()
        storage = self.check()
        self.assertIs(storage["rotational"], False)
        self.assertEqual(storage["device"], "259:3")
        self.assertEqual(storage["mount"], str(self.base))

    def test_refuses_a_rotational_device(self):
        self.write_device("1", device="8:0")
        self.mount(device="8:0")
        with self.assertRaises(self.launcher.PrepError):
            self.check()

    def test_a_partition_resolves_to_its_whole_disk(self):
        self.write_device("0", device="259:3", partition=True)
        self.mount()
        self.assertIs(self.check()["rotational"], False)

    def test_unknown_storage_is_reported_not_guessed(self):
        self.mount()
        storage = self.check()
        self.assertIsNone(storage["rotational"])
        self.assertTrue(storage["reason"])
        self.mountinfo.unlink()
        storage = self.check()
        self.assertIsNone(storage["rotational"])

    def test_escaped_mount_points_are_decoded(self):
        spaced = self.base / "with space"
        spaced.mkdir()
        self.models = spaced / "models"
        self.models.mkdir()
        self.write_device("0", device="8:1")
        field = str(spaced).replace(" ", "\\040")
        self.mountinfo.write_text(
            f"36 35 8:1 / {field} rw - ext4 /dev/sda rw\n")
        storage = self.launcher.require_non_rotational_storage(
            spaced, sysfs=self.sysfs, mountinfo=self.mountinfo)
        self.assertEqual(storage["mount"], str(spaced))


class HealthcheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher("serve_qwen4_strata_health")

    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append(
                    (self.path, self.headers.get("Authorization")))
                status = self.server.statuses.get(self.path, 200)
                payload = self.server.payloads.get(self.path, {})
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.seen = []
        self.server.statuses = {}
        self.server.payloads = {}
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        origin = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.models_url = origin + "/v1/models"
        self.health_url = origin + "/health"
        self.key = "fixture-bearer-not-a-real-secret"

    def respond(self, *, models=None, health=None, statuses=None):
        self.server.statuses = dict(statuses or {})
        self.server.payloads = {
            "/v1/models": models if models is not None else {
                "object": "list",
                "data": [
                    {"id": self.launcher.MODEL_NAME, "status": {"value": "loaded"},
                     "max_model_len": 262144},
                    {"id": "qwen4-35b-a3b", "status": {"value": "loaded"},
                     "max_model_len": 262144},
                ],
            },
            "/health": health if health is not None else {
                "status": "ok", "service": "strata", "loaded": True,
                "max_context": 262144, "model": self.launcher.MODEL_NAME,
                "api_key": True,
            },
        }

    def test_authenticated_loaded_model_reports_ready(self):
        self.respond()
        payload = self.launcher.check_ready(
            self.models_url, self.health_url, self.key)
        self.assertTrue(payload["loaded"])
        self.assertEqual(self.server.seen, [
            ("/v1/models", f"Bearer {self.key}"),
            ("/health", None),
        ])

    def test_auth_failure_is_rejected_without_leaking_key(self):
        self.respond(statuses={"/v1/models": 401})
        with self.assertRaises(self.launcher.HealthError) as caught:
            self.launcher.check_ready(self.models_url, self.health_url, self.key)
        self.assertIn("401", str(caught.exception))
        self.assertNotIn(self.key, str(caught.exception))
        self.assertEqual(self.server.seen,
                         [("/v1/models", f"Bearer {self.key}")])

    def test_loading_or_missing_model_is_not_ready(self):
        cases = {
            "empty list": {"object": "list", "data": []},
            "unloaded": {"object": "list", "data": [{
                "id": "qwen4-35b-a3b", "status": {"value": "unloaded"},
                "max_model_len": 262144}]},
            "wrong context": {"object": "list", "data": [{
                "id": "qwen4-35b-a3b", "status": {"value": "loaded"},
                "max_model_len": 32768}]},
            "missing context": {"object": "list", "data": [{
                "id": "qwen4-35b-a3b", "status": {"value": "loaded"}}]},
            "wrong alias": {"object": "list", "data": [{
                "id": "other-model", "status": {"value": "loaded"},
                "max_model_len": 262144}]},
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                self.respond(models=payload)
                with self.assertRaises(self.launcher.HealthError):
                    self.launcher.check_ready(
                        self.models_url, self.health_url, self.key)

    def test_official_health_must_report_loaded_at_the_pinned_context(self):
        cases = {
            "loading": {"status": "ok", "service": "strata", "loaded": False,
                        "max_context": 262144, "model": "qwen4-35b-a3b-balanced"},
            "zero context": {"status": "ok", "service": "strata", "loaded": True,
                             "max_context": 0, "model": "qwen4-35b-a3b-balanced"},
            "wrong context": {"status": "ok", "service": "strata", "loaded": True,
                              "max_context": 32768, "model": "qwen4-35b-a3b-balanced"},
            "missing context": {"status": "ok", "service": "strata", "loaded": True,
                                "model": "qwen4-35b-a3b-balanced"},
            "wrong model": {"status": "ok", "service": "strata", "loaded": True,
                            "max_context": 262144, "model": "other-model"},
            "wrong service": {"status": "ok", "service": "other", "loaded": True,
                              "max_context": 262144, "model": "qwen4-35b-a3b-balanced"},
            "bad status": {"status": "loading", "service": "strata", "loaded": True,
                           "max_context": 262144, "model": "qwen4-35b-a3b-balanced"},
        }
        for name, health in cases.items():
            with self.subTest(case=name):
                self.respond(health=health)
                with self.assertRaises(self.launcher.HealthError):
                    self.launcher.check_ready(
                        self.models_url, self.health_url, self.key)

    def test_health_main_reads_key_from_environment_and_prints_no_secret(self):
        self.respond()
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(self.launcher, "models_url",
                               lambda: self.models_url), \
                mock.patch.object(self.launcher, "health_url",
                                  lambda: self.health_url), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = self.launcher.health_main({"API_KEY": self.key})
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertNotIn(self.key, stdout.getvalue() + stderr.getvalue())
        self.assertEqual(self.server.seen[-1][1], None)

    def test_health_main_missing_key_fails_without_request(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(self.launcher, "models_url",
                               lambda: self.models_url), \
                mock.patch.object(self.launcher, "health_url",
                                  lambda: self.health_url), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = self.launcher.health_main({})
        self.assertNotEqual(code, 0)
        self.assertIn("API_KEY", stderr.getvalue())
        self.assertEqual(self.server.seen, [])


class DockerfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOCKERFILE.read_text()

    def test_base_image_is_the_pinned_ubuntu_digest(self):
        self.assertTrue(self.text.startswith(
            "# Pinned, unqualified Qwen4-35B-A3B Strata serving candidate"))
        self.assertIn(f"FROM ubuntu:24.04@{BASE_DIGEST}", self.text)
        self.assertEqual(self.text.count("FROM "), 1)

    def dockerfile_args(self):
        args = {}
        for line in self.text.splitlines():
            match = re.fullmatch(
                r"\s*ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)", line)
            if match:
                args[match.group(1)] = match.group(2).strip()
        return args

    def expand_arg_template(self, value, args):
        def replace(match):
            name = match.group(1)
            self.assertIn(name, args)
            return args[name]
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", replace, value)

    def test_release_assets_are_downloaded_and_sha_verified(self):
        args = self.dockerfile_args()
        engine_template = (
            "https://github.com/Niko1221/Strata/releases/download/"
            "${STRATA_RELEASE}/${ENGINE_ASSET}")
        control_template = (
            "https://github.com/Niko1221/Strata/releases/download/"
            "${STRATA_RELEASE}/${CONTROL_ASSET}")
        self.assertIn(f'"{engine_template}"', self.text)
        self.assertIn(f'"{control_template}"', self.text)
        self.assertEqual(
            self.expand_arg_template(engine_template, args), ENGINE_URL)
        self.assertEqual(
            self.expand_arg_template(control_template, args), CONTROL_URL)
        self.assertEqual(args["STRATA_RELEASE"], "v0.2.28")
        self.assertEqual(
            args["ENGINE_ASSET"],
            "strata-q4-lite-0.1.75.1-linux-x86_64-hip-rx7900.tar.gz")
        self.assertEqual(
            args["CONTROL_ASSET"], "strata-control-0.1.75.2-linux-x86_64.tar.gz")
        self.assertEqual(args["ENGINE_SHA256"], ENGINE_SHA256)
        self.assertEqual(args["CONTROL_SHA256"], CONTROL_SHA256)
        self.assertEqual(args["ENGINE_BYTES"], ENGINE_BYTES)
        self.assertEqual(args["CONTROL_BYTES"], CONTROL_BYTES)
        for name in ("ENGINE_SHA256", "CONTROL_SHA256",
                     "ENGINE_BYTES", "CONTROL_BYTES"):
            with self.subTest(variable=name):
                self.assertIn("${" + name + "}", self.text)
        self.assertIn("sha256sum -c -", self.text)
        self.assertIn("stat -c%s", self.text)

    def test_generated_trees_are_never_copied(self):
        self.assertNotIn(".generated", self.text)
        self.assertNotIn("COPY strata-", self.text)
        self.assertNotIn("COPY *.tar.gz", self.text)

    def test_q4_lite_engine_is_the_runtime_binary(self):
        self.assertIn("test -x /opt/strata-engine/strata-q4-lite", self.text)
        self.assertIn("/opt/strata-engine/strata-q4-lite --version", self.text)
        self.assertIn("grep -qx 'strata-q4-lite 0.1.75.1'", self.text)
        entrypoint = re.search(r'^ENTRYPOINT.*$', self.text, re.MULTILINE)
        self.assertIsNotNone(entrypoint)
        self.assertIn("/usr/local/lib/serve-qwen4-strata.py",
                      entrypoint.group(0))
        self.assertNotIn("strata-q4-lite", entrypoint.group(0))
        active = "\n".join(line for line in self.text.splitlines()
                           if not line.lstrip().startswith("#"))
        self.assertNotIn("ENTRYPOINT [\"/opt/strata-engine/strata-q4-lite\"",
                         active)

    def test_official_control_is_smoke_checked(self):
        self.assertIn("import serve.server", self.text)
        self.assertIn("-m serve.server --help", self.text)
        self.assertIn("/opt/strata-control/python/bin/python3", self.text)
        self.assertIn("py_compile", self.text)

    def test_runtime_contract_and_no_secret_interface(self):
        self.assertIn("EXPOSE 8080", self.text)
        self.assertIn("HEALTHCHECK", self.text)
        self.assertIn("--healthcheck", self.text)
        self.assertIn("STOPSIGNAL SIGTERM", self.text)
        self.assertIn('CMD ["--serve"]', self.text)
        self.assertNotIn("--api-key", self.text)
        self.assertNotIn("API_KEY=", self.text)
        self.assertNotRegex(self.text, r"curl[^\n|]*\|\s*(?:ba)?sh\b")
        self.assertNotIn("pip install", self.text)


class ComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = RECIPE.read_text()
        cls.compose = yaml.safe_load(cls.text)
        cls.service = cls.compose["services"]["inkling"]

    def test_recipe_is_a_single_service_for_the_existing_target(self):
        self.assertEqual(set(self.compose["services"]), {"inkling"})
        self.assertNotIn("networks", self.compose)
        self.assertNotIn("labels", self.service)
        self.assertNotIn("network_mode", self.service)
        self.assertTrue((RECIPE_DIR / "coolify.json").is_file())
        self.assertTrue((RECIPE_DIR / "qualification.json").is_file())
        self.assertNotIn(".generated", self.text)
        self.assertNotIn("traefik", self.text.lower())
        self.assertNotIn("caddy", self.text.lower())
        self.assertNotIn("18081", self.text)

    def test_image_build_and_launch_are_pinned(self):
        self.assertEqual(self.service["image"],
                         "qwen4-candidate:strata-0.1.75.1-balanced-262k")
        self.assertEqual(self.service["pull_policy"], "never")
        self.assertEqual(self.service["build"]["context"], "../../..")
        self.assertEqual(self.service["build"]["dockerfile"],
                         "Dockerfile.qwen4-strata")
        self.assertEqual(self.service["entrypoint"], [
            "/opt/strata-control/python/bin/python3",
            "/usr/local/lib/serve-qwen4-strata.py",
        ])
        self.assertEqual(self.service["command"], ["--serve"])
        self.assertEqual(self.service["restart"], "unless-stopped")
        self.assertEqual(self.service["stop_grace_period"], "5m")

    def test_healthcheck_checks_ready_not_just_health(self):
        healthcheck = self.service["healthcheck"]
        self.assertEqual(healthcheck["test"], [
            "CMD",
            "/opt/strata-control/python/bin/python3",
            "/usr/local/lib/serve-qwen4-strata.py",
            "--healthcheck",
        ])
        self.assertEqual(healthcheck["interval"], "30s")
        self.assertEqual(healthcheck["timeout"], "10s")
        self.assertEqual(healthcheck["start_period"], "30m")
        self.assertEqual(healthcheck["retries"], 3)

    def test_devices_groups_and_resource_limits_are_the_candidate(self):
        self.assertEqual(self.service["devices"], ["/dev/kfd", "/dev/dri"])
        self.assertEqual(self.service["group_add"], ["985", "989"])
        self.assertEqual(self.service["shm_size"], "1gb")
        self.assertEqual(self.service["mem_limit"], "26g")
        self.assertEqual(self.service["memswap_limit"], "26g")
        self.assertEqual(self.service["cpu_shares"], 512)

    def test_only_the_bearer_and_the_fixed_pins_are_environment(self):
        environment = self.service["environment"]
        self.assertEqual(set(environment), {
            "API_KEY", "ROCR_VISIBLE_DEVICES",
            "TOTAL_CONTEXT", "PARALLEL", "KV_UNIFIED"})
        self.assertEqual(environment["API_KEY"], "${API_KEY:?set API_KEY}")
        self.assertEqual(environment["ROCR_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["TOTAL_CONTEXT"], "1048576")
        self.assertEqual(environment["PARALLEL"], "4")
        self.assertEqual(environment["KV_UNIFIED"], "0")
        self.assertFalse(any("POLICY" in key or "MAX_CONTEXT" in key
                             for key in environment))

    def test_model_mount_is_read_only_and_never_created(self):
        volumes = self.service["volumes"]
        self.assertEqual(len(volumes), 1)
        volume = volumes[0]
        self.assertEqual(volume["type"], "bind")
        self.assertEqual(volume["source"], "/home/ash/models/qwen4-strata-native")
        self.assertEqual(volume["target"], "/models")
        self.assertTrue(volume["read_only"])
        self.assertFalse(volume["bind"]["create_host_path"])

    def test_single_diagnostics_port_is_loopback_only(self):
        self.assertEqual(self.service["ports"], ["127.0.0.1:18080:8080"])
        self.assertEqual(self.service["expose"], ["8080"])
        self.assertEqual(self.service["tmpfs"], ["/run:size=64m,mode=0700"])

    def test_logging_is_bounded(self):
        logging = self.service["logging"]
        self.assertEqual(logging["driver"], "json-file")
        self.assertEqual(logging["options"]["max-size"], "10m")
        self.assertEqual(logging["options"]["max-file"], "3")


class FilesAndScopeTests(unittest.TestCase):
    def test_expected_new_files_exist(self):
        for path in (DOCKERFILE, LAUNCHER, RECIPE, TEST_FILE):
            with self.subTest(path=path):
                self.assertTrue(path.is_file())

    def test_no_coolify_metadata_or_generated_recipe_path(self):
        self.assertTrue((RECIPE_DIR / "coolify.json").is_file())
        self.assertTrue((RECIPE_DIR / "qualification.json").is_file())
        for path in (DOCKERFILE, RECIPE):
            self.assertNotIn(".generated", path.read_text())


if __name__ == "__main__":
    unittest.main()
