"""Offline checks for the local RX 7900 XT experiment."""

import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes/archlinux/qwen4-gfx1100"
CONFIG = json.loads((RECIPE / "run.json").read_text())
HTTP = SimpleNamespace(**runpy.run_path(str(ROOT / "scripts/serve-qwen4-strata.py")))
with patch.dict(sys.modules, strata_http=HTTP):
    LAUNCHER = runpy.run_path(str(ROOT / "scripts/serve-qwen4-gfx1100.py"))


class Gfx1100Tests(unittest.TestCase):
    def test_drafter_is_explicit_and_uses_qwen4_inputs(self):
        args = CONFIG["args"]
        self.assertEqual(CONFIG["drafting"], "manual")
        self.assertEqual(CONFIG["exe"], "/opt/strata-engine/strata")
        self.assertEqual(CONFIG["backend"], "hip")
        self.assertEqual(CONFIG["parallel"], 1)
        self.assertNotIn("--mtp", args)
        self.assertIn("--resident-experts", args)
        for flag, expected in {
            "--draft": "dflash2",
            "--draft-model": "/models/" + LAUNCHER["DRAFT"],
            "--draft-tap": "block-input",
            "--draft-fallback": "none",
            "--mtp-draft-vocab": "/models/dflash2/draft_vocab.bin",
            "--max-context": "131072",
            "--kv": "q4_0",
            "--memory-limit-mib": "11264",
        }.items():
            with self.subTest(flag=flag):
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag) + 1], expected)

    def test_local_only(self):
        service = yaml.safe_load((RECIPE / "compose.yaml").read_text())["services"][
            "qwen4"
        ]
        self.assertEqual(service["ports"], ["127.0.0.1:18080:8080"])
        self.assertEqual(service["mem_limit"], "11g")
        self.assertEqual(service["memswap_limit"], service["mem_limit"])
        (mount,) = service["volumes"]
        self.assertEqual(mount["target"], "/models")
        self.assertTrue(mount["read_only"])
        self.assertFalse(mount["bind"]["create_host_path"])
        self.assertFalse((RECIPE / "coolify.json").exists())

    def test_refuses_fallback_or_wrong_context(self):
        engine = {
            "model": CONFIG["model_name"],
            "drafting": "dflash2",
            "max_context": 131072,
            "kv": "q4_0",
        }
        self.assertTrue(LAUNCHER["ready"](engine, CONFIG))
        for key, value in {
            "drafting": "mtp",
            "model": "other",
            "max_context": 8192,
            "kv": "fp16",
        }.items():
            self.assertFalse(LAUNCHER["ready"]({**engine, key: value}, CONFIG))

    def test_bad_drafter_fails_before_start(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(LAUNCHER["SIZES"], {"tiny.gguf": 10}, clear=True),
        ):
            root = Path(directory)
            for name, size in LAUNCHER["SIZES"].items():
                path = root / name
                path.parent.mkdir(exist_ok=True)
                with path.open("wb") as file:
                    file.truncate(size)
            draft = root / LAUNCHER["DRAFT"]
            draft.parent.mkdir()
            draft.write_bytes(b"wrong family")
            with (
                patch.object(HTTP, "require_non_rotational_storage"),
                self.assertRaisesRegex(ValueError, "wrong digest"),
            ):
                LAUNCHER["check_inputs"](root)


class ScreenTests(unittest.TestCase):
    sample = staticmethod(
        runpy.run_path(str(ROOT / "experiments/qwen4-gfx1100/screen.py"))["sample"]
    )

    def test_exact_copy_and_accounting(self):
        response = {
            "usage": {"completion_tokens": 4},
            "message": {"content": "a = 2"},
            "finish_reason": "stop",
            "document": {
                "timings": {
                    "predicted_n": 4,
                    "predicted_per_second": 100,
                    "prompt_per_second": 200,
                    "cache_n": 0,
                    "draft_n": 3,
                    "draft_n_accepted": 2,
                }
            },
        }
        client = SimpleNamespace(chat_json=lambda payload: response)
        row = self.sample(client, "copy", 12, "a = 2")
        self.assertEqual(row["accepted"], 2)
        self.assertNotIn("a = 2", json.dumps(row))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.sample(client, "copy", 12, "a = 3")
        response["usage"]["completion_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "accounting"):
            self.sample(client, "copy", 12, "a = 2")
