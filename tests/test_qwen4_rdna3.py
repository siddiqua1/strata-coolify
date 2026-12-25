"""Offline checks for the private Strata candidate."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes/archlinux/qwen4-rdna3"
SCRIPTS = ROOT / "scripts"
CONFIG = json.loads((RECIPE / "run.json").read_text())
HTTP = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "serve-qwen4-strata.py")))
with patch.dict(sys.modules, strata_http=HTTP):
    launcher = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "serve-qwen4-rdna3.py")))
qualify = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "qualify-qwen4-rdna3.py")))
projection = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "deployment_recipe.py")))


class Rdna3Tests(unittest.TestCase):
    def test_fixed_profile(self):
        args = CONFIG["args"]
        for flag, value in {
            "--batch": "3",
            "--max-context": "262144",
            "--kv-resident": "180224",
            "--prefill": "1024",
            "--vram-reserve-mib": "1024",
            "--prompt-cache": "6",
            "--ram-keep-gib": "8",
            "--mtp": "/models/mtp.rt",
            "--ple-gguf": "/models/ple.gguf",
            "--spec": "4",
            "--mtp-q4": "all",
            "--mtp-draft-vocab": "/models/dflash2/draft_vocab.bin",
        }.items():
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], value)
        for flag in (
            "--no-kv-grow",
            "--no-prefill-borrow",
            "--batch-mtp",
            "--resident-experts",
        ):
            self.assertIn(flag, args)
        for name in (
            "GRAPH",
            "FUSE",
            "QSA",
            "STAGEFUSE",
            "VERIFY_KERNELS",
            "ROWS",
            "MAPPED_ADMISSION",
            "KV_PREFIX",
            "BATCH_SPEC",
            "SPEC_OVERLAP",
            "SFX_FAST",
            "REQUIRE_ALL_EXPERTS",
        ):
            self.assertEqual(CONFIG["env"]["STRATA_RDNA3_" + name], "1")
        self.assertEqual(CONFIG["env"]["STRATA_RDNA3_SFX_CAP"], "8")
        self.assertEqual(CONFIG["env"]["STRATA_RDNA_Q80_WMMA"], "0")
        self.assertEqual(CONFIG["env"]["STRATA_SH_STREAM"], "1")
        self.assertEqual(CONFIG["env"]["STRATA_SIDE_MIXER"], "1")
        self.assertEqual(CONFIG["env"]["STRATA_BATCH_SIDE_MIXER"], "1")
        self.assertEqual(CONFIG["env"]["STRATA_BATCH_MTP_SUFFIX"], "1")
        self.assertEqual(CONFIG["env"]["STRATA_BATCH_MTP_DEPTH"], "1")
        self.assertEqual(CONFIG["env"]["STRATA_SLOT_KV_ELASTIC"], "0")
        self.assertNotIn("API_KEY", CONFIG["env"])
        self.assertEqual(CONFIG["aliases"], [qualify.MODEL])

    def test_failed_admission_and_draft_fallback_are_unhealthy(self):
        engine = {
            "model": CONFIG["model_name"],
            "drafting": "mtp",
            "batch_slots": 3,
            "max_context": 262144,
            "kv": "q4_0",
            "images": False,
            "kv_resident": 180224,
            "expert_slots": 10240,
        }
        self.assertTrue(launcher.ready(engine, CONFIG))
        for key, bad in {
            "drafting": "off",
            "batch_slots": 2,
            "max_context": 131072,
            "kv": "f16",
            "kv_resident": 192512,
            "images": True,
            "expert_slots": 10198,
        }.items():
            self.assertFalse(launcher.ready({**engine, key: bad}, CONFIG))

    def test_input_pins(self):
        pins = json.loads((RECIPE / "model.json").read_text())
        self.assertEqual(
            pins["ple.gguf"],
            {
                "size": 40960917696,
                "sha256": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
            },
        )
        self.assertEqual(
            pins["dflash2/draft_vocab.bin"],
            {
                "size": 425196,
                "sha256": "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91",
            },
        )
        self.assertIn("mtp.rt/experts.bin", pins)
        self.assertIn("pack/tokenizer/tokenizer.json", pins)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest"
            manifest.write_text(json.dumps({"ple.gguf": {"size": 2, "sha256": "bad"}}))
            with (
                patch.dict(launcher.check_inputs.__globals__, MANIFEST=manifest),
                patch.object(HTTP, "require_non_rotational_storage"),
            ):
                for data, error in [(b"x", "wrong size"), (b"xx", "wrong digest")]:
                    (root / "ple.gguf").write_bytes(data)
                    with self.assertRaisesRegex(ValueError, error):
                        launcher.check_inputs(root)

    def test_no_arguments_or_key_override(self):
        self.assertEqual(launcher.main(["--serve", "--batch", "1"]), 2)
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(ValueError):
            launcher.main(["--serve"])

    def test_same_target_and_projection(self):
        bundle = projection.project("archlinux", "qwen4-rdna3")
        avalon = projection.project("archlinux", "qwen4-avalon")
        self.assertNotEqual(bundle["target"]["image_id"], avalon["target"]["image_id"])
        for key, value in avalon["target"].items():
            if key != "image_id":
                self.assertEqual(bundle["target"][key], value)
        service = bundle["compose"]["services"]["inkling"]
        self.assertNotIn("build", service)
        self.assertEqual(service["ports"], ["127.0.0.1:18080:8080"])
        self.assertEqual(service["environment"]["PARALLEL"], "3")
        self.assertEqual(service["environment"]["TOTAL_CONTEXT"], "786432")
        (mount,) = service["volumes"]
        self.assertEqual(mount["source"], "/home/ash/models/qwen4-rdna3")
        self.assertTrue(mount["read_only"])
        self.assertFalse(mount["bind"]["create_host_path"])
        local = yaml.safe_load((RECIPE / "compose.yaml").read_text())["services"][
            "inkling"
        ]
        self.assertEqual(local["build"]["dockerfile"], "Dockerfile.qwen4-rdna3")

    def test_three_moving_decoders_required(self):
        for final, valid in [
            ([50, 50, 50], True),
            ([50, 50, 1], False),
            ([50, 50], False),
        ]:
            window = qualify.ThreeDecoders()
            for t, counters in enumerate(([1, 1, 1], final)):
                window.observe(
                    t,
                    [
                        {"slot": i, "state": "decoding", "generated": n}
                        for i, n in enumerate(counters)
                    ],
                )
            self.assertEqual(window.report()["valid_rate"], valid)

    def test_smoke_requires_401_and_alias(self):
        client = MagicMock()
        client.chat_json.return_value = {"message": {"content": "OK"}}
        with patch.object(qualify.q.Client, "_open_raw") as request:
            for code in (403, 401):
                request.side_effect = HTTPError(qualify.URL, code, "denied", {}, None)
                if code == 403:
                    with self.assertRaises(qualify.q.QualificationError):
                        qualify.smoke(client)
                else:
                    self.assertEqual(qualify.smoke(client)["anonymous"], 401)
            client.model_info.assert_called_once_with(qualify.MODEL)

    def test_retrieval_checks_all_slots_and_replays_history(self):
        client = MagicMock()
        codes = ["alpha", "beta", "gamma"]
        docs = [([{"role": "user", "content": "archive"}], codes)] * 3

        def chat(payload):
            follow = len(payload["messages"]) > 1
            return {
                "usage": {"prompt_tokens": 250000 + int(follow)},
                "message": {
                    "role": "assistant",
                    "content": "OK" if follow else " ".join(codes),
                },
            }

        client.chat_json.side_effect = chat
        with patch.dict(
            qualify.concurrent.__globals__, document=MagicMock(side_effect=docs)
        ):
            self.assertEqual(qualify.concurrent(client, 250000)["hits"], [3, 3, 3])
        self.assertEqual(len(client.chat_json.call_args.args[0]["messages"]), 3)
