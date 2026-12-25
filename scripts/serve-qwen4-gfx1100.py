"""Run the local RX 7900 XT Qwen4 experiment with Strata Control."""

import json
import os
import sys
from pathlib import Path

import strata_http as http_control

CONFIG = Path("/opt/run.json")
MODELS = Path("/models")
DRAFT = "dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
HASHES = {
    DRAFT: "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b",
    "dflash2/draft_vocab.bin": "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91",
    "pack/index.txt": "cda484031805ebddd499b5fb6c7b92e71f44e33a58462de312d6ff639d54c8fb",
    "pack/native_experts.txt": "ca13865bf0ff3a542dd4a2221373d8ae3e5d3e68a225429e30f6d90f904fe9be",
    "profile.bin": "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c",
}
SIZES = {
    "trunk40-gsq-rco-q3_k_xxs.gguf": 13973740864,
    "ple.gguf": 21760487616,
    "pack/dense.bin": 1868714496,
}


def check_inputs(root):
    http_control.require_non_rotational_storage(root)
    for name, size in SIZES.items():
        if (root / name).stat().st_size != size:
            raise ValueError(f"wrong size for {name}")
    for name, digest in HASHES.items():
        if http_control.sha256_file(root / name) != digest:
            raise ValueError(f"wrong digest for {name}")


def ready(engine, config):
    return (
        engine.get("model") == config["model_name"]
        and engine.get("drafting") == "dflash2"
        and engine.get("max_context") == 131072
        and engine.get("kv") == "q4_0"
    )


def main(args):
    if args not in (["--healthcheck"], ["--serve"]):
        return 2
    key = http_control.api_key_from_env(os.environ)
    if args == ["--healthcheck"]:
        health = http_control._get_json(http_control.health_url(), None, timeout=4)
        if health.get("loaded") is not True or health.get("api_key") is not True:
            return 1
        metrics = http_control._get_json(
            "http://127.0.0.1:8080/metrics", key, timeout=4
        )
        return 0 if ready(metrics["engine"], json.loads(CONFIG.read_text())) else 1
    check_inputs(MODELS)
    return http_control.run_server(CONFIG, key, os.environ)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (
        OSError,
        KeyError,
        ValueError,
        http_control.HealthError,
        http_control.PrepError,
    ) as error:
        sys.exit(f"qwen4-gfx1100: {error}")
