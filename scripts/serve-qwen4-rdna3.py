"""Run the local RX 7900 XT Qwen4 RDNA3 profile with Strata Control."""

import json
import os
import sys
from pathlib import Path

import strata_http as http_control

CONFIG = Path("/opt/run.json")
MODELS = Path("/models")
MANIFEST = Path("/opt/model.json")


def check_inputs(root):
    http_control.require_non_rotational_storage(root)
    for name, pin in json.loads(MANIFEST.read_text()).items():
        path = root / name
        if path.stat().st_size != pin["size"]:
            raise ValueError(f"wrong size for {name}")
        if http_control.sha256_file(path) != pin["sha256"]:
            raise ValueError(f"wrong digest for {name}")


def ready(engine, config):
    return (
        engine.get("model") == config["model_name"]
        and engine.get("drafting") == "mtp"
        and engine.get("batch_slots") == config["parallel"]
        and engine.get("max_context") == 262144
        and engine.get("kv") == "q4_0"
        and engine.get("kv_resident") == 180224
        and engine.get("images") is False
        and engine.get("expert_slots") == 10240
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
        sys.exit(f"qwen4-rdna3: {error}")
