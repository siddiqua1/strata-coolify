#!/usr/bin/env python3
"""Start the pinned Qwen4 candidate with Strata's Loop add-on enabled.

EXPERIMENT ONLY.  This is not a deployment path and nothing in the recipe uses
it.  The shipped launcher deliberately refuses Loop for this build and card:
Control 0.1.75.0's one Loop table has ``LOOP_READY[("gguf", "hip")] = False``,
because Strata has runtime-tested the GGUF Loop on CUDA and Metal, not on AMD,
and because Loop runs one request at a time in this engine (``strata generate:
--loop-adapter does not support --batch > 0 yet``).

What this wrapper changes, and nothing else:

* the fixed profile becomes one slot (``--batch 1``) at ``LOOP_CTX``;
* with ``LOOP_ADAPTER`` set it flips the one Loop table entry, writes the
  config's Loop key, and appends the engine's own three Loop flags so the
  experiment controls T explicitly instead of Strata's own ``LOOP_STEPS = 2``.

Everything else (model layout, PLE, expert profile, KV, storage checks, the
bearer handover) is the shipped launcher's own ``build_config``.

Run from the host with the model tree and the adapter mounted read-only::

    docker run --rm --name qwen4-loop \\
      --device /dev/kfd --device /dev/dri --group-add 985 --group-add 989 \\
      --shm-size 1g --memory 26g --memory-swap 26g \\
      -v /home/ash/models/qwen4-strata:/models:ro \\
      -v "$PWD/experiments/qwen4-strata/loop:/probe:ro" \\
      -v "$ADAPTER:/loop/adapter.safetensors:ro" \\
      -e API_KEY -e ROCR_VISIBLE_DEVICES=0 -e STRATA_SLOT_RAM_RESERVE_GIB=3 \\
      -e LOOP_CTX=131072 -e LOOP_ADAPTER=/loop/adapter.safetensors -e LOOP_PASSES=3 \\
      -p 127.0.0.1:18081:8080 \\
      --entrypoint /opt/strata-control/python/bin/python3 \\
      qwen4-candidate:strata-0.1.74.1-q4-192k /probe/run-loop-server.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

LAUNCHER = "/usr/local/lib/serve-qwen4-strata.py"
CONTROL = "/opt/strata-control"


def load_launcher():
    """Import the shipped launcher as a module without running it."""
    spec = importlib.util.spec_from_file_location("qwen4_launcher", LAUNCHER)
    if spec is None or spec.loader is None:            # pragma: no cover - image check
        raise SystemExit("run-loop-server: the shipped launcher is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loop_config(env):
    """(adapter path or None, passes) from the experiment environment."""
    adapter = (env.get("LOOP_ADAPTER") or "").strip() or None
    try:
        passes = int(env.get("LOOP_PASSES") or 3)
    except ValueError:
        raise SystemExit("run-loop-server: LOOP_PASSES must be an integer")
    if passes < 2 or passes > 3:
        # The engine accepts 2..8 in general and 2..3 for this dual-coda file.
        raise SystemExit("run-loop-server: LOOP_PASSES must be 2 or 3 here")
    return adapter, passes


def main() -> int:
    env = dict(os.environ)
    launcher = load_launcher()

    try:
        context = int(env.get("LOOP_CTX") or 131072)
        resident = int(env.get("LOOP_KV_RESIDENT") or 8192)
    except ValueError:
        raise SystemExit("run-loop-server: LOOP_CTX / LOOP_KV_RESIDENT must be integers")

    launcher.MAX_CONTEXT = context
    launcher.BATCH = 1                    # Loop is single-request in this engine.
    launcher.PARALLEL = 1
    launcher.KV_RESIDENT = resident

    adapter, passes = loop_config(env)
    original = launcher.build_config

    def build_config(environ, run_dir):
        config = original(environ, run_dir)
        if adapter:
            # The engine refuses ANY batch mode with a loop adapter
            # ("strata generate: --loop-adapter does not support --batch > 0
            # yet"), including --batch 1: Loop runs the single-request path.
            args, index = [], 0
            while index < len(config["args"]):
                if config["args"][index] == "--batch":
                    index += 2
                    continue
                args.append(config["args"][index])
                index += 1
            config["args"] = args + [
                "--loop-adapter", adapter,
                "--loop-passes", str(passes),
                "--loop-coda", "universal",      # GGUF / Ultra / Balanced
            ]
            config[launcher_loop_key()] = adapter
        return config

    launcher.build_config = build_config

    if adapter:
        sys.path.insert(0, CONTROL)
        from strata_control import qwen4_family
        # The one table Control reads; the experiment is the only thing that
        # flips it, and only in this process.
        qwen4_family.LOOP_READY[("gguf", "hip")] = True
        qwen4_family.LOOP_STEPS = passes

    return launcher.main(["--serve"])


def launcher_loop_key() -> str:
    """Control's run-config key for the Loop file (qwen4_family.LOOP_CONFIG_KEY)."""
    sys.path.insert(0, CONTROL)
    from strata_control import qwen4_family
    return qwen4_family.LOOP_CONFIG_KEY


if __name__ == "__main__":
    sys.exit(main())
