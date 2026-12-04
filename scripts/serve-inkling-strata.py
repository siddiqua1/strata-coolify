#!/usr/bin/env python3
"""Prepare and launch the pinned Strata Inkling HTTP serving candidate.

The image builds the bounded ``strata-inkling`` HIP engine from the pinned
source and installs the official ``strata-control`` Python terminal.  This
launcher is deliberately small: validate the candidate's fixed environment,
export the chat template from the mounted ``.strata`` pack (CPU metadata only),
materialise the tokenizer directory from the first-party HF tokenizer baked into
the image, write a private run config, and hand the process to the runtime
adapter that verifies the native marker and installs the KV policy before the
official HTTP server starts.

The bounded engine enforces the ``STRATA_KV_*`` values; the launcher validates
the one-long/three-short invariant here (the qualified token budget is fixed;
its split is the recipe's choice) and passes the same values to the adapter.
Coalescing and the solo GEN path stay off so neither can bypass the policy.
The run config keeps the official fit_max_tokens default (a reply budget is
shortened to the room left) and pins the 0.1.70 thinking default to none; a
request that names its own level still wins.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ENGINE_DIR = Path("/opt/strata-engine")
ENGINE_EXE = ENGINE_DIR / "strata-inkling"
CONTROL_DIR = Path("/opt/strata-control")
PYTHON = CONTROL_DIR / "python" / "bin" / "python3"
RUNTIME_ADAPTER = Path("/usr/local/lib/inkling_strata_runtime.py")
MODELS_DIR = Path("/models")
BAKED_TOKENIZER = Path("/opt/strata-tokenizer/tokenizer.json")
RUN_DIR = Path("/run/strata")

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8080

MODEL_FILE = "Inkling-2-Mini-SQ-10.strata"
MODEL_ALIAS = "inkling-2-mini"
MAX_CONTEXT = 262144
PARALLEL = 4
KV_CACHE_TYPE = "fp8"
DRAFT_MODE = "off"
GPU_EXPERTS_GIB = 8.6
CPU_EXPERTS_GIB = 0.0
CPU_THREADS = 6

# The one-long/three-short policy.  The budget is the long slot plus the three
# short slots: 262144 + 3 * 32768 = 360448 by default.  The budget is the
# memory-qualified total (5632 FP8 pages per visit); any 64-aligned split with
# short slots of at least 32768 is accepted, e.g. 163840 + 3 * 65536 for agent
# traffic.  These values are validated here, not implemented by the stock engine.
KV_TOKEN_BUDGET = 360448
KV_SHORT_CONTEXT = 32768
MIN_SHORT_CONTEXT = 32768
KV_LONG_SLOT = 0
KV_STRICT_DEVICE = 1
KV_PREALLOCATE = 1
COALESCE_PREFILL = 0
PARALLEL_SOLO = 0
REASONING_EFFORT = "none"

_MODEL_FILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_MODEL_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*\Z")
_GPU_VISIBLE_RE = re.compile(r"[0-9]+(?:,[0-9]+)*\Z")
_TOKENIZER_FILES = (
    "vocab.json",
    "merges.txt",
    "token_type.json",
    "tokenizer.json",
    "chat_template.jinja",
)


class ConfigError(ValueError):
    """A malformed or policy-incompatible environment value."""


class PrepError(RuntimeError):
    """Runtime metadata (tokenizer) could not be prepared safely."""


def _raw(env, name: str, default: str) -> str:
    value = env.get(name, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name} must be a non-empty string")
    return value


def _whole(env, name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = _raw(env, name, str(default)).strip()
    if not re.fullmatch(r"[+-]?\d+", raw):
        raise ConfigError(f"{name} must be a whole number")
    value = int(raw, 10)
    if value < minimum or value > maximum:
        raise ConfigError(f"{name} is outside the supported range")
    return value


def _number(env, name: str, default: float, *, positive: bool) -> float:
    raw = _raw(env, name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite")
    if value < 0 or (positive and value == 0):
        expectation = "positive" if positive else "non-negative"
        raise ConfigError(f"{name} must be {expectation}")
    return value


def _model_filename(value: str) -> str:
    name = value.strip()
    if not name or not _MODEL_FILE_RE.fullmatch(name):
        raise ConfigError(
            "MODEL_FILE must be a plain model filename without a directory")
    return name


def _model_alias(value: str) -> str:
    alias = value.strip()
    if alias != value or not alias or not _MODEL_ALIAS_RE.fullmatch(alias):
        raise ConfigError("MODEL_ALIAS must be a plain model name")
    if len(alias) > 128:
        raise ConfigError("MODEL_ALIAS is too long")
    return alias


def _kv_policy(env) -> tuple[int, int, int, int, int]:
    budget = _whole(env, "STRATA_KV_TOKEN_BUDGET", KV_TOKEN_BUDGET,
                    minimum=1, maximum=2**31 - 1)
    short = _whole(env, "STRATA_KV_SHORT_CONTEXT", KV_SHORT_CONTEXT,
                   minimum=1, maximum=MAX_CONTEXT)
    long_slot = _whole(env, "STRATA_KV_LONG_SLOT", KV_LONG_SLOT,
                       minimum=0, maximum=PARALLEL - 1)
    strict = _whole(env, "STRATA_KV_STRICT_DEVICE", KV_STRICT_DEVICE,
                    minimum=0, maximum=1)
    preallocate = _whole(env, "STRATA_KV_PREALLOCATE", KV_PREALLOCATE,
                         minimum=0, maximum=1)
    return budget, short, long_slot, strict, preallocate


def _coalesce_prefill(env) -> int:
    value = _whole(env, "STRATA_COALESCE_PREFILL", COALESCE_PREFILL,
                   minimum=0, maximum=1)
    if value != COALESCE_PREFILL:
        raise ConfigError(
            "STRATA_COALESCE_PREFILL must be 0 so batch coalescing cannot "
            "bypass the KV policy")
    return value


def _parallel_solo(env) -> int:
    value = _whole(env, "STRATA_PARALLEL_SOLO", PARALLEL_SOLO,
                   minimum=0, maximum=1)
    if value != PARALLEL_SOLO:
        raise ConfigError(
            "STRATA_PARALLEL_SOLO must be 0; the adapter forces BGEN so short "
            "slots progress during a long prefill")
    return value


def _number_text(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def build_config(env, run_dir) -> dict:
    """Return the official run config for *env* without touching the filesystem.

    ``run_dir`` decides where the tokenizer will be materialised.  The bearer is
    intentionally not part of the result: it travels only in the child
    environment as ``STRATA_API_KEY``.
    """
    model_file = _model_filename(_raw(env, "MODEL_FILE", MODEL_FILE))
    alias = _model_alias(_raw(env, "MODEL_ALIAS", MODEL_ALIAS))
    max_context = _whole(env, "MAX_CONTEXT", MAX_CONTEXT,
                         minimum=1, maximum=2**31 - 1)
    parallel = _whole(env, "PARALLEL", PARALLEL, minimum=1, maximum=64)
    kv = _raw(env, "KV_CACHE_TYPE", KV_CACHE_TYPE).strip().lower()
    if kv != KV_CACHE_TYPE:
        raise ConfigError(
            "KV_CACHE_TYPE must be fp8; k8v4 and other formats are not "
            "supported by this candidate")
    draft = _raw(env, "DRAFT_MODE", DRAFT_MODE).strip().lower()
    if draft != DRAFT_MODE:
        raise ConfigError("DRAFT_MODE must be off for this candidate")
    gpu_experts = _number(env, "GPU_EXPERTS_GIB", GPU_EXPERTS_GIB, positive=True)
    cpu_experts = _number(env, "CPU_EXPERTS_GIB", CPU_EXPERTS_GIB, positive=False)
    threads = _whole(env, "CPU_THREADS", CPU_THREADS, minimum=1, maximum=1024)
    budget, short, long_slot, _strict, _preallocate = _kv_policy(env)
    _coalesce_prefill(env)
    _parallel_solo(env)

    if parallel != PARALLEL:
        raise ConfigError("the pinned KV policy requires PARALLEL=4")
    if long_slot != KV_LONG_SLOT:
        raise ConfigError("STRATA_KV_LONG_SLOT must be 0 for this candidate")
    if budget != KV_TOKEN_BUDGET:
        raise ConfigError(
            "STRATA_KV_TOKEN_BUDGET must be the qualified 360448-token budget")
    if short < MIN_SHORT_CONTEXT or short > max_context:
        raise ConfigError(
            "STRATA_KV_SHORT_CONTEXT must be from 32768 up to MAX_CONTEXT")
    if max_context % 64 or short % 64:
        raise ConfigError("the KV windows must be 64-token aligned")
    expected_budget = max_context + (parallel - 1) * short
    if budget != expected_budget:
        raise ConfigError(
            "STRATA_KV_TOKEN_BUDGET must equal the long slot plus the three "
            "short slots")

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        raise ConfigError("the runtime directory must be absolute")
    config = {
        "exe": str(ENGINE_EXE),
        "args": [
            "--native", str(MODELS_DIR / model_file),
            "--max-context", str(max_context),
            "--parallel", str(parallel),
            "--kv", KV_CACHE_TYPE,
            "--draft", DRAFT_MODE,
            "--vram-experts-gb", _number_text(gpu_experts),
            "--ram-experts-gb", _number_text(cpu_experts),
            "--cpu-threads", str(threads),
            "--gpus", "1",
        ],
        "cwd": str(ENGINE_DIR),
        "tokenizer": str(run_dir / "tokenizer"),
        "model_name": alias,
        "arch": "inkling2_loop",
        "backend": "hip",
        "parallel": parallel,
        "lib_dirs": [str(ENGINE_DIR)],
        "host": SERVER_HOST,
        "port": SERVER_PORT,
        # Official default: shorten a reply budget to the room left; the
        # adapter refuses a budget above the whole context and routes by need.
        "fit_max_tokens": True,
        # Pin the 0.1.70 default in the official config, not via
        # STRATA_INKLING_EFFORT: the env would also turn a client's explicit
        # enable_thinking=true with no level back off.  A request that names
        # its own level bypasses this default.
        "reasoning_effort": REASONING_EFFORT,
    }
    # v0.2.23's official engine_args drops an explicit --ram-experts-gb 0
    # unless it is a recognized user override.  The candidate's
    # CPU_EXPERTS_GIB=0 is a deliberate GPU+SSD-only choice, so pin it.
    if cpu_experts == 0:
        config["user_args"] = ["--ram-experts-gb", "0"]
    return config


def api_key_from_env(env) -> str:
    value = env.get("API_KEY")
    if not isinstance(value, str) or not value or not value.strip():
        raise ConfigError("API_KEY is required as a non-empty single-line value")
    if any(character in value for character in ("\x00", "\r", "\n")):
        raise ConfigError("API_KEY is required as a non-empty single-line value")
    return value


def rocr_visible_devices(env) -> str:
    value = env.get("ROCR_VISIBLE_DEVICES", "0")
    if not isinstance(value, str) or not _GPU_VISIBLE_RE.fullmatch(value.strip()):
        raise ConfigError(
            "ROCR_VISIBLE_DEVICES must be a comma-separated list of GPU indexes")
    return value.strip()


def child_env(api_key: str, env) -> dict:
    """The official server's environment; the bearer is never an argument."""
    child = dict(env)
    child.pop("API_KEY", None)
    child["STRATA_API_KEY"] = api_key
    child["ROCR_VISIBLE_DEVICES"] = rocr_visible_devices(env)
    budget, short, long_slot, strict, preallocate = _kv_policy(env)
    child["STRATA_KV_TOKEN_BUDGET"] = str(budget)
    child["STRATA_KV_SHORT_CONTEXT"] = str(short)
    child["STRATA_KV_LONG_SLOT"] = str(long_slot)
    child["STRATA_KV_STRICT_DEVICE"] = str(strict)
    child["STRATA_KV_PREALLOCATE"] = str(preallocate)
    child["STRATA_COALESCE_PREFILL"] = str(_coalesce_prefill(env))
    child["STRATA_PARALLEL_SOLO"] = str(_parallel_solo(env))
    return child


def server_argv(config_path) -> list[str]:
    """The runtime adapter owns the HTTP main; the stock ``serve.server`` is not
    invoked directly because the KV policy must be installed before it starts."""
    return [
        str(PYTHON), str(RUNTIME_ADAPTER),
        "--engine", "strata",
        "--config", str(config_path),
        "--host", SERVER_HOST,
        "--port", str(SERVER_PORT),
    ]


def exec_server(argv, env) -> None:
    os.chdir(str(CONTROL_DIR))
    os.execve(argv[0], argv, env)


def _has_bytes(path) -> bool:
    try:
        return Path(path).is_file() and Path(path).stat().st_size > 0
    except OSError:
        return False


def _tokenizer_ready(target: Path) -> bool:
    return all(_has_bytes(target / name) for name in _TOKENIZER_FILES)


def _tool_env() -> dict:
    """A child environment without either bearer spelling, with the engine libs."""
    env = {key: value for key, value in os.environ.items()
           if key not in ("API_KEY", "STRATA_API_KEY")}
    parts = [str(ENGINE_DIR)]
    parts.extend(part for part in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                 if part and part != str(ENGINE_DIR))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
    return env


def _export_template(model_path, target: Path) -> None:
    if not ENGINE_EXE.is_file():
        raise PrepError("the pinned native engine is missing from the image")
    try:
        done = subprocess.run(
            [str(ENGINE_EXE), "--export-tokenizer", str(model_path), str(target)],
            cwd=str(ENGINE_DIR), env=_tool_env(), capture_output=True,
            text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        raise PrepError("the tokenizer export could not run") from None
    if done.returncode != 0:
        raise PrepError(f"the tokenizer export failed (exit {done.returncode})")


def _convert_tokenizer(target: Path) -> None:
    converter = CONTROL_DIR / "tools" / "inkling_tokenizer.py"
    if not converter.is_file() or not PYTHON.is_file():
        raise PrepError("the official tokenizer converter is missing from the image")
    try:
        done = subprocess.run(
            [str(PYTHON), str(converter),
             "--hf-json", str(target / "tokenizer.hf.json"),
             "--template", str(target / "chat_template.jinja"),
             "--out", str(target)],
            cwd=str(CONTROL_DIR), env=_tool_env(), capture_output=True,
            text=True, timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        raise PrepError("the tokenizer conversion could not run") from None
    if done.returncode != 0:
        raise PrepError(f"the tokenizer conversion failed (exit {done.returncode})")


def prepare_tokenizer(run_dir, model_path, *, exporter=None, converter=None) -> Path:
    """Build ``<run_dir>/tokenizer`` from the pack's template and baked HF JSON.

    A complete directory is reused untouched; an incomplete one is refused
    rather than overwritten.  A fresh directory is removed again on failure so a
    partial export cannot poison the next start.
    """
    run_dir = Path(run_dir)
    target = run_dir / "tokenizer"
    if _tokenizer_ready(target):
        return target
    if target.exists():
        raise PrepError(
            "the runtime tokenizer directory exists but is incomplete; "
            "refusing to overwrite it")

    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(run_dir, 0o700)
    target.mkdir(mode=0o700)
    exporter = exporter or _export_template
    converter = converter or _convert_tokenizer
    try:
        try:
            exporter(Path(model_path), target)
        except PrepError:
            raise
        except Exception as error:
            raise PrepError(
                f"the tokenizer export failed ({type(error).__name__})") from None
        if not _has_bytes(target / "chat_template.jinja"):
            raise PrepError("the engine exported no chat template")
        exported_tokenizer = target / "tokenizer.hf.json"
        if not _has_bytes(exported_tokenizer):
            if not _has_bytes(BAKED_TOKENIZER):
                raise PrepError("the baked HF tokenizer is missing from the image")
            shutil.copyfile(BAKED_TOKENIZER, exported_tokenizer)
            os.chmod(exported_tokenizer, 0o600)
        converter(target)
        if not _tokenizer_ready(target):
            raise PrepError("the tokenizer directory is incomplete after conversion")
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def write_config(path, config) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd, temporary = tempfile.mkstemp(prefix=".server.json.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="serve-inkling-strata",
        description="Prepare and start the pinned Strata Inkling serving candidate.",
    )
    parser.add_argument(
        "--serve", action="store_true",
        help="validate the candidate, prepare the tokenizer, and start the server",
    )
    arguments = parser.parse_args(argv)
    if not arguments.serve:
        parser.print_usage(sys.stderr)
        print("serve-inkling-strata: --serve is required", file=sys.stderr)
        return 2

    try:
        api_key = api_key_from_env(os.environ)
        config = build_config(os.environ, RUN_DIR)
        model_path = Path(config["args"][1])
        if not model_path.is_file():
            raise PrepError("the model file is missing or unreadable under /models")
        if not RUNTIME_ADAPTER.is_file():
            raise PrepError(
                f"the runtime adapter is not installed at {RUNTIME_ADAPTER}")
        os.umask(0o077)
        RUN_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(RUN_DIR, 0o700)
        prepare_tokenizer(RUN_DIR, model_path)
        config_path = RUN_DIR / "server.json"
        write_config(config_path, config)
        exec_server(server_argv(config_path), child_env(api_key, os.environ))
    except (ConfigError, PrepError) as error:
        print(f"serve-inkling-strata: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # no traceback into the container log
        print(f"serve-inkling-strata: startup failed ({type(error).__name__})",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
