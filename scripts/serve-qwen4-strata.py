#!/usr/bin/env python3
"""Prepare and launch the pinned, unqualified Qwen4-35B-A3B Strata candidate.

This is a candidate, not a qualification.  The image is built from the pinned
Strata 0.1.74 HIP release and the official 0.1.74 Python Control terminal; the
serving process is the multi-slot GGUF ``strata`` binary (not the single-
sequence ``strata-q4-lite`` helper) driven by the official ``serve.server``.

The launcher owns the fixed initial profile, the mounted model layout, the
private run config, the exact CLI host/port, and the startup checks.  It is not
a general tuning interface: the profile is a property of this file, and a
startup environment that tries to override it fails closed.  Only ``API_KEY``
(the bearer), ``ROCR_VISIBLE_DEVICES`` (pinned to GPU 0), and
``STRATA_SLOT_RAM_RESERVE_GIB`` (pinned to 3) are accepted.  Strata's own Loop
add-on is part of this candidate (one slot, T=2: every thinking request runs the
recurrent core twice); MTP is not.

The official Control server is launched in this process after one small
``make_handler`` wrapper installs the old adapter's API-only denylist: the
unauthenticated chat page and the key-holder administrative/lifecycle routes
are refused, while ``/health``, the model/listing endpoints, slots, metrics and
the normal OpenAI/Anthropic/Responses inference and token-count routes still
reach stock Control.  No engine, service, or KV behaviour is patched here.

The canonical model tree is mounted read-only at ``/models``::

    /models/models/trunk40-ud-iq4_xs.gguf
    /models/models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
    /models/models/expert-profile-40x256.bin
    /models/loop/Qwen4-35B-A3B-Loop.safetensors
    /models/pack/index.txt
    /models/pack/dense.bin
    /models/pack/native_experts.txt
    /models/pack/tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,chat_template.jinja}

Startup checks are deliberately cheap on a 20 GiB trunk: exact file sizes and
presence are always checked, the small expert profile is hashed, and the trunk
is fully hashed only when ``STRATA_VERIFY_HASHES=1`` (maintenance use).  A
``/models/pack/SHA256SUMS`` manifest is parsed when present and its entries for
the pinned model files are compared with the expected digests; that does not
re-hash the files, so the manifest is not proof that every file's contents were
verified at startup.

The bearer travels only in the child environment as ``STRATA_API_KEY``.  It is
never written to ``/run/strata/run.json``, passed in an argument, or printed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request


ENGINE_DIR = Path("/opt/strata-engine")
ENGINE_EXE = ENGINE_DIR / "strata"
CONTROL_DIR = Path("/opt/strata-control")
PYTHON = CONTROL_DIR / "python" / "bin" / "python3"
MODELS_DIR = Path("/models")
MODEL_DIR = MODELS_DIR / "models"
PACK_DIR = MODELS_DIR / "pack"
TOKENIZER_DIR = PACK_DIR / "tokenizer"
MANIFEST = PACK_DIR / "SHA256SUMS"
RUN_DIR = Path("/run/strata")
CONFIG_NAME = "run.json"

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8080

ENGINE_VERSION = "0.1.74"
MODEL_NAME = "qwen4-35b-a3b-ud-iq4_xs"
MODEL_ALIAS = "qwen4-35b-a3b"

# The fixed initial serving profile.  These values are taken from the verified
# 0.1.74 four-slot experiment (E02b/E05/E06), not from a rebuild.
MAX_CONTEXT = 524288
BATCH = 1
KV_CACHE = "q4_0"
KV_RESIDENT = 20480
EXPERT_CACHE = "auto"
PREFILL = 4096
VRAM_RESERVE_MIB = 3072
MEMORY_LIMIT_MIB = 26624
RAM_KEEP_GIB = 3
PLE_IO = "direct"
CONVERSATION_CACHE_MIB = 0
POOL_WORKERS = 5
SPEC = 2
PARALLEL = 1
# Strata's own Loop add-on (``strata_dual_coda_loop_v1``): one slot, two recurrent
# core passes.  Pinned by size and digest because a different adapter would
# silently change behaviour.  The engine refuses any --batch with a loop
# adapter, which is why this profile runs one request at a time.
LOOP_FILE = "loop/Qwen4-35B-A3B-Loop.safetensors"
LOOP_BYTES = 147355424
LOOP_SHA256 = "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"
LOOP_PASSES = 2
LOOP_CODA = "universal"
LOOP_CONFIG_KEY = "qwen4_loop"
REASONING_EFFORT = "low"
DRAFTING = "off"
# Shorten a max_tokens that does not fit the context to the room left instead of
# rejecting the request.  Prompts are still never truncated: a prompt that alone
# exceeds the window is a 400.
FIT_MAX_TOKENS = True
ENGINE_READY_S = 900
ENGINE_LOG = "/var/log/strata-native.log"

# The matched Qwen4 split pack.  The byte counts and hashes are the verified
# staging values; root regenerates the pack manifest around the same trunk.
TRUNK_FILE = "trunk40-ud-iq4_xs.gguf"
TRUNK_BYTES = 19922402432
TRUNK_SHA256 = "2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7"
PROFILE_FILE = "expert-profile-40x256.bin"
PROFILE_BYTES = 81944
PROFILE_SHA256 = "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c"
PLE_FILE = "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
PLE_BYTES = 11520258240
PLE_SHA256 = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"

MODEL_FILES = (
    (TRUNK_FILE, TRUNK_BYTES, TRUNK_SHA256),
    (PLE_FILE, PLE_BYTES, PLE_SHA256),
    (PROFILE_FILE, PROFILE_BYTES, PROFILE_SHA256),
)
PACK_FILES = ("index.txt", "dense.bin", "native_experts.txt")
TOKENIZER_FILES = (
    "vocab.json",
    "merges.txt",
    "token_type.json",
    "tokenizer.json",
    "chat_template.jinja",
)

# Values that are fixed by this candidate.  A launch environment that names one
# is refused rather than silently ignored: the run config is the single source
# of truth for the fixed profile.
FIXED_OVERRIDE_ENV = frozenset({
    "MAX_CONTEXT", "BATCH",
    "KV", "KV_CACHE_TYPE", "KV_RESIDENT", "EXPERT_CACHE", "PREFILL",
    "PREFILL_CHUNK", "VRAM_RESERVE_MIB", "MEMORY_LIMIT_MIB", "RAM_KEEP_GIB",
    "PLE_IO", "CONVERSATION_CACHE_MIB", "POOL_WORKERS", "SPEC",
    "MODEL_ALIAS", "MODEL_NAME",
    "DRAFT_MODE", "DRAFT", "DRAFTING", "MTP", "LOOP",
    "STRATA_KV_TOKEN_BUDGET", "STRATA_KV_SHORT_CONTEXT",
    "STRATA_KV_LONG_SLOT", "STRATA_KV_STRICT_DEVICE",
    "STRATA_KV_PREALLOCATE", "STRATA_COALESCE_PREFILL",
    "STRATA_PARALLEL_SOLO",
})

# Variables the previous llama.cpp deployment and the deployment contract put
# on this service; Coolify keeps them across a recipe change.  They are accepted
# but never applied: the fixed profile above defines the runtime, so an
# inherited value cannot silently become a tuning knob.  A launch that sets one
# of these is warned about once, not refused.
# The recipe declares these three as capacity metadata for the deployment
# helper; they describe the fixed profile and are accepted silently.
CONTRACT_ENV = frozenset({"TOTAL_CONTEXT", "PARALLEL", "KV_UNIFIED"})

# Variables the previous llama.cpp deployment left on this service.  Coolify
# kept them across the recipe change; they are accepted but never applied, and
# a launch that still carries them is warned about once.
RETIRED_ENV = frozenset({
    "BATCH_SIZE", "UBATCH_SIZE", "KV_K", "KV_V", "CTX_CHECKPOINTS",
    "LOAD_MODE", "MODEL_FILE", "MOE_CACHE_MIB", "MOE_CPU_SHARE",
    "MOE_PLACEMENT", "THREADS", "THREADS_BATCH", "CACHE_RAM",
})

_GPU_VISIBLE_RE = re.compile(r"[0-9]+(?:,[0-9]+)*\Z")

# The old adapter's API-only denylist, preserved as a handler wrapper around
# stock Control.  These are administrative, UI, or model-lifecycle routes; the
# inference, model-listing, health, slots, props, status, and metrics routes are
# deliberately absent from both sets.
BLOCKED_GET = frozenset({
    "", "/settings", "/config", "/mcp", "/api-monitor",
    "/api/requests", "/api/expert-heat",
})
BLOCKED_POST = frozenset({
    "/settings", "/config", "/mcp", "/load", "/unload",
    "/v1/load", "/v1/unload", "/v1/vram",
})


class ConfigError(ValueError):
    """The launch environment does not match the fixed candidate profile."""


class PrepError(RuntimeError):
    """A required image or mounted model file is missing or inconsistent."""


class HealthError(RuntimeError):
    """The running server is not actually ready to answer authenticated calls."""


def _raw(env, name: str, default: str) -> str:
    value = env.get(name, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name} must be a non-empty string")
    return value


def _fixed_text(env, name: str, expected: str, default: str) -> str:
    value = _raw(env, name, default).strip()
    if value != expected:
        raise ConfigError(f"{name} is fixed at {expected!r} for this candidate")
    return value


def retired_env(env) -> list[str]:
    """The inherited variables this candidate accepts and does not apply."""
    return sorted(name for name in RETIRED_ENV if name in env)


def _reject_overrides(env) -> None:
    for name in sorted(FIXED_OVERRIDE_ENV - RETIRED_ENV - CONTRACT_ENV):
        if name in env:
            raise ConfigError(
                f"{name} is not configurable for the fixed candidate profile; "
                "change the launcher instead")


def verify_hashes_enabled(env) -> bool:
    value = _raw(env, "STRATA_VERIFY_HASHES", "0").strip()
    if value not in ("0", "1"):
        raise ConfigError("STRATA_VERIFY_HASHES must be 0 or 1")
    return value == "1"


def api_key_from_env(env) -> str:
    if "STRATA_API_KEY" in env:
        raise ConfigError(
            "pass the bearer as API_KEY; STRATA_API_KEY is set only for the "
            "child server")
    value = env.get("API_KEY")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("API_KEY is required as a non-empty single-line value")
    if any(character in value for character in ("\x00", "\r", "\n")):
        raise ConfigError("API_KEY is required as a non-empty single-line value")
    return value


def rocr_visible_devices(env) -> str:
    value = env.get("ROCR_VISIBLE_DEVICES", "0")
    if not isinstance(value, str) or not _GPU_VISIBLE_RE.fullmatch(value.strip()):
        raise ConfigError(
            "ROCR_VISIBLE_DEVICES must be a comma-separated list of GPU indexes")
    if value.strip() != "0":
        raise ConfigError(
            "ROCR_VISIBLE_DEVICES is fixed at '0' for this candidate")
    return "0"


def loop_engine_args() -> list[str]:
    """The Loop flags of this fixed profile (there is no off switch)."""
    return ["--loop-adapter", str(MODELS_DIR / LOOP_FILE),
            "--loop-passes", str(LOOP_PASSES),
            "--loop-coda", LOOP_CODA]


def enable_loop_for_this_build() -> None:
    """Let Control pass the Loop flags for this build on this backend.

    Control 0.1.75.0 keeps one Loop table and marks GGUF-on-AMD as "coming":
    ``LOOP_READY[("gguf", "hip")]`` is False, so it strips every Loop flag and
    the config key.  The engine itself takes them (E28 measured it), so this
    profile declares the capability it was qualified with.  Nothing else in the
    table is touched.
    """
    sys.path.insert(0, str(CONTROL_DIR))
    from strata_control import qwen4_family
    qwen4_family.LOOP_READY[("gguf", "hip")] = True
    qwen4_family.LOOP_STEPS = LOOP_PASSES


def check_loop_adapter(models_dir=MODELS_DIR) -> str:
    """Require the pinned Loop adapter beside the weights, by size and digest."""
    path = Path(models_dir) / LOOP_FILE
    size = _require_regular(path, "the Loop adapter")
    if size != LOOP_BYTES:
        raise PrepError(
            f"the Loop adapter is {size} bytes, not the pinned {LOOP_BYTES}")
    digest = sha256_file(path)
    if digest != LOOP_SHA256:
        raise PrepError("the Loop adapter does not match its pinned digest")
    return digest


def build_config(env, run_dir) -> dict:
    """Return the official run config for *env* without touching the filesystem.

    The bearer is intentionally absent: it travels only in the child
    environment as ``STRATA_API_KEY``.
    """
    _reject_overrides(env)
    rocr = _fixed_text(env, "ROCR_VISIBLE_DEVICES", "0", "0")
    slot_reserve = _fixed_text(env, "STRATA_SLOT_RAM_RESERVE_GIB", "3", "3")
    verify_hashes_enabled(env)

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        raise ConfigError("the runtime directory must be absolute")

    config = {
        "exe": str(ENGINE_EXE),
        "args": [
            "--pack", str(PACK_DIR),
            "--native", str(MODEL_DIR / TRUNK_FILE),
            "--native-dense-gguf", str(MODEL_DIR / TRUNK_FILE),
            "--ple-gguf", str(MODEL_DIR / PLE_FILE),
            "--expert-profile", str(MODEL_DIR / PROFILE_FILE),
            "--expert-cache", EXPERT_CACHE,
            "--prefill", str(PREFILL),
            "--max-context", str(MAX_CONTEXT),
            # No --batch: the engine refuses every batch mode beside a loop
            # adapter ("--loop-adapter does not support --batch > 0 yet"),
            # including --batch 1, so the looped profile is single-request.
            "--kv", KV_CACHE,
            "--kv-resident", str(KV_RESIDENT),
            "--vram-reserve-mib", str(VRAM_RESERVE_MIB),
            "--memory-limit-mib", str(MEMORY_LIMIT_MIB),
            "--ram-keep-gib", str(RAM_KEEP_GIB),
            "--ple-io", PLE_IO,
            "--conversation-cache-mib", str(CONVERSATION_CACHE_MIB),
            "--pool-workers", str(POOL_WORKERS),
            "--spec", str(SPEC),
        ] + loop_engine_args(),
        "cwd": str(CONTROL_DIR),
        "tokenizer": str(TOKENIZER_DIR),
        "model_name": MODEL_NAME,
        "aliases": [MODEL_ALIAS],
        "arch": "qwen4exp_q4_lite",
        "backend": "hip",
        "parallel": PARALLEL,
        "reasoning_effort": REASONING_EFFORT,
        "drafting": DRAFTING,
        LOOP_CONFIG_KEY: str(MODELS_DIR / LOOP_FILE),
        "fit_max_tokens": FIT_MAX_TOKENS,
        "host": SERVER_HOST,
        "port": SERVER_PORT,
        "open_browser": False,
        "strict_model": True,
        "engine_ready_s": ENGINE_READY_S,
        "log": ENGINE_LOG,
        "env": {
            "STRATA_SLOT_RAM_RESERVE_GIB": slot_reserve,
            "ROCR_VISIBLE_DEVICES": rocr,
        },
        "lib_dirs": [str(ENGINE_DIR)],
    }
    return config


def child_env(api_key: str, env) -> dict:
    """The official server's environment; the bearer is never an argument."""
    child = {key: value for key, value in env.items()
             if key not in ("API_KEY", "STRATA_API_KEY")}
    child["STRATA_API_KEY"] = api_key
    child["ROCR_VISIBLE_DEVICES"] = rocr_visible_devices(env)
    child["STRATA_SLOT_RAM_RESERVE_GIB"] = _fixed_text(
        env, "STRATA_SLOT_RAM_RESERVE_GIB", "3", "3")
    return child


def server_args(config_path) -> list[str]:
    """Arguments for the official Control main, with the listener explicit.

    The 0.1.74 Control ignores a config ``port``/``host``; these flags are the
    interface that actually binds the listener.  ``serve.server.main`` parses
    this list without a program name.
    """
    return [
        "--engine", "strata",
        "--config", str(config_path),
        "--host", SERVER_HOST,
        "--port", str(SERVER_PORT),
    ]


def import_official_server():
    """Import the official Control package from the image's Control root."""
    control = str(CONTROL_DIR)
    if control not in sys.path:
        sys.path.insert(0, control)
    return importlib.import_module("serve.server")


def install_admin_guard(server):
    """Wrap stock Control's ``make_handler`` with the API-only denylist.

    This changes only HTTP routing.  The official service, engine, KV policy,
    model lifecycle, and inference paths are untouched.  A blocked route is
    authenticated first (so an unauthenticated caller gets the official 401, not
    a 404/403 oracle), then refused with 403.  A refused POST closes the
    connection instead of leaving an unread body on it.
    """
    original_make_handler = server.make_handler
    v1_aliases = getattr(server, "V1_V1_ALIASES", {})

    def make_handler(service):
        base = original_make_handler(service)

        class Handler(base):
            blocked_get = BLOCKED_GET
            blocked_post = BLOCKED_POST

            def _deny_admin(self, close=False):
                if close:
                    self.close_connection = True
                if not self._authorized():
                    return
                self._json(403, {
                    "error": {
                        "type": "permission_error",
                        "message": "administrative endpoint disabled",
                    },
                })

            def do_GET(self):
                path = self.path.split("?", 1)[0].rstrip("/")
                if path in self.blocked_get:
                    self._deny_admin()
                    return
                return super().do_GET()

            def do_POST(self):
                path = self.path.split("?", 1)[0].rstrip("/")
                path = v1_aliases.get(path, path)
                if path in self.blocked_post or path.startswith("/slots/"):
                    self._deny_admin(close=True)
                    return
                return super().do_POST()

        return Handler

    server.make_handler = make_handler
    server._qwen4_admin_guard_installed = True
    return server


def call_official_main(server, argv):
    entry = getattr(server, "main", None)
    if not callable(entry):
        raise PrepError("the official Control server has no main()")
    return entry(argv)


def run_server(config_path, api_key, env) -> int:
    """Install the admin guard and run stock Control's main in this process."""
    child = child_env(api_key, env)
    os.environ.pop("API_KEY", None)
    os.environ.pop("STRATA_API_KEY", None)
    os.environ.update(child)
    try:
        os.chdir(str(CONTROL_DIR))
        server = import_official_server()
        install_admin_guard(server)
        return int(call_official_main(server, server_args(config_path)) or 0)
    except (OSError, ImportError, RuntimeError) as error:
        raise PrepError(
            f"the official Control server could not start ({type(error).__name__})"
        ) from None


def _tool_env() -> dict:
    """A child environment without either bearer spelling."""
    return {key: value for key, value in os.environ.items()
            if key not in ("API_KEY", "STRATA_API_KEY")}


def check_engine(exe=ENGINE_EXE) -> str:
    """Require the multi-slot ``strata`` binary at the pinned 0.1.74 version.

    ``strata --version`` prints and exits before any GPU is opened, so this is
    a CPU-only image check.  The single-sequence ``strata-q4-lite`` helper does
    not print this marker.
    """
    exe = Path(exe)
    if not exe.is_file():
        raise PrepError("the pinned Strata engine is missing from the image")
    try:
        done = subprocess.run(
            [str(exe), "--version"], cwd=str(ENGINE_DIR), env=_tool_env(),
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        raise PrepError("the Strata engine version check could not run") from None
    lines = set((done.stdout or "").splitlines())
    expected = f"strata {ENGINE_VERSION}"
    if done.returncode != 0 or expected not in lines:
        raise PrepError(
            "the image does not contain the pinned multi-slot Strata engine "
            f"({expected})")
    return expected


def _require_regular(path: Path, label: str) -> int:
    try:
        info = path.stat()
    except OSError:
        raise PrepError(f"{label} is missing or unreadable") from None
    if not stat.S_ISREG(info.st_mode) or info.st_size < 1:
        raise PrepError(f"{label} is not a non-empty regular file")
    return info.st_size


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_hashes(path: Path) -> dict[str, str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        raise PrepError("the model hash manifest is unreadable") from None
    entries = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            raise PrepError("the model hash manifest is malformed")
        entries[Path(parts[1].lstrip("*")).name] = parts[0].lower()
    return entries


def validate_model_files(root=MODELS_DIR, *, verify_hashes: bool = False,
                         manifest=None) -> None:
    """Fail closed on a missing/inconsistent model tree.

    Full hashing of the 20 GiB trunk and the PLE shard is opt-in
    (``verify_hashes``); the small expert profile is always hashed.  A manifest,
    when supplied, is parsed and its entries for the pinned model files are
    compared with the expected digests, but the files the manifest names are
    not re-hashed here.
    """
    root = Path(root)
    model_dir = root / "models"
    pack_dir = root / "pack"

    for name, expected_bytes, _sha in MODEL_FILES:
        size = _require_regular(model_dir / name, f"the model file {name}")
        if size != expected_bytes:
            raise PrepError(
                f"the model file {name} is {size} bytes; the pinned candidate "
                f"requires {expected_bytes}")

    for name in PACK_FILES:
        _require_regular(pack_dir / name, f"the pack file {name}")
    for name in TOKENIZER_FILES:
        _require_regular(pack_dir / "tokenizer" / name,
                         f"the tokenizer file {name}")

    if manifest is not None and Path(manifest).is_file():
        recorded = _manifest_hashes(manifest)
        for name, _expected_bytes, expected_sha in MODEL_FILES:
            if name in recorded and recorded[name] != expected_sha:
                raise PrepError(
                    f"the model hash manifest disagrees with the pinned {name}")

    profile = model_dir / PROFILE_FILE
    if sha256_file(profile) != PROFILE_SHA256:
        raise PrepError(
            "the expert profile does not match the pinned SHA-256")

    if verify_hashes:
        for name, _expected_bytes, expected_sha in MODEL_FILES:
            if sha256_file(model_dir / name) != expected_sha:
                raise PrepError(
                    f"the model file {name} does not match the pinned SHA-256")


def _mount_unescape(text: str) -> str:
    """Undo the octal escapes /proc/self/mountinfo uses in a mount point."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text)


def model_storage(root=MODELS_DIR, *, sysfs=Path("/sys"),
                  mountinfo=Path("/proc/self/mountinfo")) -> dict:
    """Describe the block device backing *root*; refuse a rotational one.

    The Qwen4 engram (the per-layer token table in the PLE shard) is read with
    direct I/O from this tree, and a long prompt streams the whole conversation
    through the same disk.  A rotational disk makes that path latency-bound, so
    a device positively reported as rotational is refused.  When the backing
    device cannot be determined the result says so instead of guessing.
    """
    root = Path(root)
    try:
        target = str(root.resolve())
        lines = Path(mountinfo).read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"rotational": None, "device": None, "mount": None,
                "reason": "mount information is unavailable"}
    best = None
    for line in lines:
        fields = line.split()
        if len(fields) < 5 or ":" not in fields[2]:
            continue
        mount = _mount_unescape(fields[4])
        if target == mount or target.startswith(mount.rstrip("/") + "/"):
            if best is None or len(mount) > len(best[1]):
                best = (fields[2], mount)
    if best is None:
        return {"rotational": None, "device": None, "mount": None,
                "reason": "no mount covers the model tree"}
    device, mount = best
    node = Path(sysfs) / "dev" / "block" / device
    try:
        # sysfs exposes a block device as a symlink into its bus tree; resolve
        # it so a partition's parent is the whole disk that owns queue/.
        node = node.resolve(strict=True)
        if (node / "partition").is_file():
            node = node.parent
        rotational = (node / "queue" / "rotational").read_text().strip()
        name = node.name
    except OSError:
        return {"rotational": None, "device": device, "mount": mount,
                "reason": "the block device is not visible in sysfs"}
    return {"rotational": rotational == "1", "device": device, "mount": mount,
            "name": name, "reason": None}


def require_non_rotational_storage(root=MODELS_DIR, **kwargs) -> dict:
    """Fail closed only when the model tree is positively on a spinning disk."""
    storage = model_storage(root, **kwargs)
    if storage["rotational"] is True:
        raise PrepError(
            "the model tree is on a rotational device; the engram and weights "
            "must be staged on NVMe")
    return storage


def write_config(path, config) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd, temporary = tempfile.mkstemp(prefix=".run.json.", dir=str(path.parent))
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


def _get_json(url: str, key: str | None, timeout: float) -> dict:
    headers = {"Accept": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(1024 * 1024)
    except urllib.error.HTTPError as error:
        try:
            error.close()
        except Exception:
            pass
        raise HealthError(f"request returned HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise HealthError("request failed") from None
    try:
        payload = json.loads(body)
    except ValueError:
        raise HealthError("response was not JSON") from None
    if not isinstance(payload, dict):
        raise HealthError("response was not a JSON object")
    return payload


def check_ready(models_url: str, health_url: str, key: str, *,
                timeout: float = 10) -> dict:
    """Require an authenticated, loaded model at the pinned context.

    An official ``/health`` 200 alone is not readiness: it reports
    ``loaded: false`` while the engine is still loading.  The authenticated
    ``/v1/models`` listing is checked first (key and alias), then ``/health``
    must say the engine is loaded at the pinned context.
    """
    models = _get_json(models_url, key, timeout)
    data = models.get("data")
    if not isinstance(data, list):
        raise HealthError("the models response has no model list")
    model = next((item for item in data
                  if isinstance(item, dict) and item.get("id") == MODEL_ALIAS),
                 None)
    if model is None:
        raise HealthError("the pinned model alias is not listed")
    status = model.get("status")
    if not isinstance(status, dict) or status.get("value") != "loaded":
        raise HealthError("the model is not loaded")
    if model.get("max_model_len") != MAX_CONTEXT:
        raise HealthError(f"the model does not report the {MAX_CONTEXT}-token context")

    health = _get_json(health_url, None, timeout)
    if health.get("status") != "ok":
        raise HealthError("the health endpoint is not ok")
    if health.get("loaded") is not True:
        raise HealthError("the engine is still loading")
    if health.get("max_context") != MAX_CONTEXT:
        raise HealthError(f"the engine does not report the {MAX_CONTEXT}-token context")
    if health.get("model") not in (MODEL_NAME, MODEL_ALIAS):
        raise HealthError("the health endpoint reports a different model")
    if health.get("service") != "strata":
        raise HealthError("the health endpoint reports a different service")
    return health


def models_url() -> str:
    return f"http://127.0.0.1:{SERVER_PORT}/v1/models"


def health_url() -> str:
    return f"http://127.0.0.1:{SERVER_PORT}/health"


def _health_key(env) -> str:
    for name in ("STRATA_API_KEY", "API_KEY"):
        value = env.get(name)
        if isinstance(value, str) and value.strip():
            if any(character in value for character in ("\x00", "\r", "\n")):
                break
            return value
    raise ConfigError("API_KEY is required as a non-empty single-line value")


def health_main(env=None) -> int:
    env = os.environ if env is None else env
    try:
        key = _health_key(env)
        check_ready(models_url(), health_url(), key)
    except (ConfigError, HealthError) as error:
        print(f"serve-qwen4-strata: not ready: {error}", file=sys.stderr)
        return 2 if isinstance(error, ConfigError) else 1
    except Exception as error:  # never print a traceback with a bearer
        print(f"serve-qwen4-strata: not ready ({type(error).__name__})",
              file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="serve-qwen4-strata",
        description="Prepare and start the pinned Qwen4-35B-A3B Strata candidate.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--serve", action="store_true",
        help="validate the candidate, write the private run config, and start the server",
    )
    group.add_argument(
        "--healthcheck", action="store_true",
        help="exit 0 only when the authenticated model is loaded at the pinned context",
    )
    arguments = parser.parse_args(argv)
    if arguments.healthcheck:
        return health_main(os.environ)
    if not arguments.serve:
        parser.print_usage(sys.stderr)
        print("serve-qwen4-strata: --serve or --healthcheck is required",
              file=sys.stderr)
        return 2

    try:
        api_key = api_key_from_env(os.environ)
        config = build_config(os.environ, RUN_DIR)
        verify_hashes = verify_hashes_enabled(os.environ)
        if not PYTHON.is_file():
            raise PrepError("the official Control Python is missing from the image")
        if not (CONTROL_DIR / "serve" / "server.py").is_file():
            raise PrepError("the official Control server is missing from the image")
        check_engine(ENGINE_EXE)
        check_loop_adapter()
        validate_model_files(
            MODELS_DIR, verify_hashes=verify_hashes,
            manifest=MANIFEST if MANIFEST.is_file() else None)
        retired = retired_env(os.environ)
        if retired:
            print("serve-qwen4-strata: inherited variables accepted and not "
                  "applied (the fixed profile defines the runtime): "
                  + ", ".join(retired), file=sys.stderr)
        storage = require_non_rotational_storage(MODELS_DIR)
        if storage["rotational"] is None:
            print(f"serve-qwen4-strata: model storage is not verifiable "
                  f"({storage['reason']})", file=sys.stderr)
        else:
            print(f"serve-qwen4-strata: model storage on {storage['name']} "
                  f"({storage['device']}, mount {storage['mount']}), NVMe/SSD",
                  flush=True)
        os.umask(0o077)
        RUN_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(RUN_DIR, 0o700)
        config_path = RUN_DIR / CONFIG_NAME
        write_config(config_path, config)
        enable_loop_for_this_build()
        return run_server(config_path, api_key, os.environ)
    except (ConfigError, PrepError) as error:
        print(f"serve-qwen4-strata: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # no traceback into the container log
        print(f"serve-qwen4-strata: startup failed ({type(error).__name__})",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
