#!/usr/bin/env python3
"""Adapter that installs the shared-KV policy around official ``serve.server``.

The launcher owns the container, native engine and run config; this file owns
the one-long/three-short policy, the forced-BGEN slot seam, the admin
denylist, two authenticated read-only endpoints, and the native-marker gate.  It imports the official package only
from ``main`` so a host test can load it without upstream installed.
"""
from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Mapping, NamedTuple


ALIAS = "inkling-2-mini"
NATIVE_BIN = Path("/opt/strata-engine/strata-inkling")
NATIVE_MARKER = "kv_budget_patch=1"
COALESCE_ENV = "STRATA_COALESCE_PREFILL"
CONTROL_HOME_ENV = "STRATA_CONTROL_HOME"
DEFAULT_CONTROL_HOME = Path("/opt/strata-control")

EXPECTED_PARALLEL = 4
EXPECTED_LONG_SLOT = 0
# The memory-qualified KV budget: 5632 FP8 pages per visit (5.5 GiB).  The VRAM
# fit depends on this total, not on how it is split, so the split between the
# one long slot and the three short slots is the recipe's choice within it.
EXPECTED_BUDGET = 360448
MIN_SHORT_CONTEXT = 32768
# Defaults when MAX_CONTEXT is absent: the live one-long-256K split.  Recipes
# set the split explicitly (archlinux/inkling-strata-agents uses 163840/65536).
EXPECTED_MAX_CONTEXT = 262144
EXPECTED_SHORT_CONTEXT = 32768
# A request is short-eligible when its prompt plus min(max_tokens, REPLY_RESERVE)
# fits a short slot; its reply is then capped to that slot's room.  Clients that
# send a huge max_tokens as "unlimited" (128000) no longer pin every request to
# the single long slot.
REPLY_RESERVE = 16384
# Exclusive cold reads.  A prompt with at least COLD_PREFILL_TOKENS tokens not
# already held by its slot is a cold read.  On the 7900 XT a cold read that
# shares the engine with other slots is slow for everyone: three cold prompts
# together read at ~310 tok/s combined (~1100 alone), and an 80K read beside
# three decoding slots took 499 s instead of ~100 s while they crawled at
# ~0.5 tok/s.  So a cold read gets the engine to itself: it is admitted once the
# other slots have drained (or after COLD_WAIT_MAX_S), nothing else is admitted
# while it reads, and while a cold prompt waits new warm turns hold back so it
# is not starved.  Warm turns (a short new tail on a held conversation) run
# concurrently with each other as before.
COLD_PREFILL_TOKENS = 8192
COLD_WAIT_MAX_S = 30.0
COLD_MARKER_TTL_S = 2.0

POLICY_ENV = frozenset({
    "MAX_CONTEXT",
    "PARALLEL",
    "STRATA_KV_TOKEN_BUDGET",
    "STRATA_KV_SHORT_CONTEXT",
    "STRATA_KV_LONG_SLOT",
    "STRATA_KV_STRICT_DEVICE",
    "STRATA_KV_PREALLOCATE",
})
KV_REQUIRED = (
    "STRATA_KV_TOKEN_BUDGET",
    "STRATA_KV_SHORT_CONTEXT",
    "STRATA_KV_LONG_SLOT",
    "STRATA_KV_STRICT_DEVICE",
    "STRATA_KV_PREALLOCATE",
)


class AdapterError(ValueError):
    """A stable, redacted refusal from this adapter."""


class PolicyError(AdapterError):
    """The environment does not describe the accepted shared-KV policy."""


class NativeCheckError(AdapterError):
    """The native engine did not prove it has the bounded-KV patch."""


class ContextLimitError(AdapterError):
    """The rendered prompt and the requested reply do not fit the global cap."""


class RuntimeGuardError(AdapterError):
    """An engine seam the adapter cannot safely handle was reached."""


class MultimodalUnsupportedError(AdapterError):
    """The bounded shared-KV profile accepts text requests only."""


class _NativeStderrProxy:
    """A module-shaped delegator that keeps the native engine's stderr.

    The official engine defaults its stderr to ``subprocess.DEVNULL`` when no
    log path is configured.  That hides init, bounded-KV and OOM diagnostics
    from Docker's log.  This proxy changes only the native engine's
    ``Popen(..., stderr=DEVNULL)`` calls; every other attribute and process is
    delegated to the real module unchanged.
    """

    def __init__(self, module, native=NATIVE_BIN, target=None):
        self._module = module
        self._native = os.fsdecode(os.fspath(native))
        self._target = target

    def __getattr__(self, name):
        return getattr(self._module, name)

    def Popen(self, args, *pargs, **kwargs):
        try:
            first = os.fsdecode(os.fspath(args[0]))
        except (IndexError, KeyError, TypeError):
            first = None
        if first == self._native and kwargs.get("stderr") == getattr(
                self._module, "DEVNULL", -3):
            kwargs = dict(kwargs)
            kwargs["stderr"] = self._target if self._target is not None else sys.stderr
        return self._module.Popen(args, *pargs, **kwargs)


class Policy(NamedTuple):
    max_context: int
    parallel: int
    kv_token_budget: int
    short_context: int
    long_slot: int
    strict_device: bool
    preallocated: bool

    @property
    def slot_limits(self) -> tuple[int, ...]:
        return tuple(self.max_context if slot == self.long_slot else self.short_context
                     for slot in range(self.parallel))


class _RequestContext:
    __slots__ = ("required", "in_run")

    def __init__(self, required: int):
        self.required = required
        self.in_run = False


_TLS = threading.local()


def _set_context(required: int) -> None:
    if isinstance(required, bool) or not isinstance(required, int) or required <= 0:
        raise ContextLimitError("context_limit: a request must need a positive number of tokens")
    _TLS.context = _RequestContext(required)


def _current_required() -> int | None:
    context = getattr(_TLS, "context", None)
    return context.required if context is not None else None


def _clear_context() -> None:
    _TLS.context = None


def _parse_policy_int(name: str, raw) -> int:
    if isinstance(raw, bool):
        raise PolicyError(f"{name} must be a whole number")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and re.fullmatch(r"[0-9]+", raw):
        try:
            return int(raw)
        except ValueError:
            raise PolicyError(f"{name} must be a whole number") from None
    raise PolicyError(f"{name} must be a whole number")


def policy_from_env(environ: Mapping[str, str] | None = None) -> Policy:
    """Validate the shared-KV policy; absent/invalid/unknown fails closed.

    The five ``STRATA_KV_*`` variables are all-or-none, matching the native
    helper.  ``MAX_CONTEXT`` and ``PARALLEL`` default to the candidate because
    the launcher's child environment may omit them; explicit values are checked.
    The token budget is pinned to the memory-qualified total; any 64-aligned
    split into one long and three short windows (short >= 32768) is accepted.
    """
    env = os.environ if environ is None else environ
    for key in env:
        if key.startswith("STRATA_KV_") and key not in POLICY_ENV:
            raise PolicyError("unknown STRATA_KV_* policy variable")
    if any(name not in env or env[name] == "" for name in KV_REQUIRED):
        raise PolicyError("the STRATA_KV_* policy must be configured as a complete group")

    max_context = _parse_policy_int("MAX_CONTEXT", env.get("MAX_CONTEXT", EXPECTED_MAX_CONTEXT))
    parallel = _parse_policy_int("PARALLEL", env.get("PARALLEL", EXPECTED_PARALLEL))
    budget = _parse_policy_int("STRATA_KV_TOKEN_BUDGET", env["STRATA_KV_TOKEN_BUDGET"])
    short = _parse_policy_int("STRATA_KV_SHORT_CONTEXT", env["STRATA_KV_SHORT_CONTEXT"])
    long_slot = _parse_policy_int("STRATA_KV_LONG_SLOT", env["STRATA_KV_LONG_SLOT"])
    strict = _parse_policy_int("STRATA_KV_STRICT_DEVICE", env["STRATA_KV_STRICT_DEVICE"])
    preallocate = _parse_policy_int("STRATA_KV_PREALLOCATE", env["STRATA_KV_PREALLOCATE"])

    if parallel != EXPECTED_PARALLEL:
        raise PolicyError(f"PARALLEL must be {EXPECTED_PARALLEL}")
    if long_slot != EXPECTED_LONG_SLOT or not 0 <= long_slot < parallel:
        raise PolicyError("STRATA_KV_LONG_SLOT must be slot 0")
    if budget != EXPECTED_BUDGET:
        raise PolicyError(f"STRATA_KV_TOKEN_BUDGET must be the qualified {EXPECTED_BUDGET}")
    if short < MIN_SHORT_CONTEXT or short > max_context:
        raise PolicyError("STRATA_KV_SHORT_CONTEXT must be a short window from 32768 up to MAX_CONTEXT")
    if budget != max_context + (parallel - 1) * short:
        raise PolicyError("STRATA_KV_TOKEN_BUDGET must equal the one long and three short windows")
    if any(value % 64 for value in (max_context, short, budget)):
        raise PolicyError("the shared-KV policy must be 64-token aligned")
    if strict != 1:
        raise PolicyError("STRATA_KV_STRICT_DEVICE must be 1")
    if preallocate != 1:
        raise PolicyError("STRATA_KV_PREALLOCATE must be 1")
    return Policy(max_context, parallel, budget, short, long_slot, True, True)


def disable_coalescing(environ: Mapping[str, str] | None = None) -> None:
    """Force official prefill coalescing off; refuse an explicit non-off value."""
    env = os.environ if environ is None else environ
    raw = env.get(COALESCE_ENV)
    if raw not in (None, "", "0", "1"):
        raise PolicyError(f"{COALESCE_ENV} must be 0; prefill coalescing is disabled")
    env[COALESCE_ENV] = "0"


def runtime_descriptor(policy: Policy, loaded: bool) -> dict:
    """The exact ``GET /runtime`` descriptor: configured limits, not a claim of four 262K windows."""
    return {
        "schema_version": 1,
        "engine": "strata-inkling",
        "context_mode": "shared-paged",
        "max_context": policy.max_context,
        "parallel": policy.parallel,
        "kv_token_budget": policy.kv_token_budget,
        "short_context": policy.short_context,
        "long_slot": policy.long_slot,
        "slot_limits": list(policy.slot_limits),
        "strict_device": policy.strict_device,
        "preallocated": policy.preallocated,
        "native_patch": "bounded-kv-v1",
        "loaded": bool(loaded),
    }


def _context_limit(prompt: int, reply: int, limit: int) -> ContextLimitError:
    return ContextLimitError(
        f"context_limit: rendered prompt {prompt} + reply {reply} cannot exceed {limit}")


def route_budget(policy: Policy, prompt: int, max_new: int) -> tuple[int, int]:
    """Return ``(reply cap, required tokens)`` for a prompt and its reply budget.

    Short-eligible when ``prompt + min(max_new, REPLY_RESERVE)`` fits a short
    window: the reply is capped to the short window's room and every slot is
    eligible.  Otherwise the request is long-only and capped to the long
    window.  ``required`` is what ``pick_slot`` routes on, so a short-eligible
    request can never be placed where its capped reply would not fit.
    """
    if prompt <= 0 or max_new <= 0 or prompt >= policy.max_context:
        raise _context_limit(prompt, max_new, policy.max_context)
    if prompt + min(max_new, REPLY_RESERVE) <= policy.short_context:
        cap = policy.short_context - prompt
    else:
        cap = policy.max_context - prompt
    reply = min(max_new, cap)
    return reply, prompt + reply


def _choose_slot(engine, prompt: list[int], free: list[int]) -> int:
    """0.1.70 prefix/slot-0/LRU intent, restricted to the eligible free slots."""
    order = list(getattr(engine, "slot_order", free))
    gs = int(getattr(engine, "slot_gs", 0) or 0)
    if gs > 1:                                   # official pipelined-group choice
        busy = getattr(engine, "slot_busy", [])
        def fills_hole(slot: int) -> bool:
            first = slot - slot % gs
            return any(busy[x] for x in range(slot + 1, first + gs) if x < len(busy))
        return min(free, key=lambda b: (not fills_hole(b), order.index(b) if b in order else b))
    groups = int(getattr(engine, "slot_groups", 1) or 1)
    prefix = getattr(engine, "_slot_prefix", None)
    if callable(prefix):
        agreed = {}
        def held_prefix(slot: int) -> int:
            return prefix(slot, prompt, agreed)
        best = max(free, key=held_prefix)
        keep0 = bool(getattr(engine, "inkling_engine", False)
                     and callable(getattr(engine, "_keeps_slot0_chat", None))
                     and engine._keeps_slot0_chat()
                     and any(b != 0 for b in free))
        drafter = getattr(engine, "drafter_in_slot_zero", None)
        if (callable(drafter) and drafter() and 0 in free and not keep0
                and (best == 0 or held_prefix(best)
                     < int(getattr(engine, "SLOT0_PREFIX_MAX", 512) or 512))):
            return 0
        threshold = int(getattr(engine, "SLOT_PREFIX_MIN", 1)) if groups > 1 else 1
        if held_prefix(best) >= threshold:
            return best
    busy = getattr(engine, "slot_busy", [])
    slot_group = getattr(engine, "slot_group", [0] * len(busy))
    busy_in = {}
    for b in range(min(len(busy), len(slot_group))):
        if busy[b]:
            busy_in[slot_group[b]] = busy_in.get(slot_group[b], 0) + 1
    held = getattr(engine, "slot_held", [])
    used = getattr(engine, "slot_used", [])
    side_min = int(getattr(engine, "SIDE_REQUEST_MIN", 2048))
    def key(slot: int):
        group = slot_group[slot] if slot < len(slot_group) else 0
        return (busy_in.get(group, 0) if groups > 1 else 0,
                bool(slot < len(held) and held[slot]),
                bool(slot < len(held) and len(held[slot]) >= side_min),
                used[slot] if slot < len(used) else 0)
    return min(free, key=key)


def _held_prefix(engine, prompt: list[int], slot: int) -> int:
    """Leading prompt tokens the slot already holds (official prefix rule)."""
    prefix = getattr(engine, "_slot_prefix", None)
    if not callable(prefix):
        return 0
    try:
        return max(0, int(prefix(slot, prompt, {})))
    except Exception:  # noqa: BLE001 - an unknown prefix counts as nothing held
        return 0


def _uncached_tokens(engine, prompt: list[int], slot: int) -> int:
    """Prompt tokens the slot would have to read."""
    return max(0, len(prompt) - _held_prefix(engine, prompt, slot))


def _cold_reading(engine) -> bool:
    """True while a slot admitted as a cold read has not produced its first token."""
    kinds = getattr(engine, "_adapter_read_kind", None) or {}
    live = getattr(engine, "slot_live", None) or ()
    return any(kinds.get(b) == "cold" and isinstance(row, dict) and row.get("state") == "reading"
               for b, row in enumerate(live))


def _others_active(engine, slot: int) -> bool:
    busy = getattr(engine, "slot_busy", None) or ()
    return any(bool(value) for b, value in enumerate(busy) if b != slot)


def _release_preslot(engine, cancel) -> None:
    release = getattr(engine, "_release_preslot", None)
    if callable(release):
        try:
            release(cancel)
        finally:
            if getattr(cancel, "_strata_preslot", None) is not None:
                setattr(cancel, "_strata_preslot", None)
    else:
        setattr(cancel, "_strata_preslot", None)


def _service_loaded(service) -> bool:
    try:
        loaded = getattr(service, "loaded", None)
        if isinstance(loaded, bool):
            return loaded
        if callable(loaded):
            return bool(loaded())
        engine = getattr(service, "engine", None)
        alive = getattr(engine, "alive", None)
        if callable(alive):
            return bool(alive())
        if alive is not None:
            return bool(alive)
        return int(getattr(engine, "max_context", 0) or 0) > 0
    except Exception:  # noqa: BLE001 - a broken engine is not a loaded one
        return False


def _slots_payload(service, policy: Policy) -> list[dict]:
    if not _service_loaded(service):
        return []
    view = getattr(getattr(service, "engine", None), "slots_view", None)
    if not callable(view):
        return []
    try:
        rows = view()
    except Exception:  # noqa: BLE001 - report no slots rather than a traceback
        return []
    slots = []
    for row in rows if isinstance(rows, (list, tuple)) else ():
        if not isinstance(row, dict):
            continue
        slot = row.get("slot")
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < policy.parallel:
            continue
        prompt = row.get("prompt_tokens")
        if isinstance(prompt, bool) or not isinstance(prompt, int) or prompt == 0:
            prompt = row.get("held_tokens")
        if isinstance(prompt, bool) or not isinstance(prompt, int):
            prompt = 0
        slots.append({
            "id": slot,
            "n_ctx": policy.slot_limits[slot],
            "is_processing": row.get("state", "idle") != "idle",
            "n_prompt_tokens": max(0, prompt),
        })
    slots.sort(key=lambda item: item["id"])
    return slots


def _install_native_stderr(server):
    """Proxy the server's subprocess reference without touching stdlib globally.

    Pinned official ``server.popen`` delegates to ``serve.lifeline.popen``,
    which imports its own ``subprocess`` module.  Both module references are
    pointed at the same delegating proxy; the stdlib module itself is untouched.
    """
    real = getattr(server, "subprocess", None)
    if real is None:
        return None
    if isinstance(real, _NativeStderrProxy):
        proxy = real
    else:
        proxy = _NativeStderrProxy(real)
        server.subprocess = proxy
    lifeline = getattr(server, "lifeline", None)
    if lifeline is not None and getattr(lifeline, "subprocess", None) is not None:
        lifeline.subprocess = proxy
    return proxy


def install_hooks(server, policy: Policy):
    """Install the adapter seams once on the official module."""
    if getattr(server, "_inkling_strata_installed", False):
        return server
    if int(getattr(server, "COALESCE_PREFILL", 0) or 0) > 1:
        raise PolicyError("official server has prefill coalescing enabled; refusing to start")
    engine_cls = getattr(server, "StrataEngine", None)
    service_cls = getattr(server, "Service", None)
    make_handler_fn = getattr(server, "make_handler", None)
    if engine_cls is None or service_cls is None or not callable(make_handler_fn):
        raise RuntimeError("official serve.server does not expose the pinned seams")

    original_generate_batched = engine_cls.generate_batched
    v1_aliases = getattr(server, "V1_V1_ALIASES", {})

    def _turn_in_slot(self, prompt: list[int]) -> bool:
        # Every text request takes BGEN: the solo GEN path holds the control
        # lines and does not yield at a PP line, so it would block arrivals.
        return True

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        return False

    def _inkling_route(self, prompt: list[int]) -> int:
        # 0.1.70 consumes this only as ``== 0`` for the solo choice; a
        # non-zero value forces BGEN and does not claim or pin a slot.
        return 1

    def pick_slot(self, prompt: list[int], patience_until: float | None = None) -> int | None:
        # 0.1.70's second-pass patience: wait for the pass's own busy slot
        # instead of taking another free slot and overwriting its conversation.
        if (patience_until is not None and getattr(self, "inkling_engine", False)
                and time.monotonic() < patience_until):
            prompts = getattr(self, "slot_prompt", ())
            busy = getattr(self, "slot_busy", ())
            for b in range(min(len(prompts), len(busy))):
                own = prompts[b]
                if (busy[b] and own and len(prompt) > len(own)
                        and prompt[:len(own)] == own):
                    return None
        required = _current_required()
        if required is None:
            required = len(prompt)
        allowed = (tuple(range(policy.parallel)) if required <= policy.short_context
                   else (policy.long_slot,))
        claims = getattr(self, "slot_claims", set())
        free = [b for b in getattr(self, "slot_order", range(policy.parallel))
                if b in allowed and 0 <= b < policy.parallel
                and not self.slot_busy[b] and b not in claims]
        if not free:
            return None
        slot = _choose_slot(self, prompt, free)
        # Keep the long slot for long-only work: a short-eligible request that
        # does not continue slot 0's conversation takes a free short slot that
        # holds no conversation (it never evicts a held conversation to do so,
        # and the official drafter-in-slot-0 preference still wins).
        drafter = getattr(self, "drafter_in_slot_zero", None)
        if (required <= policy.short_context and slot == policy.long_slot
                and not (callable(drafter) and drafter())
                and _held_prefix(self, prompt, slot) < COLD_PREFILL_TOKENS):
            held = getattr(self, "slot_held", None) or ()
            shorts = [b for b in free if b != policy.long_slot
                      and not (b < len(held) and held[b])]
            if shorts:
                slot = _choose_slot(self, prompt, shorts)
        # Exclusive cold reads (see COLD_PREFILL_TOKENS).  The official
        # admission loop polls again within a second, so returning None waits.
        if _cold_reading(self):
            self._adapter_cold_seen = True
            return None
        now = time.monotonic()
        if getattr(self, "_adapter_cold_seen", False):
            # A cold read ended since the last poll: a queued cold prompt's
            # drain wait (and so its COLD_WAIT_MAX_S valve) starts now, not
            # when it arrived - time spent behind another cold read is not
            # time spent waiting for the slots to drain.
            self._adapter_cold_seen = False
            self._adapter_cold_end = now
        kinds = self.__dict__.setdefault("_adapter_read_kind", {})
        if _uncached_tokens(self, prompt, slot) >= COLD_PREFILL_TOKENS:
            waited = 0.0
            if patience_until is not None:      # the official loop passes its start + OWN_SLOT_WAIT_S
                start = patience_until - float(getattr(self, "OWN_SLOT_WAIT_S", 5.0))
                start = max(start, float(getattr(self, "_adapter_cold_end", float("-inf"))))
                waited = now - start
            if _others_active(self, slot) and waited < COLD_WAIT_MAX_S:
                self._adapter_cold_waiting = now
                return None
            kinds[slot] = "cold"
            return slot
        if now - float(getattr(self, "_adapter_cold_waiting", float("-inf"))) < COLD_MARKER_TTL_S:
            return None
        kinds[slot] = "warm"
        return slot

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        previous = getattr(_TLS, "context", None)
        try:
            if cancel is not None and getattr(cancel, "_strata_preslot", None) is not None:
                _release_preslot(self, cancel)
                raise RuntimeGuardError("runtime_guard: unexpected pre-reserved engine slot")
            images = isinstance(sampling, dict) and any(
                sampling.get(name) for name in ("strata_inkling_images", "strata_hy4_images", "image"))
            if embeddings or images:
                raise MultimodalUnsupportedError(
                    "multimodal_unsupported: the bounded shared-KV profile serves text only")
            if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new <= 0:
                raise AdapterError("max_new must be a positive whole number")
            # Recompute this generator's actual need: a later Service.run leg
            # (structured repair, recovery, ...) may pass different ids/max_new.
            # The reply is capped to the window its class routes to, so the
            # engine never writes past a slot's page cap.
            reply, required = route_budget(policy, len(ids), max_new)
            _set_context(required)
            if previous is not None:
                _TLS.context.in_run = previous.in_run
            yield from original_generate_batched(self, ids, reply, sampling, cancel, embeddings)
        finally:
            if previous is None:
                _clear_context()
            else:
                _TLS.context = previous

    original_init = service_cls.__init__

    def _refuse_service(engine, message):
        close = getattr(engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - start refuses either way
                pass
        raise RuntimeError(message)

    def service_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Official default: shorten a reply budget to the room left (a 400 only
        # when too little room is left, so clients compact).  prepare() refuses
        # a budget above the whole context before the official code runs.
        self.fit_max_tokens = True
        engine = getattr(self, "engine", None)
        if getattr(self, "model", None) != ALIAS:
            _refuse_service(engine, f"official model alias is not {ALIAS}; refusing")
        info = getattr(engine, "info", None)
        if isinstance(info, dict):
            batch = getattr(engine, "batch", None)
            slot_read = getattr(engine, "slot_read", None)
            if isinstance(slot_read, property):
                slot_read = slot_read.__get__(engine, type(engine))
            if callable(slot_read):
                slot_read = slot_read()
            if slot_read is None:
                slot_read = info.get("slot_read")
            if (isinstance(batch, bool) or not isinstance(batch, int)
                    or batch != policy.parallel or not slot_read):
                _refuse_service(
                    engine, "engine does not report four batch slots with slot_read=1; "
                            "refusing the bounded shared-KV policy")

    def _reject_multimodal(service):
        embeddings = getattr(service, "embeddings", None)
        if embeddings is None:
            return
        if not any(getattr(embeddings, name, None)
                   for name in ("path", "hy4", "inkling", "keys")):
            return
        drop = getattr(service, "drop_embeddings", None)
        if callable(drop):
            try:
                drop()
            except OSError:
                pass
        else:
            for name in ("path", "hy4", "inkling", "keys"):
                try:
                    setattr(embeddings, name, None)
                except AttributeError:
                    pass
        raise MultimodalUnsupportedError(
            "multimodal_unsupported: the bounded shared-KV profile serves text only")

    original_prepare = service_cls.prepare

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        _clear_context()
        requested = max_new
        if requested is not None and (isinstance(requested, bool) or not isinstance(requested, int)):
            raise AdapterError("max_new must be a whole number")
        if requested is not None and requested > policy.max_context:
            raise ContextLimitError(
                f"context_limit: max_tokens {requested} exceeds the {policy.max_context}-token context")
        try:
            result = original_prepare(self, messages, tools, kwargs, max_new,
                                      force=force, req=req, cancel=cancel)
        except ValueError as exc:
            if type(exc).__name__ == "ContextOverflow" or "context window" in str(exc).lower():
                raise ContextLimitError(
                    f"context_limit: request does not fit the {policy.max_context}-token context") from None
            raise
        _reject_multimodal(self)
        try:
            ids, thinking, resolved = result
            prompt = len(ids)
        except (TypeError, ValueError):
            raise AdapterError("prepare returned an invalid result") from None
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved <= 0:
            raise ContextLimitError("context_limit: the reply budget must be a positive whole number")
        # The official fit may shorten a budget to the room left; it may never lengthen one.
        if requested is not None and requested > 0 and resolved > requested:
            raise _context_limit(prompt, requested, policy.max_context)
        if prompt + resolved > policy.max_context:
            raise _context_limit(prompt, resolved, policy.max_context)
        reply, required = route_budget(policy, prompt, resolved)
        _set_context(required)
        return ids, thinking, reply

    original_run = service_cls.run

    def run(self, *args, **kwargs):
        context = getattr(_TLS, "context", None)
        if context is not None:
            context.in_run = True
        try:
            yield from original_run(self, *args, **kwargs)
        finally:
            _clear_context()

    def make_handler(service):
        base = make_handler_fn(service)

        class Handler(base):
            blocked_get = frozenset({
                "", "/settings", "/config", "/mcp", "/api-monitor",
                "/api/requests", "/api/expert-heat",
            })
            blocked_post = frozenset({
                "/settings", "/config", "/mcp", "/load", "/unload",
                "/v1/load", "/v1/unload", "/v1/vram",
            })

            def _deny_admin(self, close=False):
                if close:
                    self.close_connection = True
                if not self._authorized():
                    return
                self._json(403, {"error": {"type": "permission_error",
                                           "message": "administrative endpoint disabled"}})

            def do_GET(self):
                path = self.path.split("?", 1)[0].rstrip("/")
                if path in self.blocked_get:
                    self._deny_admin()
                    return
                if path in ("/runtime", "/slots"):
                    if not self._authorized():
                        return
                    if path == "/runtime":
                        loaded = _service_loaded(service)
                        self._json(200 if loaded else 503, runtime_descriptor(policy, loaded))
                    else:
                        self._json(200, _slots_payload(service, policy))
                    return
                return super().do_GET()

            def do_POST(self):
                path = self.path.split("?", 1)[0].rstrip("/")
                path = v1_aliases.get(path, path)
                if path in self.blocked_post or path.startswith("/slots/"):
                    self._deny_admin(close=True)
                    return
                return super().do_POST()

            def handle_one_request(self):
                try:
                    return super().handle_one_request()
                finally:
                    _clear_context()

        return Handler

    _install_native_stderr(server)
    engine_cls.pick_slot = pick_slot
    engine_cls.generate_batched = generate_batched
    engine_cls._turn_in_slot = _turn_in_slot
    engine_cls._may_go_solo = _may_go_solo
    engine_cls._inkling_route = _inkling_route
    service_cls.__init__ = service_init
    service_cls.prepare = prepare
    service_cls.run = run
    server.make_handler = make_handler
    server._inkling_strata_installed = True
    return server


def check_native_version(binary: Path | str | None = None) -> str:
    """Run only ``strata-inkling --version`` and require the budget marker."""
    try:
        done = subprocess.run([str(Path(binary or NATIVE_BIN)), "--version"],
                              capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise NativeCheckError("native engine version check failed") from None
    output = (done.stdout or "") + (done.stderr or "")
    if done.returncode != 0 or NATIVE_MARKER not in output:
        raise NativeCheckError(f"native engine does not report {NATIVE_MARKER}; refusing to start")
    return output


def _control_root() -> Path | None:
    candidates = []
    configured = os.environ.get(CONTROL_HOME_ENV)
    if configured:
        candidates.append(Path(configured))
    candidates.extend((DEFAULT_CONTROL_HOME, Path.cwd()))
    for candidate in candidates:
        try:
            if (candidate / "serve" / "server.py").is_file():
                return candidate
        except OSError:
            continue
    return None


def import_official_server():
    """Import ``serve.server`` from the packaged control root, never at module import."""
    module = sys.modules.get("serve.server")
    if module is not None:
        return module
    root = _control_root()
    if root is None:
        raise RuntimeError("official serve.server package was not found")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("serve.server")


def _call_official_main(server, argv: list[str]):
    entry = getattr(server, "main", None)
    if not callable(entry):
        raise RuntimeError("official serve.server has no main()")
    try:
        parameters = inspect.signature(entry).parameters
    except (TypeError, ValueError):
        parameters = {}
    parameter = parameters.get("argv")
    if parameter is not None:
        return entry(argv=argv) if parameter.kind == parameter.KEYWORD_ONLY else entry(argv)
    if any(item.kind == item.VAR_POSITIONAL for item in parameters.values()):
        return entry(argv)
    if any(item.kind == item.VAR_KEYWORD for item in parameters.values()):
        return entry(argv=argv)
    old_argv = sys.argv
    sys.argv = [old_argv[0] if old_argv else __file__, *argv]
    try:
        return entry()
    finally:
        sys.argv = old_argv


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        policy = policy_from_env(os.environ)
        disable_coalescing(os.environ)
        check_native_version()
        server = import_official_server()
        install_hooks(server, policy)
        return _call_official_main(server, args)
    except (AdapterError, OSError, RuntimeError, ImportError) as exc:
        print(f"inkling-strata-runtime: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
