#!/usr/bin/env python3
"""Authenticated readiness probe for the pinned Strata Inkling candidate.

The official server answers ``/health`` with HTTP 200 even while the model is
idle-unloaded, so this probe checks both:

* the authenticated ``/v1/models`` document (the key is accepted and the model
  alias is listed as loaded with a context); and
* the official ``/health`` payload's exact fields ``loaded`` (must be true) and
  ``max_context`` (must be positive and equal to the expected per-slot
  context).

The bearer is read from ``API_KEY`` in the environment and is never an argument
or a log line.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


MODELS_URL = "http://127.0.0.1:8080/v1/models"
HEALTH_URL = "http://127.0.0.1:8080/health"
MODEL_ALIAS = "inkling-2-mini"
MAX_CONTEXT = 262144
TIMEOUT_S = 4.0


class HealthError(RuntimeError):
    """Readiness could not be proven; the message is safe to log."""


def _expected(env) -> tuple[str, int]:
    model = env.get("MODEL_ALIAS", MODEL_ALIAS)
    if not isinstance(model, str) or not model:
        raise HealthError("MODEL_ALIAS must be a non-empty string")
    raw = env.get("MAX_CONTEXT", str(MAX_CONTEXT))
    try:
        context = int(raw)
    except (TypeError, ValueError):
        raise HealthError("MAX_CONTEXT must be a positive whole number") from None
    if context <= 0:
        raise HealthError("MAX_CONTEXT must be a positive whole number")
    return model, context


def _fetch_json(url: str, api_key: str, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(1024 * 1024)
    except urllib.error.HTTPError as error:
        error.close()
        raise HealthError(
            f"authenticated readiness request failed (HTTP {error.code})") from None
    except (urllib.error.URLError, OSError):
        raise HealthError("the server is not reachable") from None
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise HealthError("the server returned invalid JSON") from None
    if not isinstance(payload, dict):
        raise HealthError("the server returned an unexpected document")
    return payload


def check_models(url=MODELS_URL, api_key: str = "", expected_model: str = MODEL_ALIAS,
                 expected_context: int = MAX_CONTEXT, timeout: float = TIMEOUT_S) -> dict:
    """Return the loaded model entry, or raise :class:`HealthError`."""
    if not api_key:
        raise HealthError("API_KEY is required")
    payload = _fetch_json(url, api_key, timeout)
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise HealthError("the model is not ready (no models reported)")
    entry = next((item for item in data
                  if isinstance(item, dict) and item.get("id") == expected_model), None)
    if entry is None:
        raise HealthError("the expected model alias is not listed")
    status = entry.get("status")
    if not isinstance(status, dict) or status.get("value") != "loaded":
        raise HealthError("the model is not loaded")
    context = entry.get("max_model_len") or entry.get("context_length")
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise HealthError("the model context is not ready")
    if context != expected_context:
        raise HealthError(
            f"the model context is {context}, expected {expected_context}")
    return entry


def check_health(url=HEALTH_URL, api_key: str = "", expected_model: str = MODEL_ALIAS,
                 expected_context: int = MAX_CONTEXT, timeout: float = TIMEOUT_S) -> dict:
    """Require the official health payload's loaded/max_context fields."""
    if not api_key:
        raise HealthError("API_KEY is required")
    payload = _fetch_json(url, api_key, timeout)
    if payload.get("status") != "ok" or payload.get("service") != "strata":
        raise HealthError("the official health payload is not ok")
    if payload.get("loaded") is not True:
        raise HealthError("the official health payload says the model is not loaded")
    if payload.get("model") != expected_model:
        raise HealthError("the official health payload reports another model")
    context = payload.get("max_context")
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise HealthError("the official health payload has no positive max_context")
    if context != expected_context:
        raise HealthError(
            f"the official health context is {context}, expected {expected_context}")
    return payload


def check_ready(models_url=MODELS_URL, health_url=HEALTH_URL, api_key: str = "",
                expected_model: str = MODEL_ALIAS,
                expected_context: int = MAX_CONTEXT,
                timeout: float = TIMEOUT_S) -> dict:
    """Authenticated model listing first, then the official loaded/context probe."""
    check_models(models_url, api_key, expected_model, expected_context, timeout)
    return check_health(health_url, api_key, expected_model, expected_context, timeout)


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        print("healthcheck-inkling-strata: takes no arguments", file=sys.stderr)
        return 2
    try:
        api_key = os.environ.get("API_KEY", "")
        if not api_key:
            raise HealthError("API_KEY is required")
        model, context = _expected(os.environ)
        check_ready(MODELS_URL, HEALTH_URL, api_key, model, context)
    except HealthError as error:
        print(f"healthcheck-inkling-strata: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # no traceback or environment dump in Docker logs
        print(f"healthcheck-inkling-strata: probe failed ({type(error).__name__})",
              file=sys.stderr)
        return 1
    print(f"ok: {model} loaded at {context} tokens per slot", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
