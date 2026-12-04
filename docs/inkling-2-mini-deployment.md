# Inkling 2 Mini: qualified live deployment

OpenAI-compatible base URL: **https://inkling.ash-siddiqui.com/v1**; model **`inkling-2-mini`**. Bearer API key required. This is a separate Coolify resource; original Strata is untouched. The client endpoint is HTTPS through Cloudflare; the Coolify route origin is exactly **`http://inkling.ash-siddiqui.com`** (scheme and host, no path), and deployment preserves that origin.

## API usage

Set `INKLING_API_KEY` securely in your environment; never commit it. Use streaming and adequate client timeouts for long prefills:

```sh
printf 'Authorization: Bearer %s\n' "${INKLING_API_KEY:?set securely}" | \
  curl --no-buffer --max-time 21600 --header @- \
  https://inkling.ash-siddiqui.com/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 19 + 23?"}],"max_tokens":256,"reasoning_effort":"minimal","chat_template_kwargs":{"reasoning_effort":"minimal"},"cache_prompt":true,"stream":true}'
```

Keep concurrency **at most four**, prefixes stable, and effort constant across turns. Empirically `none` renders effort **0.9**, whereas `minimal` renders **0.1**, not zero reasoning. Budget reasoning/special tokens as well as visible answers.

## What was measured

[Full-context evidence](<../experiments/inkling/results/e12-full-four.json>) qualifies four **262144-token total windows**, including system/tools/input/output—not 262144 input tokens plus output. Four distinct rendered inputs were **252892, 252890, 252878, 252879** tokens, each with **8192 reply allowance + 1024 reserve**.

- **8/8 rounds passed:** 32 exact retrieval answers, 96 needle values at approximately 10/50/90% depth; every server prompt count agreed with the measured count.
- All four streams actually decoded in contiguous overlapping windows, not merely allocated slots or simultaneous prefill. Near-full prefix reuse replayed at most **4 tokens**.
- Last six rounds after two warmups: median **20.873 generated tok/s aggregate** (~5.2 mean per stream) during four-active-decoder windows; median whole-batch request-wall throughput **19.9579 tok/s**. Counts include reasoning/special tokens; active-window rates exclude prefill and straggler tails.
- The short ~1K panel's **27.803 tok/s** versus **17.799** baseline is **not** the full-context rate.
- Cold full preparation: **47845.8599 s = 13.29 h**, approximately **21 prompt tok/s**. Massive cold histories can take **hours**; normal cached turns reuse the prefix. A restart/cache loss can require preparing again.
- Long qualification: peak **17.706 GiB total GPU used**, minimum **13.102 GiB host available**, **zero guard breaches**. Other workloads change these figures. Jellyfin was healthy with an eight-day uptime; old Strata was untouched.

This validates the measured retrieval/cache/concurrency scope, **not SWE/coding parity**, vision, drafting or speculative decoding. Only string `tool_choice: "required"` with a single tool was validated; this fork does not support named-tool-choice objects. Vulkan and optional `gpu-loop-experts` placement were only built/researched/unit-tested: **not model-qualified and not enabled**.

Strata's own v0.2.20 release now supports Mini, but its HIP build has no host-KV path and needs FP16/FP8 device caches, so four 256K windows do not fit this card with weights. That is why this deployment stayed on llama.cpp; details and a bounded A/B outline are in the [Strata update note](<strata-inkling-update.md>).

## Exact serving recipe

Use the canonical [machine recipe](<../recipes/archlinux/inkling/compose.yaml>), [HIP build](<../Dockerfile.inkling>) and [entrypoint](<../scripts/serve-inkling.sh>); source defaults are synchronized to the qualified 6656 MiB cache / microbatch 1. The local recipe publishes only on `127.0.0.1:18080`; the Coolify target uses service port `8080` and the exact route origin above. The origin is not the client `/v1` URL. Pin artifacts, not merely a mutable image tag:

| Setting | Qualified value |
| --- | --- |
| Image | `inkling-coolify:hip-e07` |
| Immutable image ID | `sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5cab69ed18c8e645` |
| Engine | `b12588-mix-c0c3de8` HIP, discrete RX 7900 XT |
| HDD weights | UD-Q3_K_XL, **13631778016 bytes**; Q4 retained, not serving |
| Weight revision | `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f` |
| Weight SHA256 | `f72f396d1b479b14d76346df80baa449c8b1f399653bff38fa4764b359a40048` |
| Context / slots | `1048576 / 4` → `262144` total tokens per window |
| KV / fitting | `q4_0` K and V; no unified KV; fit off; no context shift |
| Experts | CPU experts, GPU expert cache **6656 MiB**, CPU share **0** |
| Batch / microbatch / threads | `128 / 1 / 6` (batch threads `8`) |
| Checkpoints / loader / RAM prompt cache | `1 / none / 0` |
| Container resources | RAM **17 GiB**, memory+swap **17 GiB** (no extra swap), CPU shares **512** |

Deploy through the [deployment workflow](<deployment-workflow.md>): it projects the recipe and its Coolify metadata, including the exact route origin. Inkling is the only configured Coolify target, and the helper acts on that target only. The recipe keeps the read-only HDD model mount, supplies `API_KEY` from the environment, and constrains GPU selection to the discrete card. After recreation verify actual image/env, `/slots` capacities and resource limits; allocation alone is not qualification.

## Reproduce qualification privately

The [qualifier](<../scripts/qualify-inkling.py>) is **nonstreaming** and uses diagnostic endpoints. Run via host-local `127.0.0.1:18080`, not the public long-prefill route. `INKLING_KEY_FILE` below is an operator-supplied placeholder for a securely provisioned key file, not a published private path. Run smoke first, then half-context retrieval before the expensive full test:

```sh
python3 scripts/qualify-inkling.py --base-url http://127.0.0.1:18080 \
  --key-file "${INKLING_KEY_FILE:?set securely}" --output qualification-smoke --mode smoke
python3 scripts/qualify-inkling.py --base-url http://127.0.0.1:18080 \
  --key-file "${INKLING_KEY_FILE:?set securely}" --output qualification-half \
  --mode retrieval --context 262144 --fraction 0.5 --output-tokens 4096 --samples 1 --timeout 21600
python3 scripts/qualify-inkling.py --base-url http://127.0.0.1:18080 \
  --key-file "${INKLING_KEY_FILE:?set securely}" --output qualification-full \
  --mode concurrent --context 262144 --fraction 1 --output-tokens 8192 \
  --samples 8 --warm-concurrent --warm-retrieval --reuse-preparation --timeout 21600 --progress
```

Report the last six eligible rounds after two warmups. Do not overlap qualification with other inference experiments. See the [historical log](<../experiments/inkling/PLAN.md>) for controls and earlier candidates.

## Serving security and lifecycle

- Post-promotion public checks passed: TLS/correct model, missing/wrong keys **401** without redirects, structured chat and calculator `19 + 23 → 42` roundtrip. The service is live and healthy; a 401 probe is a negative-key check, not an outage.
- Public cold SSE test: **8146 prompt tokens**, **386.493 s** wall, first semantic text **384.98 s**, **12 heartbeats** about 30 s apart before text, **32 server-generated tokens**, and `[DONE]`. Cloudflare traversal exceeded 125 s without an added proxy. Streaming is required for long public HTTPS prefills; configure adequate read/overall timeouts. A fifth queued request is **not qualified**; heartbeats while awaiting a slot are not guaranteed.
- Port `127.0.0.1:18080` is **host-only diagnostics**, not a LAN endpoint. Use authenticated public HTTPS for clients; do not expose diagnostic ports or secrets.
- Docker restart policy remains **`unless-stopped`**. The qualification guard is temporary; it is **not installed as a production daemon**.
- The [guard helper](<../scripts/watch-inkling.py>) can run separately with an **18.5 GiB total GPU-used ceiling / 3 GiB host-available floor**. This is not a container GPU quota. It resolves a target to an immutable container ID: rearm it after every recreation, without hardcoding an old ID. SIGTERM requests shutdown, not proof of exit; verify exit and follow up only while idle.
