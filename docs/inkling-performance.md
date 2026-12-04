# Inkling 2 Mini performance screens

**Status: complete (`completed-with-negative-cases`), 2026-11-23 17:46:54 UTC.** Completed: the UB1/UB4 HTTP A/B, the UB16 startup check, native Strata SQ-10 short and 4×32K screens, all-GPU llama-bench, storage reads, and production restoration. Two recorded negative outcomes: the UB16 GPU startup failure and the 64K trial stop at its seven-minute screen budget. Neither is a throughput result. **UB1 is restored and publicly post-checked; no candidate is promoted.**

**Newer (2026-12-02):** a same-card decode A/B of the deployed Strata 0.1.70 profile against stock Strata with and without DFlash 2 is in [inkling-strata-decode-ab.md](<inkling-strata-decode-ab.md>).

These are short **screens**, with small sample counts and descriptive medians — not a qualification, SLA or quality verdict. Model-card context and source-level calculations live in [the performance research note](<inkling-performance-research.md>); this page keeps only the measured screens. Raw HTTP reports, comparison data and caveats are in the [E14 result](<../experiments/inkling/results/e14-performance-screen.json>) and [configuration](<../experiments/inkling/configs/e14.json>).

## Fixed setup

| Item | Value |
| --- | --- |
| Image / engine | `inkling-coolify:hip-e07`, `sha256:d0a2effe…e645` / `b12588-mix-c0c3de8` HIP |
| Weights | UD-Q3_K_XL, `f72f396d…a40048`, HDD-backed |
| Context | `TOTAL_CONTEXT=1048576`, `PARALLEL=4` → 4 × 262144 per-window |
| Experts / KV | CPU experts, 6656 MiB GPU cache, CPU share 0, Q4_0 K/V |
| Resources | 17 GiB RAM and memory+swap; CPU shares 512; threads 6 / batch 8 |
| Only variable | `UBATCH_SIZE` 1 → 4 (UB16 tested separately) |

Profiles: [UB1](../recipes/archlinux/inkling/compose.yaml), [UB4](../recipes/archlinux/inkling-ub4/compose.yaml), [UB16](../recipes/archlinux/inkling-ub16/compose.yaml). Actual n_ctx was 4 × 262144. Both completed HTTP runs passed structured chat and the calculator `19+23` tool/result roundtrip returning 42.

## UB1 → UB4 HTTP A/B

Same image, engine, Q3 file, cache, CPU share, resources, total context and parallel; only microbatch changed. `cache_prompt` was false and reasoning effort was `minimal` with a 256-token budget.

| Phase | Samples | Metric | UB1 | UB4 | UB4 change |
| --- | ---: | --- | ---: | ---: | --- |
| short (832 prompt) | 2 | TTFT | 41.943 s | 18.897 s | 55% lower (factor 2.22) |
| short | 2 | prefill | 19.913 tok/s | 44.428 tok/s | 123% higher (factor 2.23) |
| short | 2 | decode | 21.777 tok/s | 21.208 tok/s | 2.6% lower (factor 0.97) |
| short | 2 | request wall | 53.548 s | 30.805 s | 42% lower (factor 1.74) |
| medium (6420 prompt) | 1 | TTFT | 319.726 s | 140.007 s | 56% lower (factor 2.28) |
| medium | 1 | prefill | 20.090 tok/s | 45.914 tok/s | 129% higher (factor 2.29) |
| medium | 1 | decode | 21.214 tok/s | 21.976 tok/s | 3.6% higher (one sample) |
| medium | 1 | request wall | 331.643 s | 151.492 s | 54% lower (factor 2.19) |
| four cold requests | 1 batch | request-wall aggregate | 5.117 tok/s | 10.170 tok/s | 99% higher (factor 1.99) |
| four cold requests | 1 batch | batch wall | 200.106 s | 100.684 s | 50% lower (factor 1.99) |

The four-request case had actual inputs 835–847 tokens each and 256 generated each (1024 total), with all four requests in one cold batch. Its **request-wall** rate includes prefill, queueing and straggler tails; it is not active-window throughput and is not directly comparable to the earlier 20.873 four-full-cached aggregate or 27.803 short-cached result. The raw report leaves `active_window_aggregate_tps` null, and no value is invented.

Peak total VRAM was 17.3957 GiB (UB1) and 17.4286 GiB (UB4); minimum host available was 19.0237 and 18.5939 GiB; guard breaches were 0. Decode differences are small and no decode gain is proven. The short and medium panels are descriptive only.

**Startup caveat:** the recorded startup values (116.807 s UB1, 110.711 s UB4) came from a field named `startup_seconds_warm_filesystem`, but **filesystem cache state was uncontrolled**. Report them as `startup_seconds_uncontrolled_cache`; do not read them as an HDD/NVMe engine-load A/B.

## UB16: startup failure, not a throughput result

The full UB16 profile failed startup with `RestartCount=1` and `OOMKilled=false`. The diagnostic log records the exact failure:

```text
allocating 4314.91 MiB on device 0: cudaMalloc failed: out of memory
graph_reserve: failed to allocate compute buffers
failed to allocate compute pp buffers
server_run_i: exiting due to model loading error
```

The failed allocation was 4,524,513,664 bytes (~4.214 GiB). An initial five-minute readiness failure was followed by a bounded retry that reproduced the restart/error. This is a **GPU VRAM** allocation failure, not a physical-RAM OOM. No UB16 throughput value exists and none is claimed.

## Synthetic native Strata SQ-10

Engine 0.1.66, BUILD source `2e87c08db18a`, SQ-10 pack, native `fp8` KV, 32,768-token max context per slot, 1024 prompt / 256 generation per slot, GPU experts 8.6 GiB, RAM experts 0, 3072 MiB VRAM reserve, 6 CPU threads. This is a one-shot synthetic bench, not chat or HTTP.

| Variant | Parallel | Draft | Prefill (aggregate) | Decode (aggregate) | Decode per slot |
| --- | ---: | --- | ---: | ---: | ---: |
| P1 plain | 1 | off | 1894.2 tok/s | 67.9 tok/s | 67.9 tok/s |
| P1 auto | 1 | auto requested | 1937.8 tok/s | 87.8 tok/s | 87.8 tok/s |
| P4 plain | 4 | off | 1517.2 tok/s | 129.7 tok/s | 32.4 tok/s |

Draft `auto` was requested, but Beam engagement was not counted, so no Beam acceleration is proven. There is no semantic-quality proof for these synthetic screens.

The separate all-GPU llama-bench screen (same HDD-cached GGUF, `-ngl 99`, batch/microbatch 128, 3 reps) measured prompt-only 1024 at 781.376 tok/s and decode-only 256 at depth 0 at 34.053 tok/s. Placement, microbatch and context all differ from the native 1K-depth and HTTP measurements; there is no direct causal A/B.

## Filled 4 × 32K case

Four windows of 32,512 prompt + 256 generation, max context 32,768 per slot, parallel 4, `fp8`, draft off:

- prefill **347.7 aggregate tok/s** in 374.07 s;
- decode **73.8 aggregate tok/s** (18.4 per slot) in 13.88 s;
- 396.279 s including load; peak total VRAM 14.5567 GiB; minimum host available 29.8001 GiB; 0 guard breaches.

This passes **synthetic allocation and throughput only**. It is not retrieval, tool or coding-quality qualification at full context.

## 64K case: stopped at the screen budget

The four-slot 64K trial (parallel 4, fp8, draft off; 65,536 context per slot; 65,280 prompt + 256 generation) was **stopped intentionally at its seven-minute screen budget after 420.32998 s**. Immediately before the stop, `RestartCount=0`, the container was running, `OOMKilled=false` and exit code 0. Peak GPU was 16.55235 GiB, minimum host available 29.15593 GiB, guard breaches 0.

There is **no completed bench summary, `throughput` is null and `capacity_proved` is false**. The stop is not an OOM and is not evidence of successful full-window completion. No 64K throughput value is invented.

## Restoration and public post-check

The restore helper started the qualified UB1 image with the verified environment and resources, replaced the container healthy, and confirmed **4 × n_ctx=262144** slots and the route origin. The full window ended at 17:45:25 UTC — 52 m 50.5 s from the original start, within one hour — with `restored: true`. The initial and follow-up CLI windows exited 1 for the recorded negative outcomes (GPU startup failure and 64K budget stop), not because restoration failed.

Public post-check at **2026-11-23T17:46:54Z** passed: production healthy on the immutable image, `UBATCH_SIZE=1`, `PARALLEL=4`, `TOTAL_CONTEXT=1048576`; missing and wrong keys returned 401; public redirects 0; authenticated model endpoint 200 for `inkling-2-mini`; arithmetic returned 42; trial containers 0; Jellyfin healthy; 30 unrelated IDs stable. 1 sentinel ID changed; this evidence does **not** assert its cause. 0 unrelated mutations were requested. The HDD SQ10 source cache remains retained.

## Storage, host RAM and model staging

Actual two-sample 1 GiB sequential O_DIRECT reads: HDD **137.374 MiB/s**, NVMe **5409.710 MiB/s** (~39.38×). This is file-read speed, not engine-load or generation speed; no global cache drop or deletion was used.

The host has 48 GB installed. The post-run snapshot at 17:49:41 UTC reports 46.151 GiB host RAM, 18.954 GiB available and 3.99988 GiB swap used. Two consecutive 1-second `vmstat` intervals showed swap-in/out 0; that zero covers only those two short post-run intervals, not the whole benchmark or long-term paging. Host availability stayed healthy through the completed screens. The capacity data do not justify a RAM purchase: more RAM would not solve the GPU compute OOM, the HIP KV VRAM limit, or the single-active-request Beam gate. This is not a claim that RAM bandwidth never limits.

The HDD download cache is retained. The verified SQ-10 pack is staged at [Inkling-2-Mini-SQ-10.strata](</home/ash/models/inkling-2-mini/Inkling-2-Mini-SQ-10.strata>): **10,471,526,400 bytes**, SHA-256 `ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934`. About 65 GiB NVMe was free after staging and the latest post-run free figure is 64.1659 GiB; no cleanup is needed and no existing data was deleted. Use [scripts/stage-model.py](<../scripts/stage-model.py>) as `--source ABS --destination ABS --sha256 HEX [--dry-run]`: it defaults to a 20 GiB free-space reserve, copies only, never overwrites, does not auto-evict, and retains the source.

## Promotion and next steps

UB1 remains the **authoritative qualified baseline**, restored and publicly verified. UB4 is a measured screen with **no Coolify target** and is not promoted. The Strata native and bench paths are **not promoted**; the bench recipe is not a serving path.

1. Before any UB4 promotion, run the full four-window 256K retrieval, tool and eight-round qualification. That was not done in this one-hour screen.
2. A fast Strata smaller-context serving profile is separate work: it needs an HTTP wrapper plus semantic tool and coding-quality tests. Do not deploy the bench recipe as a serving path.
3. Keep the HDD download cache, stage active packs to NVMe, and do not buy more RAM yet. No hardware upgrade or quality parity is promised.

First-party sources: [Strata Inkling model card](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata), [Strata v0.2.20 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.20). Details and source citations are in [the research note](<inkling-performance-research.md>).
