# Qwen4-35B-A3B Hosting & Optimisation Plan

> **Superseded 2026-12-04:** the live deployment is now `recipes/archlinux/qwen4-strata` — Strata 0.1.74, Unsloth UD-IQ4_XS, `q4_0` KV, four 131072-token slots (524288 combined), Loop deferred. It passed smoke, 64K/129.6K needle retrieval and the six-warm four-window soak, and measures ~86 tok/s single-stream decode against ~42 tok/s for the llama.cpp recipe below. The text below records the previous deployment and its hill-climb plan; keep it as the fallback and comparison.

## Current target

- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` — `Qwen4-35B-A3B-Q4_K_M.gguf` (36,007,915,136 bytes, SHA-256 `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`), staged at `/home/ash/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` (NVMe).
- **Engine:** Upstream `ggml-org/llama.cpp` `b12973` (ROCm/HIP `gfx1100` via ROCm 7.2.4 runtime closure), image `qwen4-coolify:hip-b12973` (`Dockerfile.qwen4`).
- **Recipe:** `recipes/archlinux/qwen4-35b-a3b/compose.yaml` + `coolify.json`.
- **Shared Coolify target:** reuses existing service UUID `7apmlm8onj5j6qzy9gfrnrwr` (`service_name: inkling`) with generic origin `http://llm.ash-siddiqui.com` (public client base `https://llm.ash-siddiqui.com/v1`, alias `qwen4-35b-a3b`).
- **Client contract:** the origin is generic; clients read the alias from `GET /v1/models`. DSH's `local` route declares `discoverModels` and refreshes that listing every minute, so a redeploy with a different alias appears without a DSH config edit. The Inkling recipes project to the same Coolify service and remain the rollback.
- **Context goal:** Currently deployed at `TOTAL_CONTEXT=262144` (256K tokens) shared across `PARALLEL=4` agents via `--kv-unified` (1M unified pool verified to allocate at `N_CPU_MOE=32`, deferred to hill-climb).

## Architecture & memory math (RX 7900 XT 20 GiB VRAM, 46 GiB RAM)

- 40 layers total: **10 `full_attention` (QSA)** (`2` KV heads × `256` head_dim) + **30 `linear_attention` (Gated DeltaNet)**.
- **KV cache for 1,048,576 shared tokens:**
  - `q4_0` K/V ≈ **5.6 GiB** VRAM
  - `q8_0` K/V ≈ **10.6 GiB** VRAM
- **GDN recurrent state:** ~60 MiB/slot × 4 slots ≈ **0.24 GiB** VRAM.
- **VRAM budget:** ~17 GiB usable (preserving ~3 GiB reserve for Jellyfin VAAPI) → ~10–11 GiB available for dense layers + GPU-resident MoE experts alongside 1M `q4_0` KV.

## Open item: Hill-climb throughput

Use `.agents/skills/inference-optimisation/SKILL.md` in a follow-up session to hill-climb throughput systematically:

1. **Compute theoretical ceilings** (`scripts/ceiling.py`) for RX 7900 XT (measured VRAM bandwidth + host DDR5 bandwidth for offloaded MoE/PLE).
2. **Establish noise-controlled baseline** (`c1` decode, `c4` concurrent decode, short/long prefill, TTFT, startup).
3. **Sweep highest-payoff levers (one change per A/B with controls):**
   - Maximize GPU-resident MoE layers (`N_CPU_MOE` sweep / selective `--override-tensor` keeping PLE on CPU mmap and hot MoE layers on GPU).
   - Speculative decoding via `ggml-org/Qwen4-35B-A3B-GGUF` MTP head (`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, 1.29 GB).
   - Batch / microbatch (`BATCH_SIZE`, `UBATCH_SIZE`) and `THREADS` / `THREADS_BATCH` for prefill vs decode tradeoff.
   - KV cache quant (`q4_0` vs `q8_0` vs `k8v4`) and `--cache-ram` prefix reuse.
4. **Qualify winner:** 50% and ~100% context needle retrieval, 4-agent concurrent soak, tool-calling roundtrip, then promote and deploy via `scripts/project-coolify.py` + `scripts/deploy-coolify.py`.
