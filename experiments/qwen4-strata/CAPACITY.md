# Qwen4-35B-A3B — GGUF capacity audit (Strata 0.1.74, RX 7900 XT 20 GiB)

Read-only source audit, 2026-12-04. No GPU run. All byte counts are bytes unless explicitly GiB;
`GiB = 2^30 B`.

Scope: main `strata` engine, GGUF IQ4_XS first / IQ3_XXS fallback, four 131072-token batch slots,
**Loop deferred**. `strata-q4-lite` is single-sequence and is not the target for four slots.

Labels used below:

- **[M]** measured or source-pinned exact value.
- **[S]** source-derived formula/constant (static analysis, not a runtime measurement).
- **[E]** estimate that depends on an unmeasured model/engine quantity. Do not treat as a fit guarantee.

---

## 0. Correction: `--batch 4` owns five contexts, not four

`--batch N` allocates **N slot sessions plus the main/solo admission session**:

- The main session is allocated before batch:
  `cudaMalloc(&sbuf, session_bytes(g, o.max_context, K, 0, hi0))` at
  `engine/src/program/generate.cpp:8091`.
- `--batch` then carves `o.batch` more sessions:
  `for (int b = 0; b < fit; ++b) { cudaMalloc(&buf, bytes); session_init(...); bslot_ss[k].push_back(...); }`
  at `generate.cpp:8423-8447`.
- A `BGEN` request reads its prompt into the main session, then `copy_to_slot` copies main -> slot:
  `generate.cpp:17407-17446` (main `ss` is the `from`), and the copy is invoked before batch decode
  (`generate.cpp:24300`).
- The main session is not freed until end of run: `cudaFree(sbuf)` at `generate.cpp:26294`.

So for `--batch 4` the resident context count is **5** (one admission + four slots); at
`--max-context 131072` the engine reserves **5 × 131072 = 655360 cells**, not 524288. The start line
`--batch: 4 slot sessions on CUDA0 (X GiB each)` excludes the main session; it is part of the
baseline already allocated when the expert cache is sized.

This changes both VRAM and pinned-host KV totals by 25% versus a four-session assumption.

---

## 1. KV and session bytes per context

Qwen4 geometry (source): 10 QSA layers, 2 KV heads, head_dim 256; 30 GDN layers. Full-attention
placement every 4th layer; Q4_K_M log says 10 QSA layers and the 40-layer layout
(`docs/QWEN4_35B.md:85`, `engine/src/core/session.cpp:54-75`).

Per 131072-cell context, per QSA layer:

| Format | KV bytes/cell | KV per context (10 layers) | Indexer + page table (10 layers) | GDN state (30 layers) | RoPE (one QSA state) |
|---|---:|---:|---:|---:|---:|
| q4_0 | 576 | 0.703 GiB | 0.158 GiB | 0.061 GiB | 0.031 GiB |
| int8 | 1,056 | 1.290 GiB | 0.158 GiB | 0.061 GiB | 0.031 GiB |
| k8v4 | 816 | 0.996 GiB | 0.158 GiB | 0.061 GiB | 0.031 GiB |
| fp16 | 2,048 | 2.500 GiB | 0.158 GiB | 0.061 GiB | 0.031 GiB |

Sources/formulas:

- `kv_block_bytes` `engine/src/kernels/cuda/kv_stream.cu:253-260`: q4_0 `rows*144*2 = 2304 B / 4 cells`;
  int8 `rows*256*2 + rows*4*2*2 = 4224 B / 4 cells`; fp16 `8192 B / 4 cells`; `rows = n_head_kv * page_size = 8`.
- `qsa_state_bytes` `engine/src/core/layer.cpp:799-816`: page table, indexer pooled rows
  `(max_cells/idx_block + 2) * idx_dim * 4`, tail/dead, and one RoPE table per session.
- `session_bytes` `engine/src/core/session.cpp:54-75`: GDN state `gdn_state_floats` per layer plus
  QSA states and buffers, aligned; one session per context.
- `--kv-resident N` uses `KvPlan` (`layer.cpp:754-780`): only `N` cells per QSA layer stay in VRAM;
  the full K/V is allocated in pinned host (`layer.cpp:930-950`).
- The **indexer/pooled-key cache is not streamed**: `pooled_rows` remains `max_cells/idx_block + 2`
  even when KV is streamed (`layer.cpp:799-816`). That is ~0.158 GiB per context at 131072.

### [E] Session bytes per context

| Format | No streaming | `--kv-resident 20480` |
|---|---:|---:|
| q4_0 | ~0.97–1.02 GiB | ~0.38–0.40 GiB |
| int8 | ~1.55–1.67 GiB | ~0.47–0.49 GiB |

These are the sum of the table above plus QSA scratch, MoE/block buffers and PLE history; the engine
prints the exact value as `--batch: 4 slot sessions on CUDA0 (X GiB each)`.

### [M] Measured anchors

- 3090 Qwen4, int8 KV, **per slot** K/V pinned: 2.58 GiB at 256K, 5.16 GiB at 512K, 10.31 GiB at 1M
  (`docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md:78-82`).
  At 131072: 1.290 GiB per slot; ×5 contexts = **6.45 GiB pinned**.
- q4_0 at 131072: 0.703 GiB per slot; ×5 = **3.52 GiB pinned**.
- Without streaming, the same KV is in VRAM: q4_0 5 × 0.97 = **~4.85 GiB**; int8 5 × 1.55 =
  **~7.8 GiB**.

---

## 2. GGUF tensor/byte inventory

### [M] Local Q4_K_M (parsed read-only; calibration only)

`/home/ash/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf`, 882 tensors, GGUF v3:

| Component | Bytes | GiB |
|---|---:|---:|
| File | 36,007,915,136 | 33.535 |
| Tensor data | 35,996,910,080 | 33.525 |
| PLE `per_layer_token_embd.weight` (Q5_0) | 14,080,315,392 | 13.113 |
| Routed experts (120 tensors) | — | 18.164 |
| Dense excluding PLE/experts | — | 2.247 |
| `output.weight` Q6_K | 417,177,600 | 0.389 |
| `token_embd.weight` Q4_K | 286,064,640 | 0.266 |
| Per-layer expert blob | min 452,984,832 / max 522,190,848 / mean 487,587,840 | 432 / 498 / 465 MiB |

This matches the 2080 Ti Qwen4 start log: `expert arena … 18.16 GiB`, `largest blob 2.04 MB`,
`772 MiB` pack + `847 MiB` native projections + `417 MiB` Q6_K head + `1992 MiB` MTP.

### [M]/[S] Target quants

From `qwen4_family.GGUF_QUANTS` (`terminal/strata_control/qwen4_family.py:351-357`) and
`qwen4_fit.py:23,25,36`:

| Item | UD-IQ4_XS | UD-IQ3_XXS |
|---|---:|---:|
| Shard 1 (dense + experts) | 20,516,282,464 B = **19.107 GiB** | 17,214,963,808 B = **16.032 GiB** |
| Pack (dense) | 800,000,000 B = 0.745 GiB [E] | 819,744,211 B = 0.763 GiB [M] |
| PLE shard 2 (IQ4_NL, shared) | 11,520,258,240 B = **10.729 GiB** [M] | same |
| `vram_min_gib` table | 20.0 [S] | 16.0 [S] |
| Experts, VRAM/arena | ~16.0–17.0 GiB [E] | **13.2 GiB** [M] |
| Dense + head | ~1.9–2.2 GiB [E] | ~1.9–2.2 GiB [E] |
| MTP sidecar if used | 2,006,805,984 B; ~1.99 GiB VRAM [M] | same |

Anchors:

- IQ4_XS on a 24 GiB 3090: **10,240/10,240 experts at 256K**, 10,063/10,240 at 1M; MTP ~1.96 GiB
  (`docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md:71-82`).
- IQ3_XXS on a 24 GiB 4090: **10,240 experts = 13.2 GiB**
  (`docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs/README.md:65`).
- Per-expert slab arithmetic (3,145,728 weights/expert): IQ4_XS block 136/256 B/weight ->
  1.671 MB/expert all-IQ4_XS; IQ3_XXS 98/256 -> 1.204 MB; Q4_K 144/256 -> 1.770 MB; Q6_K 210/256 ->
  2.581 MB. Dynamic outlier layers move the total; use the engine's `loaded X GiB` line as truth.

---

## 3. Expert cache sizing (`--expert-cache auto`)

Source: `generate.cpp:9471` (`free_b = device_free_bytes()` after weights/sessions/head/drafter),
`:9595-9600` (`reserve = (vram_reserve_mib + owned_prefill_mib)<<20 + mtp_bind + pipe_first`),
`:9603-9612` (mean 256-byte layer blob for heterogeneous native packs), `:9615-9637`:
`slots = (free_b - reserve - 256 MiB) / blob`, then `min(slots, profile.size())`.
Formula: `engine/include/strata/core/auto_cache.hpp:33-45`.

- `--expert-profile` is a **ranking**, not a cache size. `--expert-cache auto` fills the VRAM tier from
  it; `--expert-cache N` sets slots; `--expert-cache 0` is off (default).
- `--expert-cache-per-layer` gives each layer its own slots; help at `generate.cpp:1491-1496`.
- **There is no `--gpu-experts` flag in this engine.** That spelling belongs to the hy4flash/SYCL path.
  The main-engine equivalent is `--expert-cache N` plus `--pcie-frac` (GPU vs CPU share of misses).
- `--expert-profile-save` learns routing; it is not required for a first run.

With 20 GiB total, `--vram-reserve-mib R` leaves roughly `R + 256 MiB` free after the auto cache, so
total device use settles at about `20 GiB - (R + 0.25 GiB)`. That is the only in-engine total-residency
control here (there is no `--vram-cap-mib` on this engine).

---

## 4. Host accounting (do not hard-code “26 GiB is free”)

`available_host_bytes()` is the **smallest** of (`engine/include/strata/core/conversation_memory.hpp:13-30`):

1. `/proc/meminfo` `MemAvailable` (+ reclaimable ZFS ARC share);
2. every visible cgroup `memory.max`/`memory.high` minus usage/current, with clean file-cache credit;
3. an explicit `--memory-limit-mib` / `STRATA_MEMORY_LIMIT_MIB` cap minus current usage.

Pinned/locked/shared memory is charged in full and is **not** credited. `--memory-limit-mib` should be
the candidate container’s actual cap, not assumed 26 GiB. The start log prints the governing term:

```
strata generate: memory guard: limit X GiB (source: cgroup|meminfo|flag), current Y GiB, reclaimable cache Z GiB; available A GiB …
```

Measured host at idle (current service, before candidate): total 49,554,444,288 B = **46.15 GiB**;
`MemAvailable` 28,597,907,456 B = **26.63 GiB** (later ledger sample 26.83 GiB). So the current
`A` for `available_host_bytes()` is about **26.6–26.8 GiB**, and with a 26 GiB cgroup it is lower
by the container’s current usage. Use the log’s `A`; do not substitute “26 GiB cap = 26 GiB headroom”.

The 3 GiB floor is a **host MemAvailable floor** (`STRATA_SLOT_RAM_RESERVE_GIB=3` and
`--ram-keep-gib`; see `generate.cpp:8370-8415`, `8969-8985`), not the GPU cap. It is also not full
process accounting: the batch guard counts the expert arena and the slots’ pinned K/V, but not the
engine’s RSS/PLE cache. Add ~2 GiB (estimate) for those.

### [E] Host requirement per configuration

`host_need ≈ arena + 5 × KV_slot_host + engine/PLE (~2 GiB)`

| Config | Arena | 5 × pinned KV | +process/PLE | host_need | minimum A for 3 GiB free |
|---|---:|---:|---:|---:|---:|
| IQ4_XS + q4_0 stream | 16.0–17.0 | 3.52 | 2.0 | **21.5–22.5** | **24.5–25.5** |
| IQ4_XS + int8 stream | 16.0–17.0 | 6.45 | 2.0 | **24.5–25.5** | **27.5–28.5** |
| IQ3_XXS + q4_0 stream | 13.2 | 3.52 | 2.0 | **18.7** | **21.7** |
| IQ3_XXS + int8 stream | 13.2 | 6.45 | 2.0 | **21.7** | **24.7** |

At the current measured A ≈ 26.6 GiB: IQ4_XS+q4_0 leaves ~4.1–5.1 GiB; Q3+q4_0 ~7.9 GiB;
Q3+int8 ~4.9 GiB; IQ4_XS+int8 leaves ~1.1–2.1 GiB, below the 3 GiB floor **unless** host RAM is
freed, the measured arena is at the low end, or the candidate cgroup/current usage leaves more room.
This is a conditional conclusion, not “int8 impossible”.

---

## 5. GPU arithmetic with five resident contexts

Weights and sessions are before the cache. Sessions use [E] values: q4_0 stream ~0.38–0.40 GiB;
int8 stream ~0.47–0.49 GiB; no-stream q4_0 ~0.97–1.02; no-stream int8 ~1.55–1.67.
Five contexts = 5 × those.

| Config | Weights | 5 sessions | Experts | Total at `R=2048` | Total at `R=3072` | Cache at R=3072 |
|---|---:|---:|---:|---:|---:|---:|
| IQ4_XS q4_0 stream | 1.97 | 1.9–2.0 | 13.2–13.8 [E] | ~17.75 | ~16.75 | ~12.9 GiB (~7,400 slots, 72%) |
| IQ4_XS int8 stream | 1.97 | 2.35–2.45 | 13.2–13.8 | ~17.75 | ~16.75 | ~12.4 GiB (~7,200, 70%) |
| IQ4_XS q4_0 no stream | 1.97 | 4.85–5.1 | 10.5–11.0 | ~17.75 | ~16.75 | ~9.8 GiB (~5,700, 56%) |
| IQ3_XXS q4_0 stream | 1.95 | 1.9–2.0 | 13.2 | ~17.75 | ~16.75 | ~12.9 GiB (~9,800, 96%) |
| IQ3_XXS int8 stream | 1.95 | 2.35–2.45 | 13.2 | ~17.75 | ~16.75 | ~12.4 GiB (~9,400, 92%) |

Notes:

- `R=2048` means `--vram-reserve-mib 2048`: total ~17.75 GiB, **~2.25 GiB free** under the 18.5 GiB
  protective cap. `R=3072` leaves ~3.25 GiB free, total ~16.75 GiB (the 3 GiB Jellyfin reserve).
- The auto cache stops at `reserve + 256 MiB`; the cache numbers above are `total - weights - sessions`.
- IQ4_XS total experts remain **[E] 16–17 GiB** (§2). The 13.2–13.8 GiB column above describes an estimated **GPU cache allocation**, not the full host arena. The exact arena and cache bytes must be read from startup; do not infer all-resident fit from that cache column.
- Q3_XXS + q4_0 at **R=2048** puts all 10,240 experts in VRAM (cache ~13.85 GiB); at R=3072 it keeps
  ~9,700 (95%). IQ3_XXS + int8 is all-resident at R=2048 (~13.45 GiB) and ~9,400 at R=3072.
  Q4-first is IQ4_XS + q4_0, not int8, on the measured host.

---

## 6. Recommended invocation — Q4-first, Q3 fallback

### Primary: IQ4_XS, q4_0 KV, 4 batch slots + admission context

```sh
STRATA_SLOT_RAM_RESERVE_GIB=3 \
./strata --serve --gpu 0 \
  --pack /models/qwen4/pack-UD-IQ4_XS \
  --native /models/qwen4/qwen4-35b-a3b-iq4xs-trunk40.gguf \
  --native-dense-gguf /models/qwen4/qwen4-35b-a3b-iq4xs-trunk40.gguf \
  --ple-gguf /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --expert-profile /models/qwen4/expert-profile-40x256.bin \
  --expert-cache auto \
  --prefill 4096 --max-context 131072 --batch 4 \
  --kv q4_0 --kv-resident 20480 \
  --vram-reserve-mib 3072 \
  --memory-limit-mib <actual candidate cgroup cap> \
  --ple-io direct --ram-keep-gib 3 \
  --conversation-cache-mib 0 \
  --spec 2
```

Expected [E], verify in the log:

- `--batch: 4 slot sessions on CUDA0 (X GiB each)` — X ~0.38–0.40; **plus the main session**.
- `KV streaming: … GiB pinned RAM` — ~**3.52 GiB** (5 contexts × 0.703), not 2.8.
- `expert cache auto: … -> N slots` — N ~**7,400** at R=3072; ~8,000 at R=2048.
- `expert arena … loaded X GiB` — 16.0–17.0.
- `memory guard: … available A GiB` — must satisfy `A ≥ 24.5–25.5` for the 3 GiB host floor.
- `INFO batch_slots=4`.

If `STRATA_SLOT_RAM_RESERVE_GIB=3` cuts the count to 3, or host free is below 3 GiB, or N is far below
7,000: fall back to Q3_XXS (q4_0 or int8) rather than silently dropping the host floor. If R=2048 is
acceptable (2.25 GiB VRAM free, under the 18.5 cap by 0.75), it buys ~600 extra slots.

### Fallback: IQ3_XXS

Same command with `--pack …IQ3_XXS`, `--native …iq3xxs-trunk40.gguf`, `--native-dense-gguf …`,
`--ple-gguf …IQ3_XXS-00002-of-00002.gguf`, and either:

- `--kv q4_0 --kv-resident 20480` — all 10,240 experts, ~9,800 slots at R=3072, host ~18.7 GiB
  (A required ~21.7), or
- `--kv int8 --kv-resident 20480` — ~9,400 slots, host ~21.7 GiB (A required ~24.7).

Do not switch the default to Q3 without measuring the Q4 candidate; the Q3 rows are the safety net,
not a quality-equivalent substitute.

### Do not use

- `--mtp`: ~1.99 GiB VRAM + ~0.9 GiB host; ~1,000 cache slots. Omit for 4×128K.
- `--ple-io ram`: table 10.73 GiB locked; policy needs table + arena + 8 GiB headroom, which the
  measured host does not hold. Default direct is correct; forced RAM would starve the arena.
- `--mmap-experts` as a free saving: cold path measured 71.97 vs 34.78 ms/token
  (`generate.cpp:1537-1541`); it trades RAM for decode time.
- `--prefill` above 4096 for the 4-slot fit; larger chunks borrow more cache slots and evict experts.
- Assuming 4 contexts: the engine holds 5 (admission + 4 slots).

---

## 7. What is not claimed

- **No decode or prefill tok/s ceiling is claimed here.** The unknowns that dominate are:
  long-context sparse-QSA selection traffic at 128K, the batch window’s expert union (two slots may
  route the same expert; the union is not `4 × top_k`), the CPU pool’s time per missed expert, PLE
  direct-read latency, and the actual IQ4_XS arena/cache slots. Measured proxies exist (3090 IQ4_XS
  ~155.8 tok/s single at 256K; 4090 IQ3_XXS ~257.5 tok/s single at 32K) but they are different cards,
  contexts and engines and are **not** a ceiling for this candidate.
- **No claim that IQ4_XS + int8 KV is impossible.** It requires `A ≥ ~28.3 GiB` for the 3 GiB host
  floor (arena ~16.8 + 5×1.29 + ~2 process + 3). The current measured A is ~26.6; freeing host RAM or
  a lower measured arena could change it. Measure before rejecting.
- **PLE direct latency at 128K is extrapolated** from the source’s measured 845 ms at an 8K prompt
  (×16 ≈ 13.5 s); it is not a 128K measurement. It affects TTFT, not the fit.
- The current service is llama.cpp Q4_K_M, not Strata. None of the above is a performance comparison
  to it.

---

## 8. Source references

- `engine/src/program/generate.cpp:8091, 8423-8447, 17407-17446, 24300, 26294` — main session,
  N batch sessions, main -> slot copy, main not freed. **[S]**
- `engine/src/program/generate.cpp:9471-9637` — free before cache, reserve, mean blob, auto slots. **[S]**
- `engine/include/strata/core/auto_cache.hpp:33-45` — slot formula. **[S]**
- `engine/src/core/session.cpp:54-75` — session bytes. **[S]**
- `engine/src/core/layer.cpp:754-816, 930-950` — KV plan/resident ring, indexer pooled rows, pinned host. **[S]**
- `engine/src/kernels/cuda/kv_stream.cu:253-260` — KV bytes per cell. **[S]**
- `engine/include/strata/core/conversation_memory.hpp:13-30`; `engine/src/core/expert_source.cpp:432-540`
  — `available_host_bytes` = min(MemAvailable, cgroup room, flag cap); pinned memory charged full. **[S]**
- `engine/include/strata/core/ple_residency.hpp:17-22`; `generate.cpp:6571-6606` — PLE admission and
  measured 845/451/132 ms at 8K. **[S]/[M]**
- `engine/src/program/generate.cpp:8969-8985, 9329` — arena headroom, loaded GiB. **[S]**
- `terminal/strata_control/qwen4_family.py:351-357` — IQ4_XS/IQ3_XXS shard bytes and `vram_min_gib`. **[M]**
- `terminal/strata_control/qwen4_fit.py:23,25,36` — PLE/MTP/build bytes. **[M]**
- Local Q4_K_M GGUF header parse, `/home/ash/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf`
  — 882 tensors; 18.164 GiB experts, 2.247 GiB dense, 13.113 GiB PLE. **[M]**
- 3090 Qwen4 IQ4_XS report — per-slot context, 10,240 experts at 256K, 10,063 at 1M. **[M]**
- 4090 IQ3_XXS report — 10,240 experts = 13.2 GiB. **[M]**
- `docs/BATCHING.md:5,113` — batch shares dense/expert reads; each slot gets its own session;
  2..8 slots on one GPU. **[S]/[M]**
- `engine/src/program/generate.cpp:1458` — `--help` crash: `Decode about 3% slower` must be `3%%`;
  `% s` reads a wild `char*`. Help path only; captured truncation is the stdio buffer boundary, not
  the crash site. **[S]**
