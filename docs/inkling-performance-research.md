# Inkling 2 Mini on a 20 GB RX 7900 XT: what Strata's Hugging Face speed row means

Snapshot: **2026-11-23 UTC**. Public sources only. **No model was downloaded and no GPU, engine, container, endpoint or benchmark was run for this note.** Every tokens-per-second figure below is quoted from a source, taken from the repo's qualified baseline record, or is arithmetic from published constants and labelled as such. Nothing here qualifies this host.

Model sources are pinned to Hugging Face revision `04996a1e2c45009b6a04f2af126cb6bdb2ba3587`; Strata code sources are pinned to release tag `v0.2.20`, whose annotated tag `4920a3a4be0f3951dc84678b32a37eb12999b54f` resolves to commit `a34979fc94f3d126b9bb8210f4ad311345688b52` ([tag API](https://api.github.com/repos/Niko1221/Strata/git/tags/4920a3a4be0f3951dc84678b32a37eb12999b54f)).

## Bottom line

- The row is **Strata-native SQ-10 on a 20 GB RX 7900 XT connected over OCuLink**: prompt speed `2,685` (parenthetical `2,873 with 8 at once`), one-request output `54.7+`, `about 78+ with Beam`, and `352.3 with 64` ([model card, Performance table](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#performance-with-strata)).
- `352.3 with 64` is **total output across 64 concurrent requests**, not 64 times a per-request rate; even division is about **5.5 tok/s per request**, and the actual per-request distribution is not published. `54.7+` and `about 78+ with Beam` are single-request figures ([card method](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#performance-with-strata)). They are different metrics.
- The card **does not state the Strata version, context size, prompt/output lengths, sampling, host CPU/RAM/OS/ROCm, OCuLink generation, run count or variance**. Its raw README still contains an HTML `VERIFY` comment saying to add the version and context sizes and to check the `W=4 Beam / DSpark` reading ([card README line 176, raw revision](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md)). Those omissions are not filled in by any other first-party source found here.
- The card revision (`2026-11-22T08:40:56Z`) **predates the v0.2.20 release (`2026-11-22T23:20:39Z`)** that ships engine 0.1.66, and even [v0.2.19](https://github.com/Niko1221/Strata/releases/tag/v0.2.19) (`11:38:49Z`). Its engine revision is therefore unknown, not necessarily 0.1.66 ([HF model API](https://huggingface.co/api/models/strata-engine/Inkling-2-Mini-Strata), [release API](https://api.github.com/repos/Niko1221/Strata/releases/latest)).
- The row is **not a like-for-like comparison** with the qualified llama.cpp deployment's four 262,144-token windows: the engine and quant/quality differ, KV precision/placement is not stated for the row, and the row's context is not stated. It neither validates nor refutes the qualified baseline.

## What each advertised cell literally measures

The card's own definitions are: measured with **thinking off**; prompt speed is how fast the input is read; one request is the answer speed when one request runs alone, with draft decoding on (`W=4 Beam / DSpark`) unless marked plain; many-at-once is **the total written across that many requests running together**; `+` means at least that much ([card method bullets](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#performance-with-strata)). The headline "up to 250 tokens a second for one request, and over 4,000 in total with 64 requests" is explicitly about the **RTX 5090**, not the 7900 XT row ([card](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#performance-with-strata)).

| Advertised | What the card says it is | What is not specified | Correct reading |
| --- | --- | --- | --- |
| `2,685` | Highest prompt (input-read) speed measured on that machine; SQ-10 | Context length, prompt length, whether one request or aggregate, sampling, engine version | A best observed prefill number, not a fixed 2,685 tok/s guarantee |
| `2,873 with 8 at once` | Prompt speed with eight requests at once | Whether this is aggregate across eight or per-request; context; scheduling | Undefined aggregation; do not multiply by eight or divide by eight |
| `54.7+` | One-request output speed; `+` = at least | Prompt kind (code/math/chat absent for this row), draft state, temperature, output length, context | A lower bound on one-request decode under unstated conditions |
| `about 78+ with Beam` | One-request output with Beam | Sampling (Beam is greedy in code), output length, context, whether all experts were GPU-resident | A single-request, greedy, all-GPU figure; not a concurrent number |
| `352.3 with 64` | Total generated across 64 requests running together | Per-request distribution, context, output lengths, whether any drafting | Aggregate only; roughly 5.5 tok/s/request if evenly divided |

Two ambiguities matter more than the others:

1. **Draft/plain contradiction.** The card says one-request figures have draft decoding on unless marked plain, but `54.7+` is not marked plain and the same cell separately attributes `about 78+` to Beam. The card's own `VERIFY` note flags exactly this reading. Treat `54.7+` as the non-Beam figure and `78+` as Beam only as an interpretation, not a stated fact.
2. **Beam is not a general serving mode.** In the release source, the DSpark fast path is entered only when **exactly one slot is active** (`n_active == 1`), and the greedy Beam tree additionally requires a greedy sampler, no penalties, and decode headroom ([`ink_serve.h` L762-L768](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L762-L768)). The card recommends `temperature: 1.0` ([card settings](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#recommended-settings)); greedy Beam cannot run at that temperature. The card does not state the benchmark temperature.

## Advertised vs the qualified deployment

The qualified baseline is **llama.cpp HIP `b12588-mix-c0c3de8`**, Unsloth **UD-Q3_K_XL** (13,631,778,016 bytes on HDD), CPU experts with a **6,656 MiB GPU expert cache**, **UBATCH 1**, **Q4_0 K/V**, **context 1,048,576 / parallel 4** (262,144 total tokens per window), **17 GiB RAM cap**, on the shared RX 7900 XT 20 GiB host ([deployment record](inkling-2-mini-deployment.md)). Its measured full-window result is **20.873 generated tok/s aggregate** over four active ~252.9K windows, **27.803 tok/s** on a short ~1K panel, and roughly **21 prompt tok/s** for cold full-context preparation ([deployment record, "What was measured"](inkling-2-mini-deployment.md)).

| Advertised Strata SQ-10 figure | Card conditions | Qualified deployment condition | Comparable? |
| --- | --- | --- | --- |
| `2,685` prompt tok/s | SQ-10, 7900 XT, context/prompt length unknown, Strata version unknown | ~21 prompt tok/s cold at ~253K tokens, Q3_K_XL, CPU experts, llama.cpp | **No.** Context/engine/quant differ; card placement unstated |
| `2,873 with 8 at once` | Aggregate semantics unstated, eight requests | Four 262,144 windows, not eight short prefills | **No.** Different concurrency; context unstated |
| `54.7+` single-request decode | Draft state ambiguous, context unknown | Four-active aggregate 20.873 tok/s; short panel 27.803 tok/s | **No.** Single vs four-active and unknown context |
| `about 78+` with Beam | Single request, greedy/all-GPU implication, context unknown | Baseline did not qualify drafting; four real decoders | **No.** Beam cannot apply with multiple active slots |
| `352.3` with 64 | Total output across 64, context unknown | 20.873 aggregate across four ~253K windows | **No.** Different request count; context unstated |
| SQ-10 quality: 92.35% same next word, WikiText-2 PPL 6.461 | Pack compared to original, 2K WikiText-2 | UD-Q3_K_XL quality not measured in this repo note | **No basis** without a same-prompt quality test |

**Why the 64-request figure cannot be a 64×256K result:** 64 full 262,144-token windows would require **256 GiB** of FP8 global KV alone (`64 × 4 GiB`), before SWA, DSpark, weights and driver. The card does not state the context, but the arithmetic rules out 64 full qualified-size windows on a 20 GB card. That does not diminish the advertised number; it means the 64-request aggregate cannot be compared with the four-long-window baseline.

The official docs also caution that speed results depend on backend and machine, and that older tables were not re-measured in full for the current release ([`MODELS.md` L299-L311](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/MODELS.md#L299-L311)).

## SQ-10 artifact: size, layout, active weights

| Fact | Value | Source |
| --- | --- | ---: |
| SQ-10 file | **10,471,526,400 bytes = 10.47 GB = 9.75 GiB** | [HF tree API](https://huggingface.co/api/models/strata-engine/Inkling-2-Mini-Strata/tree/main?expand=true); [card Files](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#files) |
| SHA-256 | `ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934` | [SHA256SUMS.txt](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/SHA256SUMS.txt) |
| Pack version | `.strata` **v1.1** | [`ink_manifest.h` L1](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_manifest.h#L1-L1), [fit source L57](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L57-L62) |
| Section 1: dense trunk + DSpark | **1.87 GB** | [fit catalog](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L57-L62) |
| Section 4: expert bodies | **8.60 GB** | same |
| DSpark drafter | **embedded in every SQ pack**; no separate file required | [card quality note](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#how-close-is-it-to-the-original) |
| Vision | separate optional `Inkling-2-Mini-Vision.strata`, **636,526,592 bytes (0.64 GB / 0.59 GiB)**, lossless BF16 318.3M params | [HF tree API](https://huggingface.co/api/models/strata-engine/Inkling-2-Mini-Strata/tree/main?expand=true); [card quality note](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#how-close-is-it-to-the-original) |
| Active parameters | **3.4B per token**, **5.4B when the three repeated passes are counted**, of 26.4B total | [card intro](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#pick-your-pack) |
| Routing | 128 experts, top-8, no shared experts | [config.json](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/config.json) |
| Recommended GPU | 12 GiB for SQ-10; 4 GiB is enough to start with part of the model in system RAM | [card pack guidance](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#pick-your-pack) |

The complete text artifact is **10.47 GB**, smaller than the qualified **UD-Q3_K_XL** file's **13,631,778,016 bytes (13.63 GB / 12.696 GiB)** ([deployment record](inkling-2-mini-deployment.md)). The sizes are not a quality comparison: SQ-10 scores 92.35% next-word agreement and WikiText-2 PPL 6.461 against the original ([card quality](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#how-close-is-it-to-the-original)), while the Q3_K_XL quality was not measured in this repo note.

**Storage layout.** The container reader is six-section and 4 KiB-aligned, with per-section SHA-256 entries and a JSON manifest ([`strata_reader.hpp` L13-L31](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/artifact/strata_reader.hpp#L13-L31)); the v1.0 writer compresses that manifest with Zstd ([`strata_format.py`](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/tools/squant/strata_format.py)). The cold-store path addresses an expert body as `sections[4].file_offset + body_offset` ([`ink_cold_store.hpp` L46-L55](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_cold_store.hpp#L46-L55)). The fit module states that its `dense_gb` and `bodies_gb` values are the **exact Section 1 and Section 4 sizes from the verified v1.1 binaries** ([fit source L57-L62](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L57-L62)). No public v1.1 format-spec document was found at the release tag; the v1.0 writer/spec describes the same broad six-section shape, but its named sections should not be assumed to be byte-identical for this v1.1 pack. The reader exposes a format-minor byte from the header flags ([`strata_reader.hpp` L68](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/artifact/strata_reader.hpp#L68-L68)).

**Active-weight memory.** No fixed "active weight bytes" figure is published. The pack separates a **1.87 GB dense trunk** from **8.60 GB of all expert bodies**; only top-8 of 128 experts are selected per layer, and which bodies are touched depends on routing, so the per-token resident subset is data-dependent. The published parameter counts are 3.4B active before loop accounting and 5.4B with the repeated passes. Do not turn the 8.60 GB body total into an active-set number without a routing trace.

**"Fits in 12 GiB" is context-free.** The card states SQ-10 fits entirely in a 12 GiB card without stating the context ([card](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md#pick-your-pack)). Strata's own planner adds driver/desktop (1.60 GB), KV, SWA/ShortConv and DSpark on top of the 10.47 GB pack, and applies a 1.6x KV growth margin ([fit constants](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L22-L45)). By the planner's arithmetic, the 12 GiB claim is therefore only plausible at a short context; the exact context is not published.

## System RAM vs GPU KV, and HIP host-KV

**Short answer:** HIP has **no supported `--kv-offload` capacity path**; the v0.2.20 source does contain an **emergency pinned-KV spill** on VRAM-allocation failure, which the planner does not budget and which is not a supported four-window plan.

The planner's model is: **VRAM** holds the dense trunk, hot expert bodies, KV/SWA/ShortConv and DSpark; **system RAM** holds cold expert bodies; **SSD** holds colder expert bodies. It reserves **4.50 GB** of system RAM for the OS ([fit source L29](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L29-L29)). In normal planning it does not place KV in system RAM on HIP.

| KV fact | Value | Source |
| --- | ---: | --- |
| Global KV per token, FP16 | **32,768 B (32 KiB)** — 8 global visits x 8 KV heads x 128 dim x 2 (K+V) x 2 B | [fit source L41-L43](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L41-L43) |
| Global KV per token, FP8 | **16,384 B (16 KiB)** | same |
| SWA-1024 + ShortConv per slot | **0.172 GB FP16 / 0.088 GB FP8** | [fit source L44-L46](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L44-L46) |
| DSpark KV | **4,096 B/token + 0.11 GB base** | [fit source L27-L28](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L27-L28) |
| Driver/desktop reserve | **1.60 GB** | [fit source L23](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L23-L23) |
| Hybrid workspace | **0.85 GB** | [fit source L24](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L24-L24) |
| KV growth margin | **1.60x** peak-transient headroom | [fit source L25](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L25-L25) |
| Slots | each slot is allocated the **entire `--max-context`**, not a divided share; paged KV is lazy | [`ink_serve.h` L458-L465](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L458-L465) |
| HIP KV storage formats | **FP16 or FP8_E4M3 only**; one `is_fp8` flag selects page size | [`ink_hip_backend.hip.cpp` L1373](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1373-L1373) |

**Derived four-window arithmetic (not measured).** For four full 262,144-token windows:

- Global KV: **32 GiB FP16** or **16 GiB FP8** (4 x 8 GiB / 4 x 4 GiB).
- SWA/ShortConv for four slots: **0.688 GB FP16** or **0.352 GB FP8**.
- DSpark at 262,144: **1.184 GB** by the planner formula (counted once; actual per-slot drafter buffers can make it higher).
- Add driver 1.60 GB, hybrid workspace 0.85 GB, dense trunk 1.87 GB.

At FP8 that is **23.04 GB, about 21.45 GiB, before any expert body**, against a 20 GiB card (21.47 GB). Removing DSpark and the hybrid workspace still leaves ~21.00 GB (19.56 GiB) with no usable headroom for expert staging or attention scratch. The planner's 1.6x growth margin would raise the FP8 global payload alone to ~27.49 GB (25.6 GiB). FP16 is far worse: 32 GiB global KV before every other term. **Four full windows at the qualified shape do not fit with usable headroom under the released HIP KV modes; the stripped no-DSpark/no-workspace case is already at 19.56 GiB.**

**KV-precision difference from the qualified stack.** The qualified llama.cpp deployment uses **Q4_0 K/V** ([deployment record](inkling-2-mini-deployment.md)); released Strata HIP offers FP16 or FP8 only (above). The engine change therefore removes the sub-FP8 cache option used by the current four-window fit; `k8v4`/`k8v8` are accepted but allocate FP16-sized pages on HIP at this release.

**HIP host-KV is two different facts:**

1. **Policy/planner:** `--kv-offload` is accepted by the CLI ([`ink_main.cpp` L421-L422](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L421-L422)), but the fit planner explicitly excludes `hip` and `sycl` from host-KV support: "Only CUDA implements mapped pinned-host global KV offload ... HIP and SYCL keep global KV in VRAM" ([fit source L194-L197](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L194-L197)). The HIP backend contains no read of `opts.kv_offload` ([backend source](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp)).
2. **Emergency backend fallback:** when a KV pool cannot allocate in VRAM, the HIP backend retries the exact minimum and then falls back to **host-mapped pinned KV**, logging `spilled to host-mapped pinned KV` ([`ink_hip_backend.hip.cpp` L325-L350](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L325-L350)). The allocation is `hipHostMalloc` with mapped/coherent flags, i.e. pinned (unswappable) host memory mapped into GPU address space ([`hip_uma_guard.hpp` L255-L319](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/hip_uma_guard.hpp#L255-L319)).

So the stronger, accurate statement is: **HIP has no supported/policy host-KV capacity plan, but 0.1.66 has an unmetered emergency pinned-KV spill.** The planner does not count it, no first-party performance or qualification data is published for it, and it consumes locked host RAM. It is not evidence that four 262,144 windows are viable. The v0.2.20 release note's broad "automatic `--kv-offload auto` ... for 32K+ context" language ([release notes](https://github.com/Niko1221/Strata/releases/tag/v0.2.20)) is not backend-qualified and must not be read as HIP support.

### Lower-bit KV: accepted but not implemented on released HIP

The CLI accepts `--kv auto|fp16|fp8|k8v8|k8v4` ([`ink_main.cpp` L416-L420](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L416-L420)), but the HIP pool at the v0.2.20 source tag has only two shapes: FP8 (1 byte/element) or everything else (2 bytes/element). `alloc_slot()` ignores its `kv_dtype` argument ([`ink_hip_backend.hip.cpp` L1399](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1399-L1399)). Therefore `k8v4`/`k8v8` on released HIP allocate **FP16-sized pages**; only `fp8` reduces KV memory. This is documented in public issue [#6681](https://github.com/Niko1221/Strata/issues/6681), and a post-release `main` commit `759ccf6c` now rejects those modes on HIP with an explicit "allocates fp16-sized pages" error ([commit](https://github.com/Niko1221/Strata/commit/759ccf6c683b15990064d4efc1c7223088495486)); that guard is **not in the v0.2.20/0.1.66 release** (the tag still accepts them). The issue's own repro used a 24 GiB RX 7900 XTX, not this 20 GB XT, so its OOM depths are not transferable; the code behavior is.

## Beam/DSpark limits that matter for the row

The HIP Beam tree is real, not marketing: `kBeamW = 4`, up to `kBeamMaxSteps = 6` draft steps (max 7-token chain), tree verify up to `kTreeMaxM = 16` ([`ink_hip_tree.hip.h` L13-L16](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_tree.hip.h#L13-L16)). Its serving limits are the issue:

- **One active request only.** The serve fast path requires `n_active == 1`; with four real decoders it is skipped ([`ink_serve.h` L762-L768](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L762-L768)).
- **Greedy, no penalties only.** The tree path is gated on `rq.s.greedy() && !rq.s.penalties()`; non-greedy sampling takes the block-8 DSpark rejection path instead. The card recommends temperature 1.0 and does not state benchmark sampling.
- **All layers GPU-resident.** `dspark_spec_step_greedy` returns 0 if any layer's experts are not fully GPU-resident (`for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;`) ([`ink_hip_backend.hip.cpp` L1799](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1799-L1799)). CPU experts or SSD-streamed experts disable Beam.
- **Bench agrees:** `--bench` enables the speculative step only at `P == 1` ([`ink_main.cpp` L195](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L195-L195)); its output reports both `decode=... tps agg` and `tps/slot` ([`ink_main.cpp` L245](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L245-L245)).

Consequences for interpreting the card: `about 78+ with Beam` can only come from a **single-active, greedy, all-experts-on-GPU** configuration in the released engine. It cannot describe four active agents, and it cannot describe a CPU-expert/HDD-weight configuration like the qualified deployment. The released engine does not apply DSpark when more than one slot is active; the card does not state whether its 64-request run used any drafting. The `54.7+` single-request figure may or may not include non-Beam DSpark; the card's own text is contradictory, so do not attach a draft multiplier to it.

## Can more RAM or NVMe alone solve the restrictions?

No, not for the qualified shape, on this released engine path:

| Restriction | More system RAM alone? | More NVMe alone? | Why |
| --- | --- | --- | --- |
| Four 262,144-token KV windows on a 20 GiB card | **No** | **No** | KV is budgeted in VRAM on HIP; FP8 global KV alone is 16 GiB for four windows, and FP16 is 32 GiB. RAM does not add VRAM, and NVMe does not hold KV. The emergency pinned-KV spill is unpromoted and would consume locked host memory over PCIe. |
| Beam/DSpark with four active decoders | **No** | **No** | This is a scheduling/all-GPU gate in `ink_serve.h`/`ink_hip_backend.hip.cpp`, not a storage limit. |
| SQ-10 weight residency / CPU-expert or HDD stalls | **Can help** | **Can help** | The 8.60 GB expert-body arena can live in RAM, and the 10.47 GB pack can live on NVMe; that can remove weight streaming from the hot path at short context. It does not change KV capacity. |
| Cold start / first load from HDD | Partial | **Yes, for load/stream latency** | The current weights are on HDD; NVMe reduces first-load and cold-miss latency. It cannot reduce long-context prefill compute. |
| SQ-10 quality gap vs a different quant | **No** | **No** | Quality is a pack property; neither RAM nor NVMe changes it. |

The qualified host has 48 GB installed (README: "RX 7900 XT, Ryzen 9800X3D, 48 GB"), ~46 GiB visible in prior notes, a 17 GiB container RAM cap, and Jellyfin sharing the card ([README](../README.md#L244-L246), [Strata update note](strata-inkling-update.md), [deployment record](inkling-2-mini-deployment.md)). Adding RAM could make a larger pack or all-expert residency comfortable, and adding NVMe could shorten loads, but **neither changes the per-slot VRAM KV requirement or the single-active Beam gate**. A 16 GiB pinned-KV spill would also be unswappable host memory and would consume essentially the entire current 17 GiB container cap before the rest of the process.

## Evidence-based candidate tests (proposals, not implementation decisions)

These tests would resolve the unknowns above. None was run for this note, and none selects a deployment. They deliberately separate engine, quant, placement, context and drafting so a single result is not over-read.

| # | Test | Question it answers | Controls / evidence | Stop or interpretation rule |
| --- | --- | --- | --- | --- |
| 1 | Static artifact check: obtain SQ-10, `sha256sum`, `strata-inkling --info` | Is the file the advertised pack; what format/layers/visits/drafter does the binary report? | Expected SHA-256 above; record exact engine build and `--info` output | No inference about speed; a hash mismatch ends the test |
| 2 | Same-condition short A/B: SQ-10/Strata vs UD-Q3_K_XL/llama.cpp, 1K and 8K prompts, one request, fixed sampling and output length | Engine + quant difference at short context, without KV pressure | Same prompts, thinking off, same max tokens, record prefill/TTFT/decode; run SQ-10 with Beam off and, if greedy, Beam on | Does not transfer to 253K windows; only a short-context comparison |
| 3 | Single-slot context ramp: 32K, 64K, 131072, 262144 with `--max-context`, `--parallel 1`, FP8/auto | Largest single window that actually stays resident; actual KV dtype; whether the pinned spill appears | Record startup `kv_dtype`, VRAM, `spilled to host-mapped pinned KV` lines, prefill/decode | Any spill is a result, not a supported mode; do not call it a 256K win |
| 4 | Four-window attempt: four distinct ~252.9K inputs, 8192 output allowance + reserve, `--max-context 262144 --parallel 4` | Whether four full windows allocate and decode together at all | Same rendered inputs and needles as the qualified baseline; watch alloc/grow logs, VRAM, host RAM, per-slot and aggregate tok/s | If allocation fails or spills, stop treating it as comparable; a reduced-context pass is not a four-window solution |
| 5 | Draft gating: one active greedy, one active temperature 1.0, four active, all with the same prompts | Does `78+`-style Beam actually engage; what happens with CPU/SSD experts | Record sampler, active-slot count, whether all layers are GPU-resident, acceptance/output accounting | Beam-only gain must not be reported as multi-agent throughput |
| 6 | Quant A/B inside one engine: SQ-10 vs UD-Q3_K_XL on Strata 0.1.66, same prompts and context | Isolates pack/quality from engine differences; whether SQ-10's 92.35%/PPL 6.461 matters for this workload | Same engine, flags, context, sampling; run retrieval/needles and a coding/tool sanity set | A speed difference alone does not establish quality parity |
| 7 | Storage A/B: SQ-10 on HDD vs NVMe, cold load and first-use expert streaming | How much of the current cold-start/prefill pain is storage vs compute | Same pack/hash, same engine, measure load, first-token, expert-miss counters | If weights are fully resident, expect no steady-state effect; do not extrapolate |

A direct comparison with the qualified baseline requires at minimum: identical rendered prompts, identical per-window context, identical sampling/effort, identical output accounting, and a statement of whether weights/KV were in VRAM, RAM or on SSD. Without those, the card's numbers and the baseline's numbers are different experiments.

## Freshness check against `docs/strata-inkling-update.md`

- The update note's release identification is still current: **v0.2.20 is the latest release**, tag `4920a3a` resolves to `a34979f`, and `strata-inkling` is **0.1.66** ([release API](https://api.github.com/repos/Niko1221/Strata/releases/latest), [release page](https://github.com/Niko1221/Strata/releases/tag/v0.2.20)).
- The model card is **newer evidence than the update note** in one respect: it publishes the 7900 XT performance row and the SQ-10 quality figures. It does **not** add the missing engine/context methodology.
- The update note's "HIP host-KV not established; planner disables it" is correct as a **planner/policy** statement, but incomplete for 0.1.66: the HIP backend now has an emergency pinned-KV fallback. Its practical conclusion — do not assume four full windows fit — still holds.
- The update note's "DSpark requires one active request" and "HIP fused tree needs all layers GPU-resident" are confirmed in the release source (above).
- The update note's warning about `k8v4` not being validated for HIP is confirmed and sharpened: released HIP accepts it but allocates FP16-sized pages; post-release `main` rejects it. `fp8` is the only reduced-memory HIP KV mode in the release.
- The update note's capacity warning (32 GiB FP16 / 16 GiB FP8 global KV for four 262144 windows) matches the fit constants and the arithmetic here.
- The update note's 10.47 GB SQ-10 and 13.63 GB UD-Q3_K_XL figures match the HF tree and the fit catalog. The qualified deployment file is exactly 13,631,778,016 bytes (12.696 GiB) ([deployment record](inkling-2-mini-deployment.md)).

## Unknowns that remain

**About the advertised row**

- Strata engine version; whether it is 0.1.65, 0.1.66, or a pre-release build.
- Context size for every cell, prompt and output lengths, sampling/temperature, repetition/penalty settings, and number of runs.
- Whether `2,873 with 8 at once` is aggregate or per-request, and how the eight requests were scheduled.
- Whether `54.7+` is plain or DSpark-on; what prompt kind it used; whether `about 78+` is the W=4 greedy tree.
- Host CPU, RAM, OS, ROCm/driver, OCuLink generation/width, enclosure, power/thermal limits.
- Whether SQ-10 was fully VRAM-resident, and the exact `--max-context`/`--parallel` used.
- Per-request distribution behind `352.3 with 64`, and the actual per-request context lengths.

**About the artifact and runtime**

- Exact tensor formats/recipe of SQ-10; the card names SF4+MX8 for SQ-20 but not SQ-10. The HF `config.json` carries `modelopt`/`NVFP4` metadata, which does not document the `.strata` pack's per-tensor formats.
- Exact v1.1 section names/flags beyond the fit module's Section 1/Section 4 statement; no public v1.1 spec was found.
- Per-token active-weight bytes and the real resident expert set under routing.
- Actual VRAM/RAM split and KV dtype the Strata planner chooses on a 20 GiB gfx1100 card at 262,144 and at four slots; whether the pinned spill triggers and what it costs.
- Whether `--kv-offload` has any effect on this HIP build (source says no; not runtime-probed).
- Quality of SQ-10 vs UD-Q3_K_XL on this workload; the 92.35% next-word agreement and PPL 6.461 are not a coding/agent evaluation.
- Load time, first-token latency, and expert-miss behavior from HDD vs NVMe.
- Whether the post-release `k8v4`/`k8v8` rejection changes any recommended command; it is not in 0.1.66.

## Sources

**Model and artifact (first-party)**

- Model card, pinned revision: <https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md>
- Raw card used for exact text: <https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md>
- Config: <https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/config.json>
- Checksums: <https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/raw/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/SHA256SUMS.txt>
- Model API (revision, dates): <https://huggingface.co/api/models/strata-engine/Inkling-2-Mini-Strata>
- File tree/sizes/LFS OIDs: <https://huggingface.co/api/models/strata-engine/Inkling-2-Mini-Strata/tree/main?expand=true>

**Strata release and source (pinned to v0.2.20 / a34979f unless noted)**

- Release: <https://github.com/Niko1221/Strata/releases/tag/v0.2.20> · API: <https://api.github.com/repos/Niko1221/Strata/releases/latest> · tag: <https://api.github.com/repos/Niko1221/Strata/git/tags/4920a3a4be0f3951dc84678b32a37eb12999b54f>
- Fit/catalog and KV constants: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py>
- Serve loop: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h>
- HIP backend: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp>
- HIP Beam tree: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_tree.hip.h>
- CLI: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp>
- Manifest/reader/cold store: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_manifest.h> · <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/artifact/strata_reader.hpp> · <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_cold_store.hpp>
- HIP mapped allocation: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/hip_uma_guard.hpp>
- Model docs/speed caution: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/MODELS.md>
- KV-mode issue and post-release guard: <https://github.com/Niko1221/Strata/issues/6681> · <https://github.com/Niko1221/Strata/commit/759ccf6c683b15990064d4efc1c7223088495486>

**Repo records used only for the qualified baseline**

- [Qualified deployment](inkling-2-mini-deployment.md)
- [Current Strata source check](strata-inkling-update.md)
- [Host measurement context](../README.md#measured-on-this-host-rx-7900-xt-ryzen-9800x3d-48-gb)
