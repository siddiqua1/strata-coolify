# Strata SQ-10 shared/paged KV on a 20 GB RX 7900 XT: source facts

Snapshot **2026-11-23 UTC**. Public upstream sources and static artifact inspection only. **No Docker/container, GPU, inference, model-server endpoint or model run was performed for this note**; only public source and release-artifact downloads. All capacity figures below are source arithmetic from published constants plus the repo's measured screens; they are **not runtime validation**.

Pinned upstream: Strata release [`v0.2.20`](https://github.com/Niko1221/Strata/releases/tag/v0.2.20), annotated tag `4920a3a4be0f3951dc84678b32a37eb12999b54f` → commit `a34979fc94f3d126b9bb8210f4ad311345688b52` ([tag API](https://api.github.com/repos/Niko1221/Strata/git/tags/4920a3a4be0f3951dc84678b32a37eb12999b54f)). Source citations use that commit. Model facts use the SQ-10 artifact already pinned in [the performance research note](inkling-performance-research.md).

## Bottom line

1. **Strata HIP already has a shared, paged, lazy global-KV pool across slots.** It is one `VisitKvPool` per visit for all slots, with a per-slot page table, a global free list, 64-token pages, and on-demand growth. `--max-context` is a **per-slot logical cap**, not a physical preallocation ([`ink_batch.h` L13-L14](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_batch.h#L13-L14), [`ink_hip_backend.hip.cpp` L224-L237](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L224-L237)).
2. **One 262,144-token worker plus three short workers is supported at the KV layer, with no per-slot VRAM quota.** The long slot can touch 4 GiB of FP8 global KV; the shorts only touch the pages they use. But `--max-context` is uniform for all slots, pages are never evicted, and all slots share one growable pool. A short worker can grow to 262,144 too; nothing reserves the long worker's pages or stops a late allocation from spilling.
3. **A 1M-token single window is not physically supported on 20 GB.** FP8 global KV alone is **16 GiB** (17.18 GB) at 1,048,576 tokens; even with zero GPU experts, adding the 1.87 GB dense trunk and 2.45 GB planner overhead reaches the card. The only path is the unmetered pinned-host fallback, which is an emergency spill, not a supported capacity mode.
4. **HIP has no supported host-KV policy, no lower-bit KV implementation, no spill-disable flag, and no KV-budget/admission hook.** `--kv-offload` is accepted but not read by the HIP backend; `--vram-reserve-mib` is read by CUDA/EP code but not by the HIP backend. On exhaustion the pool tries host-mapped pinned KV, reallocating the whole pool and copying it; if that fails, the engine prints `ERR fatal GPU error` and exits.
5. **The Python wrapper can bound concurrency count, not KV bytes.** `--max-queue`/`queue-timeout` produce `429 admission_full` / queue timeouts, but admission is `batch_slots + max_queue`; it never checks free pages or KV bytes. A single admitted long prompt can still drive the pool into spill. Only engine settings (`--max-context`, `--parallel`, expert placement) bound KV.
6. **DSpark/Beam: the fast path requires one active slot; the fused greedy Beam tree additionally requires all experts GPU-resident.** At 262,144 tokens the planner charges **1.184 GB** of DSpark KV/scratch; with four active slots DSpark is skipped entirely. That memory plus full 8.6 GB GPU experts does not fit the same 3 GiB reserve as the no-DSpark case.
7. **`llama.cpp --kv-unified` is a partitioning policy, not extra VRAM.** In the exact `b12588-mix-c0c3de8` source, unified sets `n_ctx_seq = n_ctx`; non-unified sets `n_ctx_seq = n_ctx / n_seq_max`. Both allocate `n_ctx` cells total (one stream vs `n_seq_max` streams). Unified lets one sequence borrow idle cells; it does not reduce the pool. The current production command passes `--no-kv-unified` to force `1048576 / 4 = 262144` per slot; that is a fixed-partition choice, not a model limitation.
8. **Pooling is not prefix dedup.** Strata pools physical pages across different slots; it does **not** share duplicate prefix content across slots. Its only prefix reuse is per-slot `cached_prefix`/`prompt_ckpt_prefix`. Pooling adds no VRAM capacity; it avoids committing untouched virtual capacity. Page tables and FP8 scales add a small real overhead (≈0.5 MiB of tables and ≈17 MB of scales at 256K FP8; ≈2 MiB and ≈67 MB at 1M).

## Release and build identity (verified)

| Fact | Value | Source |
| --- | --- | --- |
| Latest release | `v0.2.20`, published `2026-11-22T23:20:39Z`, not prerelease | [release API](https://api.github.com/repos/Niko1221/Strata/releases/latest) |
| Tag → commit | `4920a3a…` annotated tag → `a34979fc94f3d126b9bb8210f4ad311345688b52` | [tag API](https://api.github.com/repos/Niko1221/Strata/git/tags/4920a3a4be0f3951dc84678b32a37eb12999b54f) |
| Main after release | `923e2df4d060c4b6ac061c6c32f53cb56d35a2f7`, documentation-only | [commit API](https://api.github.com/repos/Niko1221/Strata/commits/923e2df4d060c4b6ac061c6c32f53cb56d35a2f7) |
| Installed build source (repo record + asset) | `2e87c08db18aa4577c22fd623d6ba53252719d63`; asset `BUILD.json`: `"source": "f-0220-rc 2e87c08db18a"` | [performance record](inkling-performance.md#synthetic-native-strata-sq-10); asset `BUILD.json` |
| Installed vs release | `2e87c08` is **2 commits behind** `a34979f`; only 3 files differ: `engine/src/kernels/cuda/rdna_mmvq.cu` (+5/−2), `engine/src/prefill/gemm.cu` (+1/−1), `engine/src/split/CMakeLists.txt` (+1/−1) | [compare API](https://api.github.com/repos/Niko1221/Strata/compare/2e87c08db18aa4577c22fd623d6ba53252719d63...a34979fc94f3d126b9bb8210f4ad311345688b52) |
| HIP asset | `strata-inkling-0.1.66-linux-x86_64-hip-rx7900.tar.gz`, **96,248,735 B**, SHA-256 `4def626b047c4da3d1a2e4973ddd0881e984335e8f068fad60ee0da678942cbd` | [asset](https://github.com/Niko1221/Strata/releases/download/v0.2.20/strata-inkling-0.1.66-linux-x86_64-hip-rx7900.tar.gz) |

The compare result is the important one: the source at the installed build's reported revision (`2e87c08`) has serve, KV, manifest and terminal files identical to `v0.2.20`; the three differences are compute/prefill/build files. The published asset's `BUILD.json` reports the same build source (`f-0220-rc 2e87c08db18a`), so source citations to `a34979f` describe the installed engine's KV/serve logic, not a bit-identical rebuild of its kernels.

## How the HIP KV pool actually works

`VisitKvPool` is instantiated once per visit: 8 global visits and 40 SWA-1024 visits for this model. Each pool owns a page table of `max_slots × max_pages_per_slot` entries and one set of K/V/scales buffers for all slots. A logical page belongs to a slot; its physical page comes from the pool's shared free list.

| Question | Source fact | Citation |
| --- | --- | --- |
| Shared across slots? | One pool per visit with `max_slots` page-table rows; free pages are shared by all slots | [`ink_hip_backend.hip.cpp` L224-L237, L272-L283](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L224-L283) |
| Paged? | 64-token pages (`kKvPageTokens = 64`); a page is `64 × kv_dim × elem_b` bytes for K and the same for V | [`ink_batch.h` L13-L14](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_batch.h#L13-L14), [`ink_hip_backend.hip.cpp` L286-L303](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L286-L303) |
| Lazy? | Init allocates only the page table; K/V buffers are allocated by `grow_pool` when `ensure_page` first needs them. The serve comment says "lazy paged KV uses near-zero memory until populated" | [`ink_serve.h` L458-L465](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L458-L465), [`ink_hip_backend.hip.cpp` L388-L407](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L388-L407) |
| Per-slot cap | `max_pages_per_slot = ceil(max_ctx / 64)` for each global pool; `alloc_slot` records `sl.max_ctx = max_ctx`; the request path rejects `prompt_len >= eff_max_ctx` | [`ink_hip_backend.hip.cpp` L1329-L1334, L1399-L1414](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1329-L1414), [`ink_serve.h` L578-L580](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L578-L580) |
| Physical cap | `max_total_pages = max_slots × max_pages_per_slot`; growth never exceeds that. At `--parallel 4 --max-context 262144` this is 16,384 pages per global visit (2 GiB for that visit; 16 GiB across all 8 visits if every slot filled), but only touched pages are allocated | [`ink_hip_backend.hip.cpp` L306-L311](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L306-L311) |
| No preallocation | `init()` allocates only `d_pt` (the page table); K/V/scales buffers start empty | [`ink_hip_backend.hip.cpp` L258-L269](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L258-L269) |
| Growth | On a miss, `grow_pool` doubles capacity (`cap × 2`) or steps by 32 pages (8 pages when free VRAM is under 512 MiB), then allocates a **new** buffer, copies the old K/V/scales, and frees the old one | [`ink_hip_backend.hip.cpp` L306-L386](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L306-L386) |
| Transient headroom | Because new + old coexist during the copy, the transient is up to ~3× the old pool on a clean doubling; the fit planner applies a **1.60× KV growth factor**, which is an assumption, not an allocation cap | [`inkling_fit.py` L24-L25, L158-L170](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L24-L170) |
| Eviction | None of used pages. `used_pages` only increases; pages are returned only by `free_slot_pages`, called from `free_slot`, not from `reset_slot` or per-request completion. Slot page mappings persist across requests and are overwritten in place | [`ink_hip_backend.hip.cpp` L272-L283, L1414-L1417](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L272-L283) |
| Compression/shrink | No shrink or compaction path; the pool only grows | [`ink_hip_backend.hip.cpp` L306-L386](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L306-L386) |

**Consequence for the requested shape.** `--parallel 4 --max-context 262144` gives four slots, each logically able to reach 262,144, sharing one lazy global pool. A long slot that actually reads 262,144 touches 4,096 pages in each of the 8 global visits: **4 GiB FP8 global KV** (plus scales). Three short slots at ~8K each touch ~128 pages per global visit each: ~0.40 GB total. There is no per-slot reservation; if a short slot later reads 200K, it consumes pages from the same pool.

## Capacity arithmetic: 256K long + three short

Published fit constants: FP8 global KV **16,384 B/token**; FP8 SWA-1024 + ShortConv **0.088 GB/slot**; driver/desktop **1.60 GB**; hybrid workspace **0.85 GB**; DSpark **0.11 GB + 4,096 B/token**; SQ-10 dense trunk **1.87 GB**, expert bodies **8.60 GB** ([`inkling_fit.py` L22-L46](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L22-L46)). These are decimal GB unless labelled GiB.

| Case | Global KV | SWA/conv | Trunk + overhead + 8.60 GB experts | Total, DSpark off | + DSpark |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256K long + 3 × 8K short | 4.295 + 0.403 = **4.698 GB** | 0.352 GB | 1.87 + 1.60 + 0.85 + 8.60 = **12.92 GB** | **17.97 GB** | **19.15 GB** |
| 256K long + 3 × 32K short | 4.295 + 1.610 = **5.905 GB** | 0.352 GB | 12.92 GB | **19.18 GB** | **20.36 GB** |
| 4 × 256K (reference) | **17.18 GB** | 0.352 GB | 12.92 GB | **30.45 GB** | **31.63 GB** |
| 1M single slot | **17.18 GB** (16 GiB) | 0.088 GB | 12.92 GB | **30.19 GB** | **34.59 GB** |

The card is **20 GiB = 21.47 GB**. A 3 GiB (3.22 GB) reserve leaves **18.25 GB** usable. Under that budget:

- **256K + 3 × 8K, DSpark off** fits by only ~0.28 GB; this is tight, not comfortable. FP8 scales add ~0.017 GB and page tables ~0.0005 GB, shrinking the margin further.
- **256K + 3 × 32K** exceeds the 3 GiB reserve (~0.93 GB over) but is under the bare card; it will pressure the reserve and may spill if anything else (Jellyfin) is using VRAM.
- **DSpark on** exceeds the reserve in both cases: at 8K shorts it is under the bare card by ~2.3 GB but over the 3 GiB reserve by ~0.9 GB, with no prefill scratch.
- **4 × 256K** needs ~30.5 GB; the prior research's "does not fit" conclusion is confirmed by these constants.
- **1M single slot** needs ~30.2 GB even before DSpark; CPU-only experts still leave 17.18 + 0.088 + 1.87 + 2.45 = **21.59 GB**, already above the card before scratch. A spill at 1M would allocate ~16 GiB of pinned host KV, against a 17 GiB container RAM cap before weights/process.

**The fit planner will not offer this shape, and that is not a runtime verdict.** `global_kv_gb()` multiplies `ctx` by every slot, and `non_expert_gb()` applies the 1.60× growth factor; on a 20 GB HIP card `auto_fp8_kv()` also stays FP16 because HIP host offload is excluded and `parallel < 16` ([`inkling_fit.py` L112-L136, L158-L170, L194-L197](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L112-L197)). The planner therefore budgets every slot as full and cannot recommend one-long/three-short; the backend's post-load FP8 auto-select and lazy touched-page allocation are a different path. That gap is a planning limitation, not proof that the shape runs.

The arithmetic is anchored by the measured 4 × 32K and 4 × 64K screens: the same constants predict 14.36 GiB and 16.36 GiB, against measured peak **14.5567 GiB** and **16.55235 GiB** respectively ([performance record](inkling-performance.md#filled-4--32k-case), [64K case](inkling-performance.md#64k-case-stopped-at-the-screen-budget)). That is evidence the accounting is in the right range; it is **not** a 256K or 1M measurement.

The 64K trial was **stopped at its seven-minute budget after 420.33 s**, not OOM; it proves neither full 64K completion nor 256K viability ([performance record](inkling-performance.md#64k-case-stopped-at-the-screen-budget)). No native 256K prefill or decode result exists.

### Throughput facts, not a 256K prediction

At 32K, the native SQ-10 screens measured **67.9 tok/s** solo plain, **87.8 tok/s** solo with `--draft auto` requested, **129.7 tok/s aggregate** at P4 short, and **73.8 tok/s aggregate** for four filled 32K slots ([performance record](inkling-performance.md#synthetic-native-strata-sq-10), [4×32K](inkling-performance.md#filled-4--32k-case)). The qualified llama.cpp production baseline is **20.873 tok/s aggregate** over four real ~252.9K windows ([deployment record](inkling-2-mini-deployment.md)). The 67.9 and 87.8 solo figures are **3.3×** and **4.2×** that aggregate; the filled 4×32K aggregate is **3.5×**; the 129.7 P4-short aggregate is **6.2×** but uses four short slots, not four 256K windows. These are different engine, quantization, context and workload. **No native 256K or 1M decode/prefill rate exists.** Long-context attention and prefill scratch grow with context; do not carry the 32K multiplier to 256K.

## KV precision, host spill, stats, and failure

| Topic | Source fact | Citation |
| --- | --- | --- |
| HIP KV formats | Only `FP16` and `FP8_E4M3` change allocation. `is_fp8` selects 1 byte/element; everything else is 2 bytes. `k8v8`/`k8v4` are accepted by the shared CLI, but `alloc_slot` ignores its `kv_dtype` argument, so released HIP allocates **FP16-sized pages** for them | [`ink_hip_backend.hip.cpp` L1329-L1341, L1373-L1382, L1399-L1414](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1329-L1414), [`ink_main.cpp` L414-L420](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L414-L420) |
| FP8 auto-select | The backend auto-selects FP8 after load when post-load free VRAM is less than the FP16 need + ShortConv + 512 MiB (1.5 GiB on Windows). This is separate from the fit planner's `auto_fp8_kv` | [`ink_hip_backend.hip.cpp` L1343-L1356](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1343-L1356) |
| Host KV policy | The fit planner explicitly excludes `hip` and `sycl`: only CUDA implements mapped pinned-host global KV offload; HIP keeps global KV in VRAM | [`inkling_fit.py` L194-L197](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L194-L197) |
| `--kv-offload` | Parsed into `bopts.kv_offload`, but the HIP backend source at this tag has no read of it; the HIP pool uses host-mapped KV only through the emergency fallback | [`ink_main.cpp` L421-L422](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L421-L422), [`ink_backend.h` L34](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_backend.h#L34) |
| Spill trigger | If VRAM allocation fails, retry the exact minimum; if that fails, allocate the **whole new pool** in `hipHostMalloc` mapped/coherent memory, copy old pages, set `host_offload = true`, and log `spilled to host-mapped pinned KV`. All later growth of that pool stays host-mapped | [`ink_hip_backend.hip.cpp` L325-L350](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L325-L350), [`hip_uma_guard.hpp` L255-L319](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/hip_uma_guard.hpp#L255-L319) |
| Disable spill? | **No flag or environment variable found** in the HIP backend. `host_offload` starts false and is set only by the allocation-failure path. There is no `STRATA_*` or `IK2_*` spill switch in the inspected source | [`ink_hip_backend.hip.cpp` L228, L255, L325-L350](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L228-L350) |
| VRAM reserve | `BackendOpts::vram_reserve_mib` is documented as a reserve, but the HIP backend has no read of it; the reads found are in CUDA and EP-dual-GPU code. `--vram-reserve-mib` therefore does not cap the HIP KV pool | [`ink_backend.h` L26](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_backend.h#L26), [`ink_cuda_backend.cu` L188-L189](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/cuda/ink_cuda_backend.cu#L188-L189), [`ep_dual_gpu.cu` L913-L914](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ep_dual_gpu.cu#L913-L914) |
| Stats | `STATS` reports `active_slots`, `max_slots`, `vram_experts`, `ram_experts`, `total_experts`, `kv` dtype. No free pages, pool bytes, or token counts. `BackendStats` has `vram_used_bytes`/`vram_total_bytes`, but `STATS` does not print them | [`ink_serve.h` L637-L643](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L637-L643), [`ink_backend.h` L40-L49](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_backend.h#L40-L49) |
| Python metrics | The Python wrapper does not send `STATS`; it reads `INFO`/`READY`/`DONE`, exposes `/slots`, `/props`, `/metrics`, `/v1/telemetry`. `/v1/telemetry` carries slot states and the server's other telemetry; the inspected code exposes no per-pool KV bytes | [`server.py` L7015-L7055](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7015-L7055), [L7298-L7315](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7298-L7315) |
| Exhaustion behaviour | `ensure_page` → `grow_pool` failure returns false; `forward_batch` returns false; the serve loop prints `ERR fatal GPU error: …` and **returns 1**, ending the engine process. If the host spill succeeds there is no error, only the log line | [`ink_hip_backend.hip.cpp` L400-L402](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L400-L402), [`ink_serve.h` L939-L943](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L939-L943) |

This is the central operational risk: **a KV grow failure is an engine-fatal error, not a request-level 4xx**. The Python wrapper can only report a dead engine / 503; it cannot salvage the process. A successful pinned spill avoids the crash but removes any VRAM bound and puts the long-context KV over PCIe.

## Admission and queueing: count, not bytes

The Python server's admission limit is `max(1, engine.batch) + max_queue`; `reserve_inference` refuses with HTTP 429 `admission_full` when that count is full. `queue-timeout` bounds the wait for the first engine turn ([`server.py` L4204-L4206, L4217-L4232](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L4204-L4232), [L7379-L7389](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7379-L7389), [L8748-L8757](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L8748-L8757)).

The inspected admission path reads only a count; it never checks free pages, pool bytes, or projected KV. `prepare()` compares the prompt with `max_context` and shortens `max_tokens` if needed; it does not assign a smaller context to a short slot ([`server.py` L5362-L5400](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L5362-L5400)). Therefore:

- A wrapper **can** refuse by concurrency (`max_queue`) or by its own application-level prompt-length policy.
- A wrapper **cannot** guarantee "three shorts stay short" or "the long worker never spills" using engine hooks; no per-slot quota, no KV budget, no spill-off switch.
- `--max-queue 0` with four slots bounds concurrent calls to four, but all four may be long.

## Native `--serve` line protocol

The engine is stdio-only: no host, port, TLS, or API-key flags. `--serve` reads commands from stdin and prints lines to stdout. The header documents `HELLO / GENERATE <req_id> / CANCEL <req_id> / STATS` as extended commands on the same non-blocking loop ([`ink_serve.h` L1-L3](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L1-L3)); the CLI help has no host/port option ([`ink_main.cpp` L486-L491](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp#L486-L491)).

| Direction | Exact line | Meaning |
| --- | --- | --- |
| Engine → | `INFO engine=strata-inkling-<ver> arch=inkling2_loop backend=hip model=<file> layers=24 visits=48 vocab=… chunk=… batch_slots=<P> slot_read=1 kv_dtype=fp8|fp16 drafter=dspark|none drafting=dspark|off images=… image_pad=… parallel=64` | Static shape. `batch_slots` is the actual slot count; `parallel` is the 64-slot capability |
| Engine → | `READY <eff_max_ctx> stop hold holdb` | Ready; per-slot context; optional stop/hold/hold-batch |
| Client → | `GEN <max_new> [k=v ...] <ids>` | Solo request on slot 0 |
| Client → | `BGEN <slot> <max_new> [k=v ...] <ids>` | Batch request on a slot |
| Client → | `GENERATE <req_id> <max_new> [k=v ...] <ids>` | Request by id; engine picks a free slot |
| Client → | `STOP`, `BSTOP <slot>`, `CANCEL <req_id>`, `QUIT`, `HELLO`, `STATS` | Control |
| Engine → | `T <id>` / `T <req_id> <id>` / `BT <slot> <id>` | Token on solo / by-id / batch slot |
| Engine → | `DONE <n> <prompt> <prompt_ms> <decode_ms> <reason> <accepted> <offered> <reused>` | Solo final; `GENERATE` prefixes it with the request id; a batch slot ends with `BDONE` |
| Engine → | `BADM <slot> <cont>`, `BDONE <slot> <n> <reason> <ms> read=<ms>`, `PP …`, `RESUME <n>`, `ERR …` | Admission, batch final, progress, reused prefix, error |

Sampling keys accepted on `GEN`/`BGEN`/`GENERATE` are exactly `temperature`, `top_p`, `top_k`, `min_p`, `penalty_repeat`, `penalty_freq`, `penalty_present`, `penalty_last_n`, `pen_from`, `seed`, `prefill`, `slot_read`, `image`, `hold`; `pcie_frac`, `spec_min_p`, `prefill_pipe` are accepted and ignored ([`ink_serve.h` L247-L340](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L247-L340)). A busy slot or all-slots-busy returns `ERR busy: all <P> parallel slots active` ([`ink_serve.h` L682-L717](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L682-L717)).

## Official Python HTTP wrapper

The official HTTP layer is the Python terminal `serve/server.py`, not the native engine. It supports OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI Responses `/v1/responses`, `/v1/models`, `/props`, `/slots`, `/health`, `/metrics`, `/v1/telemetry`, optional MCP tools and image generation ([`server.py` L1-L30](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L1-L30)).

| Contract | Exact fact | Citation |
| --- | --- | --- |
| Entry point | `python -m serve.server --engine strata --config <json> --host <addr> --port <port> --api-key <key>`; `strata serve --profile … --port 8095` is the packaged launcher form | [`server.py` L8617-L8662](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L8617-L8662), [`TERMINAL.md` L231](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/TERMINAL.md#L231) |
| Core config fields | `exe`, `args`, `cwd`, `tokenizer`, `model_name`; setup also writes `log`, `lib_dirs`, `port`, `backend`, and optionally `host`, `api_key`, `parallel`, `drafting`, `vision`. `arch` is optional; the `strata-inkling` exe name also identifies the family | [`setup_config.py` L433-L435](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/setup_config.py#L433-L435), [`server.py` L8618-L8619](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L8618-L8619) |
| `args` | Must **not** include `--serve`; the wrapper launches `[exe, "--serve", *args]` | [`server.py` L827](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L827) |
| Host/port | `--host` default `127.0.0.1`; `--port` default `8095`; config `host`/`port` also accepted. Non-loopback bind requires a configured API key | [`server.py` L8620-L8634](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L8620-L8634), [`TERMINAL.md` L231](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/TERMINAL.md#L231) |
| Auth | `--api-key` defaults to `$STRATA_API_KEY`; `Authorization: Bearer` or `x-api-key`; comma-separated multiple keys; `--no-api-key` warns. Telemetry has a separate optional `STRATA_TELEMETRY_KEY` | [`server.py` L8661-L8666](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L8661-L8666), [`TERMINAL.md` L247](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/TERMINAL.md#L247) |
| Model alias | `model_name` is the public id. Setup derives it from the family and build, not necessarily the public id; set `model_name` to **`inkling-2-mini`** or add that name to `aliases`. `check_model` treats `inkling-2-mini*` as a Strata id and rejects a non-matching one | [`server.py` L4380-L4413](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L4380-L4413), [`setup_config.py` L433-L434](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/setup_config.py#L433-L434) |
| Context reporting | `READY <ctx>` becomes `max_context`; `/v1/models` reports it as `max_model_len`, `context_length`, `max_context_length`, `meta.n_ctx`; `/props` puts it in `default_generation_settings.n_ctx`; `/slots` uses it for every slot. With `--max-context 262144` the wrapper reports **262144**, not 1,048,576 | [`server.py` L858-L864](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L858-L864), [L7270-L7300](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7270-L7300), [L7572-L7600](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7572-L7600) |
| Slots shape | `/props.total_slots` = `engine.batch` = `INFO batch_slots` = actual P; `/slots` returns one entry per slot with `n_ctx`, `is_processing`, `n_prompt_tokens` | [`server.py` L7298-L7315](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L7298-L7315), [L2516-L2528](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L2516-L2528) |
| Tool calling | `inkling_dialect.py` streams native `<|message_model|><|content_thinking|>/<|content_text|>/<|content_invoke_tool_json|>` channels into `<think>`, text, and `<tool_call>{"name":…,"arguments":…}</tool_call>`; downstream OpenAI/Anthropic/Responses/MCP paths reuse it | [`inkling_dialect.py` L1-L20](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/inkling_dialect.py#L1-L20) |
| Caches / mixed requests | Per-slot `cached_prefix` and `prompt_ckpt_prefix`; `slot_read=1` lets the next turn be read in its own slot; `BGEN`/`GENERATE` continuous batching. No cross-slot prefix sharing or dedup | [`ink_serve.h` L417-L419, L583-L615](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L417-L615), [`server.py` L1934-L1952](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py#L1934-L1952) |
| Dependencies | HTTP server is Python stdlib (no FastAPI/uvicorn). The terminal bundle ships CPython 3.12.15 and pinned packages including `jinja2`, `regex`, `numpy`, `Pillow`, `psutil`, `requests`, `pyyaml`, `tqdm`; `requirements.txt` and `BUNDLE.json` are in the control tar | `strata-control-0.1.66-linux-x86_64.tar.gz`, `requirements.txt`, `BUNDLE.json` (artifact inspection) |

The top-level wrapper docstring still describes "one sequence at a time behind a FIFO"; the `--parallel`/`BGEN` code and `INFO batch_slots` are the current slot contract.

## DSpark / Beam at 262,144

| Gate | Source fact | Citation |
| --- | --- | --- |
| Extended serve loop | DSpark fast path runs only when `use_dspark && n_active == 1 && …`; with two or more active slots it is skipped | [`ink_serve.h` L762-L768](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L762-L768) |
| Greedy Beam | Requires `rq.s.greedy() && !rq.s.penalties()` and `cur_pos + 12 < eff_max_ctx`; otherwise the block-8 rejection path is used | [`ink_serve.h` L768-L780](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h#L768-L780) |
| Fused tree: all experts on GPU | `for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;` — CPU/SSD experts disable the fused greedy tree (other DSpark paths have fallbacks) | [`ink_hip_backend.hip.cpp` L1799-L1805](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1799-L1805) |
| Near context end | `anchor_pos + kTreeMaxM >= sl.max_ctx` returns 0, so drafting stops near the per-slot limit | [`ink_hip_backend.hip.cpp` L1795-L1800](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp#L1795-L1800) |
| Memory at 262,144 | Planner: `0.11 GB + 262,144 × 4,096 B = 1.184 GB`; actual per-slot DSpark buffers can be higher. At 1M: 4.405 GB | [`inkling_fit.py` L102-L105](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py#L102-L105) |

For the requested one-long/three-short shape, DSpark is **not active while all four slots are busy**; it can engage only when the long worker is the sole active request. Enabling it for that case adds ~1.18 GB at 262,144 on top of the no-DSpark arithmetic, which crosses the 3 GiB reserve in the table above. The fused tree also requires all layers' experts GPU-resident, so a hybrid/CPU-expert placement cannot use that Beam path.

## llama.cpp `--kv-unified` in the actual fork

Source: exact Unsloth `b12588-mix-c0c3de8` archive, SHA-256 `92ee8439f9ae51a40f15c168ac64e1d657bf8b08d301c96f8fb2d58625573607`: <https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz>. Path/line references are to that archive.

| Fact | Source |
| --- | --- |
| Flag/help | `-kvu, --kv-unified` / `-no-kvu, --no-kv-unified`: "use single unified KV buffer shared across all sequences (default: enabled if number of slots is auto)". Default field is `false` | `common/arg.cpp:1708-1714`; `common/common.h:617` |
| Per-slot cap | `--kv-unified-per-slot N` sets a cap; without `-c`, the pool is sized `n_parallel × N` | `common/arg.cpp:1633-1639`; `tools/server/server-context.cpp:5014-5033` |
| Context arithmetic | `cparams.n_ctx_seq = cparams.n_ctx` when unified; otherwise `n_ctx / n_seq_max` (padded 256), and `n_ctx` is rounded down to `n_ctx_seq × n_seq_max` | `src/llama-context.cpp:437-451` |
| Slot reporting | Server logs `n_slots`, `n_ctx_slot`, `kv_unified`; `slot.n_ctx = n_ctx_slot()`; with unified, `n_ctx_slot` is the whole pool, not a divided share | `tools/server/server-context.cpp:1511-1512`, `:5014-5033` |
| Same total cells | `n_stream = unified ? 1 : n_seq_max`; each stream has `kv_size` cells; K/V tensors are `[n_embd, kv_size, n_stream]`. Non-unified passes `kv_size = n_ctx_seq = n_ctx / n_seq_max`; total cells = `n_ctx` either way. **Unified adds no VRAM** | `src/llama-kv-cache.cpp:85,142-144,233-244`; `src/llama-model.cpp:3504,3543` |
| Hybrid/SWA support | `kv_unified` is passed into `llama_memory_hybrid_iswa` → `llama_kv_cache_iswa`; no rejection of the flag for Inkling was found. SWA cache size becomes `PAD256(min(size_base, n_swa × n_seq_max + n_ubatch))`, i.e. pooled across sequences | `src/llama-memory-hybrid-iswa.cpp:34-52`; `src/llama-kv-cache-iswa.cpp:73`; `src/models/inkling2.cpp:294-301` |
| Hybrid split | Unified changes ubatch splitting (`split_equal(..., !unified, ...)`) and requires the recurrent tail to stay in one ubatch | `src/llama-memory-hybrid.cpp:82-90`; `src/llama-memory-hybrid-iswa.cpp:81-89` |
| Idle slots | With unified, `cache_idle_slots` (default on, needs `cache-ram`) saves idle slots to the RAM prompt cache and **clears them** when a new task starts; without unified it only publishes a copy and leaves KV in VRAM | `tools/server/server-context.cpp:1698-1708`, `:1852-1866`, `:3047-3050`; `common/common.h:676-681` |
| Borrowing | Unified lets one sequence use up to the whole `n_ctx` if other sequences are idle; non-unified caps each sequence at `n_ctx / n_seq_max`. The total cell pool is unchanged | `src/llama-context.cpp:437-451`; `src/llama-kv-cache.cpp:85,142-144` |

For this looped hybrid model, unified still has per-sequence **ShortConv/recurrent state** (`recurrent_rs_size = max(1, n_seq_max)`) and the SWA window remains 1,024 per sequence; unified shares the global cell pool and makes the SWA cache pooled, but it does not merge the 48 visits or dedup prefixes. It also leaves the 1M pool allocated upfront: the shorts do not release VRAM in llama.cpp's non-paged cache.

**Why the current deployment passes `--no-kv-unified`:** with `--ctx-size 1048576 --parallel 4`, non-unified gives exactly `262144` per slot. Unified would make every slot report and potentially consume the whole 1,048,576 pool, removing the four fixed 256K reservations. With `cache-ram` enabled, unified also lets `cache_idle_slots` clear idle slots on a new task; the production command passes `--cache-ram 0`, so that specific effect is off there. The current command is a deliberate fixed-partition baseline, not evidence that unified is unsupported. The literal production flags are in [`scripts/serve-inkling.sh` L70-L82](../scripts/serve-inkling.sh#L70-L82): `--ctx-size 1048576 --parallel 4 --fit off --no-kv-unified --no-context-shift --n-gpu-layers all --load-mode none --cache-type-k q4_0 --cache-type-v q4_0 --ubatch-size 1 --cache-ram 0 --ctx-checkpoints 1 --alias inkling-2-mini`.

## Pooling vs prefix dedup, and what pooling does not add

- **Pooling (what Strata does):** one physical page pool per visit, with different logical pages mapped from different slots. It shares *capacity*, so a long slot's pages and a short slot's pages coexist without each slot preallocating `max_ctx`. It does not share *content*; two slots with the same 8K system prompt still store their own K/V.
- **Prefix dedup (not what Strata does here):** one copy of a repeated prefix, referenced by multiple sequences. Strata's only prefix reuse is within a slot: `cached_prefix` tracks tokens resident in that slot, and `prompt_ckpt_prefix` stores a prompt-end checkpoint for the next turn. Both are per-slot; there is no cross-slot prefix table.
- **VRAM:** pooling adds no usable capacity. It changes *commitment*: untouched virtual capacity is not allocated. The resident bytes are still `touched pages × page size` plus page tables and scales. At 256K FP8, 8 global visits × 4 slots × 4,096 pages × 4 B = 512 KiB of global page tables (plus SWA tables), and 8 × 262,144 × 8 B = 16.8 MB of K/V FP8 scales. At 1M, 2 MiB and 67 MB respectively. These are small but not zero.
- **Prefix dedup would not make 1M fit** either: it only helps when prefixes are actually identical, and it still requires the unique suffix pages. It is not a substitute for capacity.

## Exact candidate configuration (not runtime-validated)

The following is the source-spelled configuration implied by the facts above. It is **not** a tested deployment, and the memory arithmetic says it is tight.

```sh
strata-inkling --serve \
  --native /path/Inkling-2-Mini-SQ-10.strata \
  --max-context 262144 --parallel 4 \
  --kv fp8 --draft off \
  --vram-experts-gb 8.6 --ram-experts-gb 0 \
  --cpu-threads 6 --gpu 0
```

- `--max-context` is **per slot**; do not pass `1048576` unless the intent is 1M per slot (which does not fit).
- `--parallel 4` gives four slots; all four have the same 262,144 logical cap. There is no per-slot smaller cap.
- `--kv fp8` is explicit; `auto` may also pick FP8 after load, but explicit avoids ambiguity. `k8v8`/`k8v4` are not lower-memory on released HIP.
- `--draft off` avoids the 1.184 GB DSpark charge while four slots are active. `--draft dspark` only engages when one slot is active and all experts are GPU-resident.
- `--vram-experts-gb 8.6` is a **GiB budget** (the backend multiplies by 2^30); the 8.60 **GB** catalog body fits inside it. The no-DSpark 256K + 3×8K case is ~17.97 GB using the 8.60 GB body size; with a 3 GiB reserve the usable budget is ~18.25 GB, so the margin is ~0.28 GB before scales and prefill scratch. Lowering the expert cache buys KV headroom at the cost of CPU expert misses (slower decode); that trade is unmeasured here.
- `--vram-reserve-mib` is **not** a HIP KV cap (see above); do not rely on it to stop spill.
- `--kv-offload` is **not** a HIP control; it has no effect on this backend.

Matching wrapper config (start from `setup_config.py`'s output and edit the model name):

```json
{
  "exe": "/opt/strata-inkling/strata-inkling",
  "args": ["--native", "/models/Inkling-2-Mini-SQ-10.strata",
           "--max-context", "262144", "--parallel", "4",
           "--kv", "fp8", "--draft", "off",
           "--vram-experts-gb", "8.6", "--ram-experts-gb", "0",
           "--cpu-threads", "6", "--gpu", "0"],
  "cwd": "/opt/strata-inkling",
  "tokenizer": "/models/tokenizer",
  "model_name": "inkling-2-mini",
  "arch": "inkling2_loop",
  "backend": "hip",
  "parallel": 4,
  "lib_dirs": ["/opt/strata-inkling"],
  "host": "127.0.0.1",
  "port": 8095
}
```

Launch with `python -m serve.server --engine strata --config <file> --host 127.0.0.1 --port 8095` and put the key in `STRATA_API_KEY` (not on the command line). The wrapper adds `--serve`; the JSON `args` must not contain it. `model_name` must be exactly `inkling-2-mini` (or an alias), otherwise setup's derived name (not necessarily the public id) becomes the model id and a request for `inkling-2-mini` is rejected by `check_model`.

## Packaging: what the release tars contain

Both assets were downloaded and listed statically; no binary was executed.

| Asset | Contents relevant to serving | Implication |
| --- | --- | --- |
| `strata-inkling-0.1.66-linux-x86_64-hip-rx7900.tar.gz` (96,248,735 B; SHA-256 `4def626b047c4da3d1a2e4973ddd0881e984335e8f068fad60ee0da678942cbd`) | **25 entries**: `strata-inkling` ELF (14,159,264 B), `BUILD.json`, `engine-component.json`, `SYSTEM-LIBS.txt`, 18 ROCm/LLVM shared libraries (`libamdhip64.so.7`, `libLLVM.so.23.0git`, `libclang-cpp.so.23.0git`, …), licenses. **No Python and no `serve/`** | This is the native engine component only. It supplies the `--serve` binary and its libs |
| `strata-control-0.1.66-linux-x86_64.tar.gz` (94,663,788 B; SHA-256 `5bd662d293ab4dc8b71156daafbb42995bddbb765dbeac48c5fd74165dfb2d0d`) | **6,975 entries**: `serve/` (294 files, including `server.py`, `inkling_dialect.py`, `runconfig.py`), private CPython 3.12.15 under `python/`, pinned runtime packages, `bin/strata` launcher, `BUNDLE.json`, `requirements.txt`, docs, data | This is the Python terminal/HTTP wrapper. It does **not** contain `strata-inkling` |

So the official packaging is **two components**, not one tar: native HIP engine + Python terminal. The engine tar alone cannot serve OpenAI HTTP; the control tar alone cannot run Inkling. The installed host's mounts were not inspected (scope/outside-path restriction), so whether the deployment already has both trees mounted is unknown. `BUILD.json` in the engine tar says `"source": "f-0220-rc 2e87c08db18a"`, matching the repo's recorded installed build source; the release tag source is `a34979f` and the compare shows only the three compute/build files differ.

## What remains unknown

- **No native 256K or 1M run.** No prefill/decode time, peak VRAM, spill line, or quality result at either context. The 4×32K and 4×64K screens are the only native anchors; the 64K trial stopped at 420 s without a result.
- **Actual 256K prefill scratch.** The fit arithmetic does not include attention/biases/workspace at 262,144. The backend caps `max_prefill_chunk` when post-load free is tight (256 or 512 tokens), but the resulting scratch/peak at 256K is unmeasured. The measured 4×32K peak suggests the arithmetic is close; it does not prove 256K.
- **Which branch the long worker actually runs.** `--vram-experts-gb 8.6` is a request; the actual resident expert set and misses depend on routing and on whether the full SQ-10 body fits with KV. A 0.28 GB arithmetic margin is smaller than the measurement/rounding uncertainty.
- **Whether the shared GPU and Jellyfin coexistence leave 18.25 GB VRAM usable.** The 3 GiB reserve is a planning assumption; HIP does not enforce it. Separately, a pinned host spill would have to fit the 17 GiB container RAM cap.
- **Whether `--kv fp8` quality is acceptable at 256K.** The engine supports FP8_E4M3 only; no 256K retrieval/tool/coding qualification exists. The 256K KV quality is a separate gate from capacity.
- **DSpark at 256K** is unmeasured; the 1.184 GB figure is a planner formula, and actual per-slot drafter buffers may be higher. The all-GPU gate means any CPU/SSD expert placement disables it.
- **Pool-byte observability.** There is no `STATS`/HTTP field for free pages, pool bytes, or per-slot page counts; only the spill log line and GPU total memory. A test must infer from VRAM and logs.
- **Whether the Python wrapper's tokenizer path for SQ-10 is the `tokenizer/` directory setup writes.** The artifact layout was not run; the config field is `tokenizer` and the pack has separate `tokenizer.json`/`chat_template.jinja` in the model repo.
- **Whether a Strata image exists** that combines the engine tar and control tar for Coolify. The existing `Dockerfile.inkling` is llama.cpp-only; no Strata recipe was found in this note.

## Sources

**Strata release and source (pinned to `a34979f` unless stated)**

- Latest release API: <https://api.github.com/repos/Niko1221/Strata/releases/latest>
- Release page: <https://github.com/Niko1221/Strata/releases/tag/v0.2.20>
- Annotated tag: <https://api.github.com/repos/Niko1221/Strata/git/tags/4920a3a4be0f3951dc84678b32a37eb12999b54f>
- Installed build source compare: <https://api.github.com/repos/Niko1221/Strata/compare/2e87c08db18aa4577c22fd623d6ba53252719d63...a34979fc94f3d126b9bb8210f4ad311345688b52>
- Engine asset: <https://github.com/Niko1221/Strata/releases/download/v0.2.20/strata-inkling-0.1.66-linux-x86_64-hip-rx7900.tar.gz>
- Control/terminal asset: <https://github.com/Niko1221/Strata/releases/download/v0.2.20/strata-control-0.1.66-linux-x86_64.tar.gz>
- KV page/slot constants: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_batch.h>
- Serve loop and protocol: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_serve.h>
- HIP KV pool: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/hip/ink_hip_backend.hip.cpp>
- Backend options/stats: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_backend.h>
- CLI: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/src/inkling2/ink_main.cpp>
- Fit/catalog constants: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/inkling_fit.py>
- Setup config fields: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/strata_control/setup_config.py>
- Python HTTP wrapper: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/server.py>
- Inkling dialect: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/terminal/serve/inkling_dialect.py>
- Terminal docs: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/docs/TERMINAL.md>
- HIP mapped allocation: <https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/hip_uma_guard.hpp>

**llama.cpp fork (`b12588-mix-c0c3de8`)**

- Exact source archive: <https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz> (SHA-256 `92ee8439f9ae51a40f15c168ac64e1d657bf8b08d301c96f8fb2d58625573607`)
- Release: <https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8>
- Cited paths: `common/arg.cpp:1633-1639,1708-1714`; `common/common.h:617,676-681`; `src/llama-context.cpp:437-451`; `src/llama-kv-cache.cpp:85,142-144,233-244`; `src/llama-kv-cache-iswa.cpp:73`; `src/llama-memory-hybrid.cpp:82-90`; `src/llama-memory-hybrid-iswa.cpp:34-52,81-89`; `src/llama-model.cpp:3504,3543`; `src/models/inkling2.cpp:294-301`; `tools/server/server.cpp:129-147`; `tools/server/server-context.cpp:1511-1512,1698-1708,1852-1866,3047-3050,5014-5033`

**Repo records (measured, not re-run here)**

- [Performance screens](inkling-performance.md): native SQ-10 4×32K prefill 347.7 agg tok/s, decode 73.8 agg, peak 14.5567 GiB; 4×64K stopped at 420.33 s, peak 16.55235 GiB; P1 plain 67.9, P1 auto 87.8, P4 129.7 agg.
- [Deployment record](inkling-2-mini-deployment.md): qualified llama.cpp baseline, 4×262144, ~20.873 aggregate tok/s.
- [Current llama.cpp launch flags](../scripts/serve-inkling.sh#L70-L82): `--no-kv-unified`, `--ctx-size 1048576`, `--parallel 4`, `--alias inkling-2-mini`.
