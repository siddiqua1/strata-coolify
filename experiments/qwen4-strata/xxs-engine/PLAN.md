# RX 7900 XT single-worker pilot

## 2026-12-16 08:26 UTC

Target 400 ordinary generated tokens/s from Qwen4-35B-A3B GSQ-RCO Q3_K_XXS. One 131072-token slot including output, greedy low-effort, 256 generated tokens per sample. Same short prompts as the previous trial. Check a near-full prompt separately. No production changes.

- Strata main 51c71e19b53e8628e2c54809a497d2d75525a7c5, Release HIP gfx1100 q4_lite. Shipped Control 0.1.82. Q8_0 PLE, q4_0 KV and MTP depth 3. The [earlier pilot](../gsq-032/PLAN.md) records the model pins. Verified the prepared trunk again.
- Stop on another GPU client, less than 3 GiB available host RAM or over 19.3 GiB total VRAM. The trial container has an 11 GiB RAM cap with swap disabled. Compare six samples per trial using server predicted_per_second. Active clock policy must stay unchanged. Count reasoning. Reject interrupted runs. Short samples alone cannot qualify production.
- Probe packed Q8 projection reads on the 2048-input path. Preserve the reduction order and compare outputs. Keep the generic path by default.

## 2026-12-16 08:59 UTC · Kernel screen

The trunk stays Q3_K_XXS. Dense projections include packed Q8 weights. The two patches are alternatives against the same upstream commit. The fixed-width patch left the inner loop in the generated code. The unrolled patch emits two explicit reads per thread for 2048-wide projections on the packed TSUM path with 1–5 columns. The three-column compiled specialization contains 12 static dot4 instructions versus six inside the generic loop. The reduction order stays the same. This is opt-in and tested only on gfx1100.

Each variant matched its disabled control on all 387072 floats across seeded 2048×4096, 2048×8192 and fallback 2560×6144 matrices with 1–6 columns. The six-column case also exercises fallback. These checks cover synthetic inputs only. The raw timing logs include changing GPU load and clocks. Other clients interrupted the return control for both variants. Discard the timing comparisons. No model speedup or text parity established.

### Reproduction

From the upstream checkout at the pinned commit, set D to this experiment directory. Use a separate build directory. The benchmark patch is a local fixture. Its DUMP path must be writable.

```sh
git apply "$D/unrolled.patch" "$D/packed-bench.patch"
cmake -G Ninja -S engine -B hip-build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++
cmake --build hip-build --target strata q8_gemv_bench -j3
export STRATA_Q8_PACKED=1 STRATA_TSUM=1 ROCR_VISIBLE_DEVICES=0
for n in 0 1 2
do
  STRATA_Q8_FIXED_2048=$((n%2)) DUMP="out$n.bin" hip-build/q8_gemv_bench --cols 1,2,3,4,5,6 --iters 200 || exit 1
  cmp out0.bin "out$n.bin" || exit 1
done
```

The local screen linked the benchmark fixture directly against the candidate kernel object and the build archives. Run the model with the same engine binary across configs xxs-e-base, xxs-e-fixed, xxs-e-back, with both packed Q8 and TSUM explicitly enabled throughout. The historical 137.1 tok/s result used a different build and cannot substitute for these controls. Record draft acceptance, compare per-prompt outputs, then repeat with the 129616-token input and half-window retrieval before considering deployment. Run profiling separately from timed requests.

## 2026-12-16 09:01 UTC · Status

The last model queue timed out at the idle gate before startup. No trial server remains. Removed the temporary prepared trunk, dense and draft packs and PLE copy. Retained the compiled build and original model downloads. No production or power changes. The saved benchmark fixture includes extra output error handling and event cleanup, compiled after the parity run. The eight selected CTests and the 711-test integration repository suite passed. No cross-backend validation or upstream review. No selected winner.

## 2026-12-16 09:34 UTC · First model trial

Re-staged the same Q3_K_XXS and PLE files, verified the trunk SHA-256, and ran the patched 0.1.82 HIP engine. Matched six greedy 256-token completions including reasoning byte for byte using canonical sorted message JSON. Control median 141.4 tok/s, unrolled 139.0 tok/s. The unrolled kernel missed the first control and cannot win this comparison. Both peaked at 16.059 GiB total VRAM. The first return control stopped before serving due to a competing GPU process. No lossless claim outside the six tested prompts.

## 2026-12-16 09:40 UTC · Repeat control

The idle gate expired once. Restaged the identical trunk on the other partition of the same NVMe SSD to free home space before the retry. The delayed return control measured 132.55 tok/s. The sorted message digest matches across all three runs. The candidate sits inside control spread. Reject for speed. The separate draft-only subset loaded 40525 tokens (54.4 MiB) but the watchdog interrupted after four responses. Discard that timing. The system stayed on its existing powersave CPU governor and auto GPU policy.

## 2026-12-16 09:42 UTC · Follow-up

The profiler stopped during startup on a competing GPU client. The 129616-token trial hit the idle timeout before launch. No near-full speed or retrieval claim. Trial containers removed. The active goal retains staged weights for another quiet window. The trunk and PLE are under /var/tmp/gsq-213, served via the read-only /table mount. No power or production changes.

## 2026-12-16 09:50 UTC · Full-context prefill and routing pilot

The 129616-token request reached 60765 input tokens in 34.295 seconds (1771.8 tok/s partial prefill, zero generated tokens). Another GPU client appeared, so the guard cancelled and drained the request. No retrieval score or near-full decode measurement. At this rate allow at least 90 seconds for startup and prefill alone, plus time for retrieval and all six generation requests.

The [routing patch](route-plan.patch) makes Strata's existing wave32 expert selection and scheduling kernels available on gfx1100 when all experts are resident. It leaves the R9700 physical sorting mode specific to that card. This experiment targets the 40 per-layer routing stages in each verification window. The patch is independent of the Q8 experiment. The local build contains both patches with STRATA_Q8_FIXED_2048 unset throughout. This comparison only toggles STRATA_GFX1100_ROUTE_PLAN. No new default.

To reproduce, apply route-plan.patch to the pinned checkout, configure HIP as above and build strata and bf16_gemv_parity. Run the following on the idle card and require the wide64 route_and_plan_256x8 test to run with zero differences. This test covers widths 1–9, 15, 16, 17, 24, 32, 33, 48, 63 and 64 with random, concentrated and spread assignments. It checks exact IDs, weights within 1e-5 against reference, bit-identical weights versus the one-token fused path, equivalent expert worklists and missing-slot handling. It does not establish end-to-end equivalence.

```sh
cmake --build hip-build --target strata bf16_gemv_parity -j1
ROCR_VISIBLE_DEVICES=0 STRATA_GFX1100_ROUTE_PLAN=1 hip-build/bf16_gemv_parity --selftest
```

The gfx1100 release build succeeded. The eight targeted CTests passed and the local serving repo passed 711 tests. Use configs xxs-e-rtbase, xxs-e-route and xxs-e-rtback for the A/B/A test only if the GPU parity gate passes.

## 2026-12-16 09:55 UTC · Waiting for shared GPU availability

The fourth routing parity queue expired at the idle gate. Two foreign GPU clients remained and available host memory was about 3 GiB. No new GPU result. Removed only this trial's temporary staged trunk, PLE, dense and draft packs and container-only symlink. Original HDD downloads and builds retained. Resume by running the routing parity test first. Restage for the model tests after reserving enough free NVMe space and waiting for at least 12 GB of available host memory. Run the routing controls and near-full checks without competing GPU clients. No production change.

## 2026-12-16 16:41 UTC · Accuracy and memory

The combined bf16_gemv_parity --selftest aborted in the DSM GEMV tests before reaching routing. Its reference resident_plan also refuses more than 256 entries on HIP (33 × 8 already exceeds this). The [isolated test](route-isolated.sh) extracts the actual route checks from this patched revision and compares weights byte for byte instead of using an epsilon. With upstream and hip-build as sibling directories, run it from their parent after applying the routing patch and building bf16_gemv_parity. Widths 1–9, 15, 16, 17, 24, 32 passed with zero differences across all three assignment patterns, including a missing-slot check at width 16. No coverage above 32 or claim that the combined suite passed.

The [Q4 KV patch](kv-fold.patch) changes only attention calculation order within a thread when STRATA_ATTN_LANECELL=1 and STRATA_Q4_KV_FOLD=1 on HIP. It pairs dot products 16 positions apart before the remaining butterfly stages, preserving the reduction tree. It keeps all existing cached bits and selected cells. No further quantization or eviction. Compiler metadata shows 106 vector registers versus 103 for stock, zero spills for both. No register reduction demonstrated.

The KV harness wrote the resident outputs from 311 direct and 310 graph-mode attention checks and compared them to the streamed pool and ring traversal in each run. Both configurations passed. Cross-run cmp matched 34488320 bytes, SHA-256 8778a281d200328b922a2f3c00c28409a135e681e9d7a7d6e588d7eb6364e1e2. These checks concern seeded 40000-cell synthetic inputs and exclude timing. The [timing fixture](kv-measure.patch) adds HIP events around 80 calls at width 3 after 16000 cells. Apply it to the pinned tree, build kv_window_parity, redirect stdout to a binary file, and compare it across both settings. Timing and test results go to stderr.

## 2026-12-16 16:57 UTC · Fixed-input attention timing

Timed the [fixed-input fixture](kv-fixed-test.patch) in place of the streaming test fixture, using the same HIP build. The test supplies three queries with all 2051 selected cells, resident seeded Q4 blocks and a reversed page table. The same selected keys and values are reused across calls. This isolates the attention kernel from prompt processing and selection. Compare stdout across runs and take the median of nine event timings on stderr, each covering 100 calls after 200 warmups. Lower is better. Other GPU clients were checked before and after each process. No model throughput is inferred from this screen.

- Lane-cell baseline, fold, baseline gave 40.45471, 40.81588, 40.45983 microseconds per call. Reject fold. Individual timings drifted with clocks.
- Lane-cell baseline, warp scoring, baseline gave 40.63465, 56.89520, 40.92901 microseconds. Keep lane-cell scoring.
- All six output buffers matched exactly. The SHA-256 is in the ledger. The longer streaming timing queue expired twice, and no timing from that fixture is used.

Set STRATA_ATTN_LANECELL=1 throughout the first triplet and toggle STRATA_Q4_KV_FOLD=0,1,0. For the second triplet set STRATA_Q4_KV_FOLD=0 throughout and toggle STRATA_ATTN_LANECELL=1,0,1. Both fixtures are local test patches, separate from the engine patch. The folded engine passed eight selected CTests and the serving repository passed 711 unit tests.

## 2026-12-16 17:02 UTC · Single-worker full-model screens

The executable contains unrolled.patch, route-plan.patch and kv-fold.patch on top of the pinned revision. Unrolling and folding stayed off. Explicit TSUM and lane-cell scoring were constant. Identical weights, full expert residency, Q4_0 KV, context capacity 131072 and MTP depth 3. Measured six greedy Rust-list prompts per launch including the first request. Each returned 256 tokens including reasoning. All six messages including reasoning matched by digest across all successful short runs and the earlier controls. Logged GPU memory is total card use sampled about every 400 ms. No change to clock policy. Interrupted runs excluded.

| Run | Packed Q8 | Fused routing | Median decode tok/s | Peak GiB | Median prompt tok/s |
| --- | --- | --- | ---: | ---: | ---: |
| zlean | off | off | 147.65 | 14.670 | 274.30 |
| zb | on | off | 142.20 | 16.058 | 283.85 |
| zlean3 | off | off | 148.20 | 14.669 | 272.55 |
| zc | on | off | 139.80 | 16.057 | 260.45 |
| zroute | on | on | 146.10 | 16.058 | 271.30 |
| zd | on | off | 141.00 | 16.058 | 244.45 |

The zlean2 launch stopped before serving. The repeated low-memory run zlean3 beat both adjacent completed controls on decode. The engine reported 5642 MiB free after load instead of 4222 MiB, a 1420 MiB difference. Packed copies account for 1275 MiB explicitly. The rest of the difference is unattributed. Short prompt rates are noisy and zlean3 missed zb by 4 percent on this secondary metric. The routing screen beat both neighboring controls on decode and short prefill. Neither change is qualified for deployment.

The separate [instrumented run](profile.log) showed medians of 2.01 emitted tokens per window, 16.05 ms/window, 13.44 ms verification and 2.345 ms drafting. This is a profiled build with timing overhead. At the same acceptance the 400 tok/s budget is 5.025 ms/window. Verification alone exceeds this budget. A smaller draft head can attack only part of the gap.
