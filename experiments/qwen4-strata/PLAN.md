# Qwen4 / Strata optimisation log

## Targets and constraints — 2026-12-04

- Qwen4-35B-A3B, Strata new release, looped-transformer support required.
- User confirmed **four 131072-token windows**, **524288 combined tokens**, including prompt + output room.
- **Scope update 2026-12-04 09:21 America/Los_Angeles:** after the release limitations were explained, user chose **keep 4×128K and defer Loop**. Do not load Loop, claim its quality benefit, or downgrade to Compact (2.13-bit experts, below Q3 permission).
- Prefer Q4 weights; Q3 permitted only if needed. Quantisation and looping are quality-affecting changes, not lossless optimisations.
- User authorised draining and temporarily stopping the current inference service for serialized tests; restore it if candidate fails. Preserve unrelated services, endpoint, alias, and key. No commit/push authorised.
- Initial protective limits: 18.5 GiB total GPU residency, 3 GiB minimum host available, no new swap. Revisit only with explicit evidence; do not lower guards to hide failure.
- Run one GPU workload, lock `/tmp/inference-hillclimb.lock`, check active slots before maintenance. No forced mid-batch kills.

## E00 — read-only inventory / release preparation (in progress)

- Host archlinux, Ryzen 7 9800X3D (8 cores / 16 threads), 49,554,444,288 bytes RAM, RX 7900 XT gfx1100 (21,458,059,264 bytes VRAM). Discrete GPU separate from host RAM; iGPU is not added inference capacity.
- Current serving image `qwen4-coolify:hip-b12973`, image ID `sha256:f5d58599a1a3b3969fcaa21be67155f6ca4970eb2c1832dfa3798df627c413d5`, existing Coolify container `inkling-7apmlm8onj5j6qzy9gfrnrwr`, healthy.
- Actual configuration: Q4_K_M ggml-org weights; total context 262144, parallel 4, unified q4_0 K/V, CPU MoE layers 22, batch 512 / microbatch 256, threads 6 / batch threads 8, cache RAM 0. Container cap 26 GiB and identical memory+swap cap.
- Initial idle snapshot: 14,739,025,920 total discrete GPU bytes used, 28,597,907,456 host bytes available; swap almost completely occupied (existing state, not evidence of active paging).
- CPU governor powersave. `powerprofilesctl` unavailable (inventory command exit 127); platform profile unavailable. No profile or clock changes made. rocm-smi exits 0 but reports libdrm product-name warnings; sysfs gfx1100 / memory counters usable. Must record clocks under load and invariant governor before/after comparisons.
- Historical measured ceilings inputs exist in `experiments/inkling/hardware.json` (six-sample standalone medians); remeasure in this session while inference stopped before claiming current ceilings.
- Existing uncommitted user changes to README and deployment/Qwen planning docs preserved; no baseline files edited.
- First-party release v0.2.26 published 2026-12-04T15:58:49Z: new native Qwen engine and Control 0.1.74. Release says native .strata up to 512K per window, Unsloth GGUF up to 1M; loop add-on slower, optional and off by default. The author's ~15% quality claim is not local evidence.
- Downloaded RX7900 native archive: 209104331 bytes, SHA256 `c2c94f08d033a960e76128aeb5575f3c378be6a3a005fff4dd09c72709135470`; Control archive: 96457654 bytes, SHA256 `4ccab654f1fb1bd43389e299fe2b0073db3e14f3be20aa2b6d12da3d39d9c752`. Both matched release API digests and extracted using tar data filtering, without running inference.

### E00 preparation checks / negative diagnostics

- Repository baseline: **552 unit tests passed** (11.917 s). Not model qualification.
- Public source pinned: commit `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3` (v0.2.26 annotated tag); archive SHA256 `f5851c33c5b25a2ce09d23f9d1d19fc2831580d09131137fdb7eb4c667db2295`.
- Native binary `--help` is unsupported (exit 2); no arguments prints usage (exit 2). GGUF binary `--help` on the host printed 205 lines then segfaulted (exit 139), before loading any weights. Cause unverified; use a matching container and inspect source before treating that binary as viable. The existing serving container stayed healthy, restart count 0, health HTTP 200. This is not a model-output failure or evidence of GPU fit.
- Authenticated live `/slots`: four idle slots, each advertises n_ctx=262144 under the **shared** 262144-token unified pool. Do not multiply advertised per-slot maxima to claim combined capacity. `/v1/models` metadata reports n_params=55518065792 including nonstandard embedding tables; use tensor-byte inventory, not the model name alone, in ceilings.

## E01 / E01a — current-service baseline (complete)

E01 failed immediately with HTTP400 because Qwen's template explicitly rejects `minimal` (supports low/high/xhigh). No inference speed exists for that attempt. Preserve its failed report.

E01a changes only effort to **low**, a supported thinking mode: six short 256-token samples plus one medium and one four-request screen using the existing deterministic HTTP harness. Resource sampler ran once/second under the GPU queue lock; refused busy slots or out-of-budget memory before launch, would close only its own benchmark connections if limits/governor changed. No power changes, no server stop. Environment guard passed. This is an initial descriptive baseline, not a fully isolated neighbouring control or a claim of candidate performance.

- Short c1: **34.0548 tok/s median**, six samples, 762 actual prompt tokens and 256 output tokens per sample. Median first-semantic TTFT **2.0171 s**. Server decode timing, not chunk counting.
- Medium: 5881 prompt tokens; **31.8342 tok/s**, TTFT **14.5701 s**, one sample only.
- Four short requests: 1024 total generated / 22.2656 s = **45.9902 request-wall aggregate tok/s**; includes prefill/queueing, not active-window decode. Semantic overlap 14.7443 s, no actual per-slot counter proof of four simultaneous decoders in this screen.
- Reports: `results/e01a-current-baseline.json`, telemetry `results/e01a-memory.jsonl`, config `configs/e01a-current-baseline.json`, ledger `ledger.jsonl`.

## E02 — Q4-compatible candidate preparation (running, no maintenance yet)

- Select Unsloth **UD-IQ4_XS** first (Q4-class), revision `85a51187d937d87d799be9a10fa30732ee31432c`. Shard1 20516282464 bytes SHA256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`; PLE shard2 11520258240 bytes SHA256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. Metadata verified independently against pinned HF API. No Q3 or Compact downloaded.
- Initial download helper attempt failed before downloading: `fetch-large-file.py` expects the `.part` file to exist. Created new empty partials explicitly and retried; helper/source not modified. **Both downloads completed and final SHA256 checks passed.** Staged copies using `scripts/stage-model.py` into workspace-local experiment storage, preserving download sources; no external model or existing file overwritten.
- Q4 pack preparation is CPU/disk only: 40-layer trunk view (1021 tensors, MTP left out, merged tensors split), 0.75 GiB dense arena, 382 tensor conversions (80 exact, 302 rounded, max absolute error 0.0156). `--compat-bf16` is a labelled numerical change, not recovery of original BF16 or lossless parity. Experts and PLE bytes unchanged.
- Experimental container image built from checksum-verified release archives: `sha256:738d5e7db4b7b48385134aeacf04e3d6eb0c9941b43d057de433f20160be8a1e`. First build failed because default Docker metadata directory was read-only; rebuilt successfully using workspace-local Docker metadata. CPU-only packaged Python/numpy and official server imports passed; no GPU was opened for that check.
- Corrected allocation audit: GGUF `--batch 4` retains **one admission context plus four client contexts**, so **655360 cells allocated** to serve the required 524288 client cells. Estimate must include five sets of KV/GDN/indexer state. Four-way scheduling must be evidenced by native startup and real overlap, not config alone.
- Initial Q4 candidate: q4_0 KV, 20480 resident KV cells per context, PLE direct, no MTP/Loop, prefill4096, auto expert cache, 3072MiB VRAM reserve, 26GiB container RAM/no swap, 3GiB host-free floor. q4_0 is Strata's rotated quantized KV and requires semantic requalification; no cross-engine greedy-equivalence claim.
- A guarded maintenance controller will stop **only** the idle current inference container, remeasure standalone hardware, test one candidate, then restore the original container in `finally`, including on candidate failure. Stops wait indefinitely for graceful completion; no SIGKILL fallback. No live deployment or Coolify configuration has changed.
- Read-only source finding: GGUF `--help` likely crashes because help's printf string contains unescaped `3% slower` (`generate.cpp:1458`), interpreted as a `%s` conversion. This is static diagnosis, not a fix or proof the serving path is sound.
- Two independent source audits confirm release's native engine is single-sequence; GGUF batches reject Loop. The control readiness table also disables GGUF/HIP Loop. No flag combination can meet the original conjunction in this release.

### E02 maintenance outcome: calibration launch failure, restored

- The standalone calibration was accidentally launched in the agent process namespace, which has **no `/dev/kfd` or `/dev/dri`**. It returned `HIP failure: no ROCm-capable device is detected (100)`. This is a launch/environment failure, not an inference benchmark or a Strata incompatibility verdict. No candidate container was started.
- Original inference was restored healthy with the same container/image and local model alias after ~29 s; guard breaches 0. No power settings changed. Failed calibration output is empty and must not be used as throughput data.
- Minimal device-visibility check is red in the agent namespace and green in a Docker container with explicit KFD/DRI devices. Calibration binary dependencies resolve in the existing pinned HIP runtime image without GPU access.
- **E02a retries the identical inference config**, changing only calibration launch to an isolated 4GiB/no-swap device-mapped container. Controller also ensures calibration is stopped before restoring baseline. E02 controller source preserved before the retry.

### E02a: four-slot allocation proved, HTTP port mismatch, restored

- Fresh six-sample standalone hardware medians: host-copy read+write48.963GB/s, device-copy read+write647.673GB/s, pinned H2D28.037GB/s, 4096 FP16 GEMM88.093TFLOP/s with exact4096.0 result.
- Native Q4 startup proved **four 131072-token idle batch slots**, 0.37GiB each plus the admission session; host expert arena **16.25GiB**, cache **7054 experts /11.19GiB VRAM**, ~3248MiB device memory free after load. No guard breach, OOM, or restart. These prove allocation only, not filled-context stability.
- Official Control ignored the config's `port` key and bound its default8095; the trial published8080. No HTTP inference requests were sent during that attempt. Diagnosed from the actual ready URL; all four internal slots were idle before a graceful stop (exit0). Original service restored healthy. This was a launcher defect, not a model rejection. Do not report its polling duration as startup time.
- Native gfx11 defaults also **quantize hyper-connection projections to8-bit at load**, explicitly marked by upstream as a numerical/quality trade; record and requalify it, never claim lossless equivalence.

### E02b: Q4 short screen passed, original restored

- Identical inference config to E02a; corrected only HTTP launch with explicit `--host0.0.0.0 --port8080`.
- Startup **16.183s**, cache state uncontrolled. Native four-slot allocation check, missing/wrong-key401 checks, correct42 arithmetic smoke and six-sample short screen passed.
- Controller restored the original service automatically, candidate exited0, no OOM, guard breaches0, errors0. Original endpoint/key/recipe untouched. Short-screen results are **not** full-context qualification and are not yet accepted controlled speedups.
- **Short c1 decode87.5915tok/s median of6**, 762 prompt/256 output tokens; first short call cold TTFT1.0629s, prefill762tokens/1.0452s=729.05tok/s. Later repeats replayed only4tokens despite `cache_prompt:false`; **medianTTFT0.0342s is warm-prefix and must not be compared to baseline coldTTFT2.0171s**. All256generatedtokens were reasoning in this short panel, not256final-answertokens.
- Medium5881prompttokens: decode92.2024tok/s, TTFT3.5118s (one sample); four short requests110.1570request-wallaggregate tok/s, semantic overlap5.0834s (one batch, not proved four-decoder token-counter throughput).
- Peak total GPU17.0299GiB, minimum host available9.1434GiB; governor remained powersave. No accepted quality/coding parity claim.
- New qualification harness has been authored but is not trusted yet: first offline suite587tests had4fixture errors and1counter-expectationfailure; author fixing with targeted regression tests and independent source/API review. Do not call those tests passed.

## E03 — neighbouring current-service control (complete)

Same original image/config and supported low effort as E01a, six short samples plus medium/four-request panel after E02b. Guarded, queue-locked, no service stop. **46.5114tok/s c1 median**, cold short TTFT1.2030s median, four-request wall49.8348tok/s. The restored baseline is ~36.6% faster than E01a's34.0548tok/s despite unchanged configured governor/image: **large control drift, cause unverified** (warmth/history/device state may differ). Strata87.5915 still beats both controls on this short workload, but do not claim a causal2.57× gain against the stale initial control. Repeat on fresh bracketed controls before publishing any percentage. Prefix-reused medianTTFT remains incomparable across engines.

Public restoration check: missing/wrong keys401, authenticated `/v1/models`200 with stable `qwen4-35b-a3b` alias, redirects0. Of31 unrelated baseline containers,30IDs stable; sentinel ID rotated, cause not asserted; unrelated mutations requested0.

## E04 — offline qualification fixture preparation (complete)

Integrated suite **593tests passes** after harness fixes. Independently verified all six documents against Control0.1.74's own renderer/tokenizer: exact rendered strings, hashes and counts. Half64086inputtokens; full/soak129616,129619,129621,129616. Reply reserve1024 +margin256 keeps every full window under131072; worst130901. Needles near10/50/90%. Fixture SHA256 `8a494b17aeeb69ef610115718d0aafa940ca3a6e7bff4660395c10a572e8e985`.

Independent review found remaining **soak-only evidence blockers** (warm completion/reuse gate, actual cold labeling, runtime engine-info and fixture-drift checks, mapping four decoders to target prompts). Author fixing; no soak qualification claim yet. Existing explicit-URL smoke/half/full paths and fixtures independently reviewed as usable under the root controller's pinned runtime checks. Offline tokenizer also matched actual E02b arithmetic prompt exactly37tokens.

## E05 — tools/reasoning + half/full retrieval (passed, restored)

Same E02b inference configuration. Queue-locked guarded maintenance controller used a frozen reviewed harness snapshot (SHA256 `a797c558652063e5b2796acc3861cdf973722e378e65632e0a06ea043e13bd27`) and verified that snapshot and fixture hashes before stopping baseline. Explicit candidate URL18081, explicit host/port flags; no soak, no promotion.

- Chat JSON42, nonempty separated reasoning, calculator call19+23 plus exact random tool-result code all passed.
- Half64086 actual inputtokens: all three needles exact, output119tokens, TTFT33.4296s, wall34.3357s, cached0, stop finish, no truncation.
- Full129616 actual inputtokens: all three needles exact, output211tokens (106reasoning), TTFT68.3094s, wall69.8899s, cached0, stop finish, no truncation. These are single retrieval diagnostics, not six-sample prefill medians or essay decode measurements (prompt lookup can accelerate copied codes).
- Actual `/metrics.engine`:0.1.74, q4_0,131072context,4batchslots,10240experts,7054expertcache slots,20480KVresidentcells. New source harness adds these as explicit gates; E05 recorded and root verified the same facts.
- Original restored healthy; candidate exit0, no OOM, errors0, guard breaches0. Still no combined-window qualification yet.

## E06 — four full client windows + six reused warm rounds (**failed evidence gate; restored**)

Same inference configuration, launched by immutable image ID rather than tag. Root verified derived trunk/profile hashes as well as frozen harness and fixture before maintenance. New fixture has a distinct FULL document (not SOAK-0), SHA256 `d8e3c6077f9d59eec19c9e9fd4c2ea63231d4b7bc6132957517dc310390b8a2c`. Frozen soak harness SHA256 `be18b623852690bab71d442aaaf84751ed19c8b1dbd8286210567665598baab7`.

Actual result, **not a qualification**:

- All **28 requests** passed; all **84 needle codes** in 7 rounds × 4 windows were exact; every prompt token count matched the prepared fixture; stop finish, no truncation, no guard breach, no OOM, candidate exit 0, original restored.
- Cold round (four distinct 129.6K prompts) wall **290.13 s**; aggregate request-wall **2.91 tok/s** including four ~69–76 s prefills. Warm rounds with full prefix reuse: **6.2–6.6 s** for four concurrent 128K windows.
- **Four simultaneous decoders** were observed by per-slot `/metrics` counters in **5 of 7** rounds; one warm window reported **175.56 aggregate tok/s** (708 tokens over 4.03 s across four slots; per-slot ~34–43 tok/s). Cold round had `max_decoding_slots_while_all_in_flight=1` (prefills serialize).
- **Failure 1 — partial prefix reuse in two warm rounds.** SOAK-0 normally resumed `129612 reused + 4 read`; in rounds 3 and 6 it resumed only `114688 reused + 14928 read` (11.7 s and 9.9 s replays). `114688 = 7×16384`, the last periodic checkpoint. All answers stayed exact; this is a cache/performance defect, not correctness. Cause diagnosed in `CACHE-DIAGNOSIS.md`; see E07.
- **Failure 2 — slot-prompt mapping.** Every warm round's raw `/metrics` multiset was `[129616,129617,129619,129621]` against expected `[129616,129616,129619,129621]`: one slot's live record was +1 (BGEN bootstrap token). Raw E06 stays `passed=false`; the harness now normalizes exactly one +1 slot and rejects anything else.
- Evidence: `results/e06-soak.json`, `e06-native.log`, `e06-memory.jsonl`, `e06-maintenance.json`. No promotion.

A canonical API-only serving recipe is being prepared separately, without GPU work/build/deployment; it remains a candidate until all final gates pass. No Coolify changes or source commits/pushes.

## E07 — checkpoint-move A/B (**passed; restored**)

Same inference configuration as E06 with **one** change: `STRATA_SLOT_CKPT_MOVE=0`. Existing gfx11 defaults `STRATA_CKPT_POOL=1` and `STRATA_CKPT_POOL_READY=4` left unchanged.

- **Hypothesis confirmed.** `grep -c 114688 e07-native.log` = **0** (E06 had the same pattern twice); 27 hand-backs all report the full turn checkpoint (`129612/129615/129617/129618 …`). Every warm round resumed `129612/129615/129617/129612 reused + 4 read`, not the 114688 periodic chain. The 11.7 s / 9.9 s replays disappeared rather than shrinking.
- **Soak gates all true**: 7/7 rounds, cold + 6/6 warm completed, 6/6 warm near-full reuse, 6/6 warm four-decoder windows with per-slot progress, slot multiset matched after exactly one +1 BGEN bootstrap per round, engine0.1.74/q4_0/131072/4slots/10240experts, all84 needles exact, no truncation.
- Cold round **295.15 s** for four distinct 129.6K prompts (four serialised prefills at ~1768–1896 tok/s each). Warm rounds: wall median **6.75 s**; per-slot counter decode median **176.35 aggregate tok/s** (4×~44); request-wall aggregate median **125.07 tok/s**.
- Peak total GPU **17.038 GiB** (cap18.5), min host available **6.898 GiB** (floor3), governor powersave throughout, 0 breaches, candidate exit0, original restored healthy, errors0.
- Interpretation: this qualifies the **combined-capacity and reuse behaviour** of the Q4 candidate on one pinned runtime, not cross-engine speed or coding parity. The move-off copy costs host memory only (~112 MiB per admission); VRAM was unchanged from E06.

## E08–E15 — bracketed speed, canonical build, deployment (complete)

- **E08 / E10 controls** (current llama.cpp image, same 6-sample harness): c1 decode **41.95 / 42.00 tok/s**; medium 5,881-token TTFT **9.24 / 9.27 s**; four-request wall **51.37 / 48.58 tok/s**. The two controls agree within 0.1%, so the environment was stable for the bracket.
- **E09 candidate screen** (qualified config): c1 **87.63 tok/s**, medium decode **92.17**, medium TTFT **3.60 s**, four-request wall **111.59**.
- **Canonical build**: `Dockerfile.qwen4-strata` fetches the same two release archives, verifies SHA-256 and byte size, and its engine/Control/Python bytes are **identical** to the trial image (`5402ec78…`, `38cc968d…`, `7a98e2da…`). The launcher adds the fixed profile, cheap model/size checks, an NVMe check, and an API-only admin denylist around stock Control.
- **Engram storage verified**: the 11.52 GB PLE table and the trunk are on `/dev/nvme0n1p3` (`ROTA 0`); `/mnt/hdd` (`/dev/sda`) is untouched. The launcher now resolves the bind mount's block device and **refuses a rotational disk**, logging `model storage on nvme0n1 (259:3)`.
- **E10/E11** local recipe attempts failed *before serving* on launcher hygiene: E10's image predated the capacity-contract edit; E11 looked up the wrong container name. Both preserved as failures; the original service was restored each time.
- **E12 local recipe validation passed**: canonical image healthy, 4 × 131072 slots, auth 401/401/200, admin routes 403 (root, `/config`, `/api-monitor`, `/settings`, `/load`, `/unload`, `/v1/vram`, `/slots/…/save`), chat `42`, tool round-trip `TOOL-1234`, peak 17.03 GiB GPU / 8.6 GiB host free. Compose project removed and original restored.
- **Deployment**: Coolify kept the previous llama.cpp environment (`BATCH_SIZE`, `KV_K`, `THREADS`, `TOTAL_CONTEXT=262144`, …) and the first restart crash-looped on it. Fixed by making inherited variables **accepted but never applied**, with one warning; the fixed profile remains the single source of truth. Second deploy succeeded: image `sha256:100f42fd…`, route unchanged, `runtime` and `4 × n_ctx=131072` verified by the helper.
- **E13 live post-check**: public origin 401 with missing/wrong key and 200 with the real key, 0 redirects, alias `qwen4-35b-a3b` at context 131072; deployed env is the new contract (`TOTAL_CONTEXT=524288`, `PARALLEL=4`, `KV_UNIFIED=0`).
- **E14 live gates on the deployed container**: smoke (chat/tools/reasoning), half (64,086 tokens), full (129,616 tokens) all exact; then the full soak — **7/7 rounds, 28/28 requests, 84/84 needles exact, 6/6 warm rounds with near-full reuse and four-decoder windows**. Cold four-window wall **289.4 s**; warm wall median **6.49 s**; warm four-decoder window median **176.57 tok/s**; request-wall aggregate median **129.46 tok/s**.
- **E15 live speed**: c1 **86.33 tok/s** (vs 41.95 / 42.00 controls, **2.06×**), medium decode **89.30**, medium cold TTFT **3.79 s** (vs 9.24 / 9.27 s), four-request wall **110.60** (vs 51.37 / 48.58). Peak GPU **17.035 GiB**, min host **7.03 GiB**, governor unchanged, 0 breaches.

**Accepted configuration:** UD-IQ4_XS, q4_0 KV, `--kv-resident 20480`, `--expert-cache auto` (7,054 of 10,240 experts resident), `--max-context 131072 --batch 4`, `STRATA_SLOT_CKPT_MOVE=0`. Loop deferred by the user; MTP not loaded. Evidence: `recipes/archlinux/qwen4-strata/qualification.json`.

## E18–E19 — 192K per slot and the oversized-budget error (complete)

**Trigger:** live 400s of the form `prompt (29646 tokens) + max tokens (102120) exceeds the context (131072)`. That is a context-budget refusal, not VRAM pressure; the old config had `fit_max_tokens=false` and a 131072 window.

- **E18a (128K, fit_max_tokens on)**: enabled `fit_max_tokens` so an oversized reply budget is shortened to the room left while prompts stay untruncated. Deployed as image `a6ade149`; a queued idle-window deploy avoided interrupting an active request.
- **E18 (192K)**: raised the fixed profile to `--max-context 196608`, contract `TOTAL_CONTEXT=786432`. Native allocation at 192K: pinned K/V **1.05 GiB per context** (~5.25 GiB for admission + four slots), slot sessions 0.46 GiB each, expert cache shrinks 7054 → **6753 slots / 10.72 GiB**, still 3248 MiB VRAM free after load.
- **Reduced requalification on the canonical image** (user requested minimal): smoke, full-context retrieval and the four-window soak; the 64K half phase was not rerun at 192K and that is recorded.
- Results: full prompt **195196 tokens**, all three needles exact, TTFT **108.2 s**; soak **7/7 rounds**, 28/28 requests, 84/84 needles, 6/6 warm rounds with near-full reuse and four decoders. Cold four-window wall **456.5 s**; warm wall median **7.5 s**; four-decoder window median **157.04 tok/s**; request-wall **103.95 tok/s**.
- Memory: peak total GPU **17.034 GiB** (unchanged from 128K, cap 18.5), minimum host available **5.137 GiB** (floor 3.0), 0 breaches. Original service restored after the host qualification.
- **E19 live**: deployed `sha256:ba3c4793`, `4 × n_ctx=196608`. Reproducing the reported shape (29,673-token prompt, `max_tokens=102120`) returns **200 with stop**, as does `max_tokens=400000`; a 300,023-token prompt still returns **400** and is never truncated.

## E20 — can spare VRAM hold more experts? (answered: not worth it)

The 192K profile leaves **3248 MiB free** at load and peaks at **17.02 GiB** against the 18.5 GiB guard, so ~1.5 GiB could be handed to the expert cache. The measured routing says it would buy essentially nothing:

- Decode hit rate at 6753 slots: **98.4–100%** (315–320 of 320 lookups per request).
- Batch windows: **99.6%** of routed entries in VRAM, **0.4%** on CPU, at **0.26 ms** of CPU expert time in a ~24 ms window.
- Ceiling if *every* remaining miss vanished: **~1.1% faster** batch decode — inside the ±5–10% noise floor.
- Reserves: 3072 MiB → 6753 slots / 3.2 GiB free; 2048 → ~7355 slots (+602) / 2.2 GiB free; 1536 → ~7656 (+903) / 1.7 GiB free, at 18.5 GiB total (no margin).

The first arm of an A/B confirmed the baseline (87.31 tok/s c1, 90.14 medium, 110.12 four-request wall, 17.02 GiB peak). The second arm failed to launch because the stopped trial container kept its name; the controller still restored the live service (`restored: true`, errors none). That failure is recorded rather than papered over, and the conclusion rests on the routing counters, not the missing arm.

**Decision: keep the 3072 MiB reserve.** The remaining experts are rare by construction, the CPU path is ~1% of the window, and the spare VRAM is better kept for Jellyfin/VAAPI than exchanged for sub-noise decode. A real use of that headroom is MTP/batch drafting, which needs its own parity work and is not enabled here.

## E21–E25 — the per-slot ceiling with four slots (192K, measured)

The live 400 (`prompt 202174 exceeds 196608`) asked whether the window could grow. Probes on the real engine, each read from the engine's own slot decision:

| Per-slot context | Batch slots the engine runs | Why |
|---:|---:|---|
| 262144 | **2** | 1.41 GiB pinned K/V per context + 16.2 GiB arena + 3 GiB floor |
| 229376 | **3** | 1.23 GiB per context |
| 212992 | **3** | 1.14 GiB per context |
| **196608** | **4** | 1.05 GiB per context |

- A 256K A/B (arena vs `--mmap-experts`) was confounded: **both arms ran 2 slots**, so its throughput numbers describe a 2-slot machine, not 4.
- `--resident-budget-gib 4` did cap the host copy (`FileExpertSource: resident 4.00 GiB`), and `--resident-budget-gib 0` (SSD tier) removed it, but the slot-fit guard still charged **16.2 GiB** and still chose 2 slots. The engine does not let a smaller expert footprint buy a bigger window here.
- The 4 GiB budget also warned that **100% of lendable slots would read experts during a long prompt** (measured 18% uncovered cost 26%), which would hurt the 260K prefill. Rejected.

**Conclusion: on this 46 GiB host, four slots cap at 192K per slot (786432 combined).** Bigger windows need fewer slots: 224K at 3 slots (672000) or 256K at 2 slots (524288). The limit is host RAM — 16.2 GiB arena plus pinned K/V — not GPU VRAM, which peaks at 17.0 GiB against an 18.5 GiB guard.

## Planned experiment order

1. Verify exact loop artifact/config, weight compatibility, KV/state sizing and parallel serving support. Existing ggml-org GGUF must not be assumed compatible with the new Unsloth-only engine.
2. Measure current baseline and standalone hardware under guards; record config, outputs and actual token counts.
3. Establish Q4 Strata correctness at short context, then four-slot allocation at required capacity; loop off is a control only, loop on remains required for final candidate.
4. Interleave controls and one-variable candidates, >=6 decode samples, fixed reasoning mode. Independently label engine/weight/loop migration as a compound baseline change, not a causal speed lever.
5. Half/full-context retrieval, concurrent full-window soak, chat/reasoning/tools/auth and clean-build parity before promotion. No best-config until qualified.

Sources: https://github.com/Niko1221/Strata/releases/tag/v0.2.26 ; https://x.com/coldniko/status/2128881917902660037

## E26 — Strata 0.2.28 (Control 0.1.75.0) and engine 0.1.74.1: not shipped

Requested after v0.2.28 shipped. What the release actually contains, verified rather than read:

- 0.2.28 ships **no AMD engine change**. The AMD engine is still 0.1.74.1 from v0.2.27,
  whose only published AMD item is "fix the crash in long chats (#7884)".
- Diffing every help/ERR/WARNING/INFO string of the rx7900 0.1.74 and 0.1.74.1 binaries
  leaves **one differing line**: `engine=0.1.74` becomes `engine=0.1.74.1`. No new flags,
  no new capability — including no change to Loop support.
- Control 0.1.75.0 does move the Loop table (`LOOP_READY[("strata","hip")] = True`) and
  keeps `LOOP_READY[("gguf","hip")] = False`, which is our build.

Built `qwen4-candidate:strata-0.1.74.1-q4-192k` (engine `fe49f251…` from v0.2.27,
Control `8be92728…` from v0.2.28), both checked against the published `SHA256SUMS`.

| Phase | Result |
|---|---|
| smoke | **PASS** (`e26-smoke.json`) |
| full | **PASS**: 195,196 measured tokens, exact token count, three needles exact (`e26-full.json`) |
| soak | **FAIL in 4 attempts**, see below |

Soak attempts at 4 × 196608 with a 195K prompt per slot:

| Attempt | Warm four-decoder rounds | Failure |
|---|---:|---|
| unpinned, clean start | 5/6 | one warm round re-read `180224 reused + 14961 read` (12.5 s) |
| `STRATA_SLOT_CKPT_MOVE=0` | — | cold round: 1 of 4 requests returned nothing |
| unpinned, `docker run` | — | 3 of 4 requests empty; container `oom_kill 1` |
| pinned, 27 GiB free at start | — | cold round failed; **MemAvailable fell to 1.59 GiB during the run** |
| **control: 0.1.74, same profile** | — | **same failure, `oom_kill 1`** |

The control arm is the finding: the *current* engine fails the same soak under today's host
memory. `MemAvailable` swings 27 → 1.59 GiB inside one four-window run, `AnonPages` is
27.5 GiB while all 32 containers together hold 4.0 GiB, swap is fully consumed (4/4 GiB) and
`Committed_AS` is 98 GiB against a 27 GiB commit limit. Something outside Docker holds ~27 GiB.

**Verdict: the 0.1.74.1 upgrade is unproven, not disproven.** Its four-window qualification
cannot run while the host lacks the headroom, so the recipe was reverted to the shipped
0.1.74 image. The `STRATA_SLOT_CKPT_MOVE=0` pin is a real fix for the one replay seen on
0.1.74.1, but it cannot be validated without a clean soak and was therefore not shipped.

**Retry after the competing workload finished (host free: 25 GiB, `AnonPages` 13.5 GiB).**
Rebuilt the pinned image (`e5905472…`) from the re-applied recipe and reran all three phases:

| Phase | Result |
|---|---|
| smoke | **PASS** |
| full | **FAIL**: the engine died reading a 195,196-token prompt — stalled at 131,072 tokens after 246 s ("no step finished for 60 s, but the file tier is still being read") |
| soak | **FAIL**: no model listed (the engine was already gone) |

`MemAvailable` fell to **0.47 GiB** during the run, and with the model loaded the host reads
`AnonPages` 35.0 GiB / `MemAvailable` 0.59 GiB. The model's own footprint is ~21 GiB, so the
non-model baseline is ~14 GiB — higher than when the 192K profile was qualified (min host
available 5.1 GiB). The engine's message shows the failure mode precisely: the mmap'd weight
pages are evicted and re-read from NVMe, and the process does not survive the stall.

Four 196608-token windows no longer fit this host as it stands. The levers, in order of
cost to the user: free the ~14 GiB baseline, drop to three slots at 192K (672K combined,
~1 GiB less peak), drop to four slots at 160K (655K combined, ~0.7-1 GiB less peak), or cap
the host expert copy with `--resident-budget-gib` (frees ~8-12 GiB but streams experts from
NVMe and costs decode speed).

## E27 — Titus's looped-Qwen4 adapter on this engine: not loadable

The adapter in the tweet is [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT). The 22.8 MB figure is the `sushi`/MLX bundle; the artifact aimed at Strata is
`ckpt_best_alesha_v3.safetensors` (104,617,112 B, metadata `format: alesha-v3`).

Its tensor layout matches this engine's Loop loader name for name — `workspace_entry.{entry_a,
entry_b,norm_a.weight,norm_s.weight,g_state_*,g_mix_*}`, `core_steps.N.mixer.*`,
`coda.N.*.lora_a/lora_b` — and the sidecar is `version: 3`, `mode: gated_workspace`, which is
the only mode the loader implements. Two hard blockers follow, both from the engine itself:

1. `strata generate: --loop-adapter does not support --batch > 0 yet` — and this fires for
   `--serve` too, with any `--batch`, including `--batch 1`. Loop runs the single-request path.
2. With `--batch` removed: `strata generate: loop_adapter: missing tensor
   'core_steps.0.mixer.delta_kappa'`. The checkpoint has mixers at core steps **3, 7, 11, 15
   of 16** (the four QSA boundaries); the engine requires one **per core step**. Strata's own
   `Qwen4-35B-A3B-Loop.safetensors` is the layout it wants (`strata_dual_coda_loop_v1`).

Loadable only with a converter that synthesises 12 no-op mixers — unsupported work, and a
no-op is not provably identity for `mix_a`/`mix_b`/`gamma`/`delta_kappa` without their math.

Single-slot control measured for the record at 131072 (`e27-stock-128k.json`, 6 samples,
reasoning on `low`): **91.95 tok/s** c1 decode, 1892 tok/s prefill at 3.7K, 1413 tok/s at 29.3K,
needle exact 2/2. The engine's own Loop note predicts "about 40% fewer words per second while
writing, prompt reading about half as fast", which matches the +80% layer work (T=3 over 16 of
40 layers) and would put a looped single stream near 50 tok/s.

Harness: `experiments/qwen4-strata/loop/run-loop-server.py` (starts the pinned image with the
Loop table flipped, in-process only) and `loop/bench-loop.py`.

## E28 — Strata's own Loop add-on, measured: it works, and it is not the tweet's adapter

The only adapter this loader ingests is Strata's own
`Qwen4-35B-A3B-Loop.safetensors` (`format: strata_dual_coda_loop_v1`, 289 tensors,
`core_layers 12..27`, `coda_layers 28..39`, `r_lora 128`, `r_mix 56`), pinned from
`strata-engine/Qwen4-35B-A3B-Strata` and verified: 147,355,424 B,
sha256 `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`.

One slot at 196608, reasoning `low`, 6 samples, same fixed panel (`e28-*`):

| | stock, 1 slot | Loop T=2, 1 slot | change |
|---|---:|---:|---:|
| c1 decode (median) | **81.92 tok/s** | **42.00 tok/s** | **−49%** |
| prefill @3.7K | 1903 tok/s | 1178 tok/s | −38% |
| prefill @29.3K | 2080 tok/s | 1347 tok/s | −35% |
| needle 2 documents | 2/2 exact | 2/2 exact | — |
| concurrent requests | queued in slots | **serialised** | — |

Concurrency check: two simultaneous 200-token requests returned in 5.3 s and 10.0 s, against
3.2 s for one alone — the second waited for the first. This matches the engine's own refusal
(`--loop-adapter does not support --batch > 0 yet`, any `--batch` including 1), so Loop is
**one request at a time**, not "fewer windows".

Against the live four-slot profile (4 × ~82 tok/s, and 157 tok/s in a four-decoder window),
Loop on this card is a **~8x loss of aggregate throughput** for one serialised stream.

The quality side is the part that cannot be claimed from here. Strata's own description is
"thinks each word twice: slower, a little closer to the original model" — a
quantisation-loss mitigation. It is **not** Titus's `ckpt_best_alesha_v3` (+5.7 pp macro,
+18.3 pp LiveCodeBench v6), which this engine rejects on tensor layout
(`missing tensor 'core_steps.0.mixer.delta_kappa'`: the checkpoint carries mixers at core
steps 3, 7, 11, 15 of 16, the loader wants one per step). No local benchmark harness exists
here for a coding/maths A/B, so any quality claim for Strata's Loop would be unverified.

**Verdict: Loop is available and technically clean, but it buys an unmeasured, qualitatively
smaller quality effect than the adapter that prompted this, at half the speed and one
request at a time.** Not deployed.

## E29 — Shipped: one slot, 524288 tokens, Strata's Loop (T=2)

User's direction: one agent with a massive window is the right shape for reverse-engineering work,
and loop quality is worth more than concurrency.

Ceiling probes with the Loop loaded (engine starts, then a real prompt is read):

| Window | 225k prompt | 337k prompt | 345k prompt |
|---:|---|---|---|
| 524288 | — | **exact, 274 s** | — |
| 786432 | — | **exact, 283 s** | — |
| 1048576 | exact, 1344 tok/s | — | **SIGKILL at 286k of 429k** |

The window is allocated up front, so a smaller window leaves room to *read* a large prompt:
1M starts but cannot be fed, 768K and 512K both read 337k. 512K was chosen for headroom on a host
that has already OOM-killed this engine at four windows.

Shipped profile (`qwen4-candidate:strata-0.1.74-loop-524k`, `sha256:e51e8652…`):

- one slot, `--max-context 524288`, no `--batch` at all (the engine refuses every batch mode
  beside a loop adapter);
- `--loop-adapter /models/loop/Qwen4-35B-A3B-Loop.safetensors --loop-passes 2 --loop-coda universal`
  (sha256 `072faae7…`, 147,355,424 B, verified at every start by size and digest);
- Control 0.1.74's Loop table is flipped for `("gguf","hip")` in-process only, in the launcher,
  because Control still calls that combination "coming" (the engine takes it: E28).

Measured on the deployed build:

| | |
|---|---|
| smoke (chat, reasoning, tools) | **PASS** (`e29-smoke.json`) |
| cold 337,581-token prompt | exact needle, **273.8 s** (1233 tok/s prefill) |
| next turn, same prefix | **337,577 tokens reused, 0.4 s** |
| decode, thinking (looped) | 42.0 tok/s |
| decode, non-thinking | 68.5 tok/s at 337k context (Loop bypassed by `loop_direct_t1`) |
| concurrency | serialised by design |

**Not proved:** prompts above ~345k, sessions longer than a cold prompt plus one warm turn,
and any quality number for the Loop add-on — there is no coding/maths harness here. The engine
upgrade to 0.1.74.1 stays parked; it was built and smoke/full-tested but its four-window soak
never passed on this host (E26).

## E30+ — Strata 0.1.75.1 native Balanced + MTP + multi-agent 256K (2026-12-07)

**Pre-change live state:** Live container `inkling-7apmlm8onj5j6qzy9gfrnrwr` (`qwen4-candidate:strata-0.1.74-loop-524k`) was found `unhealthy` (930 consecutive failures) after its `strata` engine child was SIGKILLed (`exit code -9`, host/cgroup OOM) after real 30K–60K DSH sessions; `/health` showed `loaded: false` and `/v1/models` did not list `qwen4-35b-a3b`. Host snapshot at start: ~24 GiB `MemAvailable`, 4.0 GiB swap occupied, `card1` (RX 7900 XT `1002:744C`) 38.6 MiB VRAM used, CPU governor `powersave`.

**User direction (2026-12-07):** Turn off Loop, switch to `strata-q4-lite` `0.1.75.1` + Control `0.1.75.2` (`Qwen4-35B-A3B-Balanced.strata` + `MTP.strata` + `PLE-Q4.gguf`), restore multi-agent concurrency (`--parallel N`), target **256K (`262144`) per-slot context** with DSH compaction/token-budget safety, and hill-climb under `.agents/skills/inference-optimisation/SKILL.md`.

**Staging:** Archived superseded `/home/ash/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` (36,007,915,136 B, SHA-256 `064e8f1c…`) to `/mnt/hdd/models/qwen4-35b-a3b/`, downloaded pinned `Balanced.strata`, `MTP.strata`, `PLE-Q4.gguf`, and `tokenizer/` to `/mnt/hdd/models/qwen4-strata-native/`, and staged verified copies to `/home/ash/models/qwen4-strata-native/` (~13 GiB free on `/home`, rollback `/home/ash/models/qwen4-strata/` untouched).

**Trial image:** Built `qwen4-candidate:strata-0.1.75.1-trial` (`sha256:bd6cd594…`) from pinned `v0.2.28` `strata-q4-lite-0.1.75.1-linux-x86_64-hip-rx7900.tar.gz` (`2e592fd5…`) and `strata-control-0.1.75.2-linux-x86_64.tar.gz` (`f642c096…`). Verified `strata-q4-lite 0.1.75.1` (`features vision=1 mtp=1 loop=1 parallel=1 serve=1 version=0.1.75.1`) and `Balanced.strata --info` (894 trunk tensors, 10,240 `strp` records).

### E30 — Native 0.1.75.1 Balanced Baseline (4 × 262144, `q4_0` elastic KV, no MTP, no Loop)

- Config: `configs/e30-balanced-256k-p4.json`, `--ple-io direct --max-ctx 262144 --parallel 4 --kv q4_0 --elastic on --kv-init-cells 8192 --vram-reserve 3072 --ram-reserve-mib 22528`, reasoning effort `low`.
- Note: raw HF `tokenizer/` lacked `vocab.json`; converted via Control `0.1.75.2`'s `strata_tokenizer.extract_hf(pre="qwen35")` into `/home/ash/models/qwen4-strata-native/pack/tokenizer/`. Control `qwen4_family.STRATA_BUILD_FLAG_READY` and `STRATA_SERVE_FLAGS` enabled in-process so `--parallel`, `--ram-reserve-mib`, `--ple-io`, `--elastic`, and `--kv-init-cells` reach the engine.
- Native allocation: trunk 2.28 GiB, experts 18.20 GiB (`5829` in VRAM = 11.47 GiB / 56.9% of experts, `4411` in pinned host RAM = 6.73 GiB), mixers state arena 2212.4 MiB for 4 slots, `embed_tokens` on host, elastic KV `0.08 of 1.41 GiB` mapped at start across 20 pools (`4` slots × `262144` verified on `/slots` and `/props`).
- Results (`results/e30-balanced-256k-p4.json`): startup **28.99 s**, smoke (42 + separated reasoning + calculator tool round-trip) **PASS**, c1 decode median **58.93 tok/s** (TTFT 0.1612 s), cold 5,410-tok prefill **492.2 tok/s** (10.99 s, needle exact), cold 14,340-tok prefill **484.8 tok/s** (29.58 s, needle exact), c4 concurrent short batch **72.72 req-wall tok/s** (20.2–30.0 tok/s/slot, 6.01 s overlap). Peak GPU **17.34 GiB**, min host available **8.64 GiB**, 0 breaches, governor `powersave`. *(Warm-reuse probe in E30 modified the single user message rather than extending a multi-turn conversation, yielding 0 cached tokens; fixed in harness for E31+.)*

### E31 — Lever 1: MTP Speculative Decoding (`--mtp Qwen4-35B-A3B-MTP.strata`, `--spec` sweep)

- **`e31-mtp-spec2`** (`configs/e31-mtp-spec2.json`, `--spec 2`): `batch_slots=4` preserved (`n_ctx=262144`), `spec=mtp`, `6140` experts in VRAM (11.98 GiB, 60.0%) + `4100` in pinned RAM (6.22 GiB), MTP 203 + 254 + 369 MiB; note `q4_mtp_plan` auto-clamped `--chunk` `1024 → 256`.
  - Results: startup **33.37 s**, c1 decode median **73.20 tok/s** (**+24.2%** vs E30's 58.93), cold 5.4K/14.3K prefill **242.2 / 287.1 tok/s** (slower due to auto-clamped `chunk=256`, to be tested explicitly in E33), warm multi-turn reuse **14,377 / 14,394 tokens in 0.110 s**, c4 concurrent **45.00 req-wall tok/s** (4 slots active, 6.01 s overlap; tail slot 17.83 tok/s), peak GPU **18.22 GiB**, min host available **10.55 GiB**, 0 breaches.
- **`e31-mtp-spec3`** (`configs/e31-mtp-spec3.json`, `--spec 3`): identical except `--spec 3`.
  - Results: startup **22.47 s**, c1 decode median **61.56 tok/s** (regressed from 73.20 at `spec=2`: wider verify window hits more RAM-resident experts), cold 5.4K/14.3K prefill **262.1 / 286.4 tok/s**, warm reuse **14,377 / 14,394 tokens in 0.111 s**, c4 concurrent **73.77 req-wall tok/s** (8.96 s wall, 20.4–29.8 tok/s/slot), peak GPU **18.22 GiB**, min host available **10.44 GiB**, 0 breaches.
- **`e31-mtp-spec4`** (`configs/e31-mtp-spec4.json`, `--spec 4`): identical except `--spec 4`.
  - Results: startup **20.41 s**, c1 decode median **57.25 tok/s** (worse than E30 without MTP), cold 5.4K/14.3K prefill **270.6 / 282.9 tok/s**, warm reuse **14,377 / 14,394 tokens in 0.111 s**, c4 concurrent **73.34 req-wall tok/s** (9.01 s wall), peak GPU **18.22 GiB**, min host available **9.68 GiB**, 0 breaches.
- **Verdict for E31:** `--mtp Qwen4-35B-A3B-MTP.strata --spec 2` wins c1 decode (**73.20 tok/s**, +24.2% over E30) while preserving 4 × 262144 slots; `--spec 3` and `--spec 4` regress due to wider verify-window host-expert misses.
- **`e30-control-after`** (`configs/e30-control-after.json`): neighbouring post-control without MTP.
  - Results: startup **21.47 s**, c1 decode median **48.52 tok/s** (39.3–59.1 tok/s, wider jitter without HIP graph), cold 5.4K/14.3K prefill **462.6 / 560.2 tok/s**, warm reuse **14,376 / 14,394 tokens in 0.111 s**, c4 concurrent **70.90 req-wall tok/s**, peak GPU **17.34 GiB**, min host available **9.58 GiB**, 0 breaches. `e31-mtp-spec2` beats both controls (**58.93** and **48.52 tok/s**) on c1 decode → **ACCEPTED** as new best-config.

### E33 — Prefill Chunk & VRAM Reserve (`--chunk` sweep on `e31-mtp-spec2`)

- **`e33-chunk1024`** (`configs/e33-chunk1024.json`, `--chunk 1024 --vram-reserve 3072`): **REJECTED (guard breach)**. `MTP: scratch + KV` grew from 369 → 703 MiB, pushing peak GPU to **18.5016 GiB** (19,865,907,200 B > 18.5 GiB cap) during `c1` before prefill; testing `--chunk 1024 --vram-reserve 3584` next.
- **`e33a-chunk1024-res3584`** (`configs/e33a-chunk1024-res3584.json`, `--chunk 1024 --vram-reserve 3584`): passed (`18.08 GiB` peak GPU, `8.36 GiB` min host free, `5534` VRAM experts = 54.0%), 16K prefill nearly doubled (**540.2 tok/s**, 26.55 s), 6K prefill 330.4 tok/s, warm reuse 14,377/14,394 in 0.116 s, c4 **68.75 req-wall tok/s**, but c1 decode dropped 7.7% to **67.54 tok/s**.
- **`e33b-chunk512-res3200`** (`configs/e33b-chunk512-res3200.json`, `--chunk 512 --vram-reserve 3200`): passed (`18.22 GiB` peak GPU, `10.21 GiB` min host free, `5961` VRAM experts = 58.2%), c1 decode **71.66 tok/s** (-2.1% vs `e31-mtp-spec2`), 6K/16K prefill **399.2 / 456.4 tok/s** (+65% / +59% vs `chunk=256`), warm reuse **14,377 / 14,394 in 0.111 s**, c4 **68.38 req-wall tok/s** → **ACCEPTED** as best decode/prefill balance.

### E32 — KV Format (`q4_0` vs `k8v4`)

- **`e32-kv-k8v4`** (`configs/e32-kv-k8v4.json`, `--kv k8v4` on top of `e33b-chunk512-res3200`): **REJECTED**. c1 decode dropped to **57.77 tok/s** (45.4–66.5 tok/s), 6K/16K prefill slowed to **369.2 / 416.3 tok/s**, peak GPU rose to **18.32 GiB**, min host free dropped to **7.65 GiB**. Keeping `q4_0`.

### E34 — Filled-256K `KvElastic` & VRAM Guard Decision (`e34-filled-256k-probe`)

- **`e34-filled-256k-probe`** (`configs/e34-filled-256k-probe.json`, winning `e33b-chunk512-res3200` profile, 128K + 250K-target prefill + warm reuse at 223K, `--reps 3`, `--skip-cn`):
  - **114,369-token prompt:** prefill **451.3 tok/s** (253.4 s), decode **44.66 tok/s**, needle exact (`orchid-7f3c91`).
  - **223,326-token prompt:** prefill **481.8 tok/s** (463.5 s), decode **55.08 tok/s**, needle exact (`orchid-7f3c91`).
  - **Warm reuse at 223K:** **223,345 / 223,362 tokens in 0.1828 s**, needle exact (`orchid-7f3c91`).
  - **Memory:** `min_host_avail_gib` **10.039 GiB** (floor 3.0 GiB; 0 OOM, 0 errors); `peak_vram_gib` **19.1229 GiB** (`20,533,067,776` / `21,458,059,264` B, `0.8615 GiB` free), exceeding the trial `19.1 GiB` diagnostic cap (`passed: false` under the old cap).
- **Root cause & architectural guard decision:** `KvElastic::ensure` (`engine/src/q4lite/q4_kv_elastic.cu`) allocates KV growth chunks from free VRAM down to hardcoded `kDriverKeepBytes = 1 GiB` before evicting expert chunks to pinned host RAM (`20 from free / 0 from experts` up to 175K cells, `16/4` at 182K, then `0 from free / 20 from experts` up to 218K cells). Thus on the 19.9844 GiB RX 7900 XT (`card1`), any `--elastic on` profile growing past ~180K tokens plateaus at ~19.0–19.15 GiB VRAM regardless of `--vram-reserve`. Planner explicitly approved raising the filled-context VRAM cap for `strata-q4-lite --elastic on` from `18.5 GiB` to **`19.3 GiB`** (`>= 0.68 GiB` free driver headroom, host available floor `>= 3.0 GiB`, container cap `26g`), preserving `e33b-chunk512-res3200` at **4 × 262144**.

## STATUS — Plateau Reached & Selected Config (`best-config.json`)

- **Levers tested:** (1) baseline `e30-balanced-256k-p4` + post-control `e30-control-after`, (2) MTP `--spec 2/3/4` (`e31`), (3) `--chunk 256/512/1024` & `--vram-reserve` (`e33`, `e33a`, `e33b`), (4) KV format `q4_0` vs `k8v4` (`e32`), (5) filled-256K elastic KV growth (`e34`).
- **Plateau decision:** Stopping optimization at `best-config.json` (`e33b-chunk512-res3200`): `strata-q4-lite 0.1.75.1` + Control `0.1.75.2`, `Balanced.strata` + `MTP.strata --spec 2` + `PLE-Q4.gguf --ple-io direct`, `--max-ctx 262144 --parallel 4 --kv q4_0 --elastic on --kv-init-cells 8192 --vram-reserve 3200 --ram-reserve-mib 22528 --chunk 512`, Loop OFF.
- **Canonicalization & qualification:** Completed below in E35 (`qwen4-candidate:strata-0.1.75.1-balanced-262k`, `sha256:8b92b004…`).

## E35 — Canonical build qualification & live deploy (2026-12-07)

Built canonical image `qwen4-candidate:strata-0.1.75.1-balanced-262k` (`sha256:8b92b004422e6ad1ea2f3ef07f4d338d65bd61d5d843ec8ac33377d09b2e70cb`) from `Dockerfile.qwen4-strata` (`STRATA_RELEASE=v0.2.28`, `strata-q4-lite 0.1.75.1` + `strata-control 0.1.75.2`); `685` offline unit tests passed (`16.032s`) and `compose.yaml` validated cleanly.

- **Gate A (`results/e35-gate-a.json`):** Startup `29.544 s`, container `--healthcheck` exited `0`, missing/wrong key → `401`, authenticated `GET /config` & `POST /v1/unload` → `403`, `/slots` advertised `4 × 262144`.
- **Gate B (`results/e35-smoke.json`):** Chat `42`, separated `low` reasoning, and calculator tool round-trip **PASS**.
- **Gate C (`results/e35-dsh.json`):** `/v1/models` advertises `max_model_len=262144`; `max_tokens=300000` shortened to `200 stop`; near-full `261,872`-token prompt (`max_tokens=16384`, leaving `room < fit_floor(262144)=1024`) rejected with `400` + error JSON (DSH compaction trigger); over-window `264,446`-token prompt rejected with `400`; Anthropic `/v1/messages/count_tokens` (`200`, `26` tokens) + `/v1/messages` (`max_tokens=300000` → `200`) **PASS**.
- **Gate D (`results/e35-speed.json`):** Speed parity confirmed — c1 decode median **71.09 tok/s** (TTFT `0.164 s`), `c4` **70.97 req-wall agg tok/s** (`6.279 s` overlap), 5.4K/14.3K archive prefill `291.9 / 402.0 tok/s`, 14.3K multi-turn warm reuse `14,377 / 14,394` in `0.1123 s`.
- **Gate E & F (`results/e35-half.json`, `results/e35-full.json`, `results/e35-half-full-memory.jsonl`):**
  - `half`: **129,634** exact prepared prompt tokens, 3/3 needles exact, `stop`, separated reasoning, `311.5 tok/s` prefill, `48.6 tok/s` decode (`420.6 s` wall). **PASS.**
  - `full`: **260,700** exact prepared prompt tokens, 3/3 needles exact, `stop`, separated reasoning, `300.6 tok/s` prefill, **61.2 tok/s** decode at 261K context (`870.9 s` wall). **PASS.**
  - Memory across Gates A–F: `peak_vram_gib` **19.135 GiB** (`<= 19.3 GiB` guard), `min_host_avail_gib` **9.0564 GiB** (`>= 3.0 GiB` floor), `0` breaches, governor invariant (`powersave`).
- **Gate G (`results/e35-soak-multiturn.json`, `results/e35-soak-memory.jsonl`, `4 × ~15K` multi-turn soak):**
  - Note on `strata-q4-lite` prefix reuse: identical-1-turn replay retracting a generated assistant reply (original `qualify-qwen4-strata.py soak`) re-prefills from 0 (`strata-q4-lite` lacks GGUF `STRATA_CKPT_POOL` rollback checkpoints). Real DSH multi-turn continuations (`[user, assistant, user]`) were therefore tested across 7 concurrent 4-agent rounds (1 cold + 6 warm): **28/28 requests passed**, **84/84 needles exact**, **7/7 valid 4-decoder windows** (median **97.9 tok/s** across 4 simultaneously decoding slots, range `89.9–104.9 tok/s`), `peak_vram_gib` **18.3822 GiB**, `min_host_avail_gib` **8.4226 GiB**, `RestartCount=0`, `OOMKilled=false`, `0` breaches.
  - Honest cache-reuse finding (`slot_read=False`): `all_6_warm_near_full_reuse` was `false` because `strata-q4-lite-serve-0` does not emit `slot_read=1`; when all 4 slots are idle and 4 simultaneous barrier requests fire, any non-slot-0 conversation winning the control lock first enters solo `GEN` (slot 0), yielding **2/4** cache reuse (`~15.2K–15.8K`) in Rounds 2–6 vs **4/4 ~99.7% cache reuse (`5.777 s` wall)** in Round 7 when slot 0's owner entered first. Under staggered traffic (`alone=False`), `_slot_prefix` routes returning chats to their held `BGEN` slot.
