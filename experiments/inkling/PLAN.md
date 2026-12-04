# Inkling 2 Mini qualification log

**Current status — qualified and live:** public OpenAI-compatible API **https://inkling.ash-siddiqui.com/v1**, model `inkling-2-mini`, bearer key required. The same pinned HIP E07 image with HDD UD-Q3_K_XL weights passed E12: **four distinct nearly-full 262144-token total windows**, eight reused retrieval rounds, 32 exact answers / 96 needles and real contiguous four-decoder overlap. Last six rounds after two warmups: **20.87305249429903 generated tok/s aggregate** in four-active-decoder windows (~5.2 mean per stream); whole-batch request-wall median **19.9579 tok/s**. Inputs were 252892/252890/252878/252879 rendered tokens plus8192 reply allowance and1024 reserve—not262144 input tokens plus output. Cold preparation took **13.29 hours**; cached turns reused prefixes with at most4 replay tokens. Public TLS/auth/chat/tool/SSE checks passed. Runtime remains Docker `unless-stopped`; the qualification guard job is stopped, not a production daemon. See the [practical deployment guide](<docs/inkling-2-mini-deployment.md>) and [final evidence](<experiments/inkling/results/e12-full-four.json>). Historical entries and formerly pending gates below describe their original stages; the appended final record supersedes their status and old resource ceilings. No coding-parity claim.

## Targets and constraints — 2026-11-21

User priorities: **262144 tokens per agent**, **four simultaneous agents**, then **decode speed**. Quantized weights and KV allowed, subject to retrieval/tool-call validation. Weights must live on `/mnt/hdd`; existing Strata data must remain untouched. Preserve Jellyfin and other services. Initial planning used approximately 3 GiB VRAM for non-inference use, but the user subsequently clarified **17 GiB is not a strict inference limit**. Do not reject17.27GiB solely against that old target. Use18.5GiB total GPU-used as an initial protective ceiling (about1.5GiB nominal card headroom), watch actual other workloads, and prioritize four256K contexts before decode speed.

Inventory: Ryzen 9800X3D; approximately 46 GiB usable host RAM, 19 GiB MemAvailable; 4 GiB swap already full. RX 7900 XT reports 21458059264 bytes VRAM, initially 225218560 used. Integrated GPU is not a second inference accelerator. Local process namespace has no GPU devices; Docker daemon runs on host and existing Strata resource has GPU device mappings. Coolify credential verified read-only; Strata stopped for two weeks before this work.

## Pins

- Engine: Unsloth b12588-mix-c0c3de8, Linux ROCm gfx110X archive SHA256 `e285fda47a14612eb01a0bf9bd759ab0d198c086189676077cb7bb99f918fe3e`.
- Weights: `unsloth/Inkling-2-Mini-GGUF`, revision `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`, root-layout `Inkling-2-Mini-UD-Q4_K_XL.gguf`, 17629759456 bytes, SHA256 `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15`.
- Optimization methodology: sybil-solutions/inference-optimisation-skill revision `fda968e7fc1996aa23c67139c755fe541c9d4be0`.

## E00: support and inventory

Read official config, quantizer guide and pinned engine help. Model has 24 stored layers and 48 executed layer passes; 8 full-attention passes and 40 sliding-window passes. Mainline and Unsloth GGUF layouts differ. Use matching root-layout Unsloth engine. No measured speed or quality claim yet.

## E01: candidate preparation (not qualified)

Candidate: Q4_K_XL weights, GPU q4_0 K/V, CPU expert weights with a 2048 MiB GPU expert cache. Four slots, explicit 1048576 total context, fitting disabled; batch 128 / microbatch 32. No DSpark initially: establish correctness and memory baseline before adding a drafter. Disable RAM prompt cache/checkpoints to avoid duplicating large states. Hard 22 GiB container RAM ceiling, no swap.

Rationale: full GPU residency of both all weights and four long KV states is impossible. CPU expert execution/cache is a candidate that preserves GPU attention. This is a hypothesis, not established compatibility, fit or speed. Quantized KV bypasses specialized float-only banded prefill; dense relative-bias scratch must be measured.

Preparation failures: initial model download and Docker build were blocked by workspace filesystem isolation; retried exact operations with approved wider access. Neither is a model/runtime failure. Coolify initially rejected a description containing semicolons; a punctuation-only description correction succeeded without duplicating the resource.

### Preparation results

Model download on `/mnt/hdd` completed and SHA256 matched. Pinned image builds and detects `ROCm0: AMD Radeon RX 7900 XT` plus an integrated GPU; constrain ROCm to device 0. The separately created Coolify service is `7apmlm8onj5j6qzy9gfrnrwr`, named `inkling-2-mini`, currently **stopped** pending qualification. Its eventual public address is `inkling.ash-siddiqui.com`, explicitly selected by the user; old Strata is unchanged. API environment values are redacted by this token, so a missing value in a GET response is not evidence that a secret is unset.

Short-context diagnostic container: `inkling-qualification-smoke`, localhost-only port 18080, one 32768-token slot, no restart, same placement/KV/cache as E01. Startup reached listening at **235.7 seconds** (includes cold HDD loading and warmup). Startup logs confirm `n_slots=1`, `n_ctx_slot=32768`, `kv_unified=false`. GPU usage shortly afterward: 5166526464 bytes (~4.81 GiB); Docker reported 1.265 GiB working memory, which does **not** include all reusable mapped file pages. Do not mistake that Docker number for total expert residency. Host MemAvailable remained about 19 GiB. First structured chat returned correct final JSON, but wall time was **291.045 s**, including 30 prompt tokens in **195.662 s** and 60 generated tokens in **93.533 s** (**0.631 tok/s**, one cold sample, not a median). The reply still contained a separate reasoning trace despite requested effort `none`; do not assume effort zero suppresses every thought token. No tool/long-context/concurrency gate has passed. A process sample during prefill showed D-state and 3110 major faults; later cumulative faults reached 3999. These observations support investigating HDD-backed expert faults but do not prove sole causation. `/slots` timed out after the logged request release; logs showed no active inference, so the server received SIGTERM and exited 0. No forced mid-batch kill was used.

## E02: eager host weights (running)

Change **only** load mode from mmap to `none`, via `LLAMA_ARG_LOAD_MODE=none`; retain E01's short-context diagnostic settings. The exact loader source reads quantized CPU tensors into allocated host buffers (not a BF16 expansion). This may remove runtime HDD expert-page faults at the cost of resident RAM. Keep the 22 GiB cgroup cap and memory guard (3 GiB host available floor, 17 GiB total GPU-used ceiling). Server: `inkling-qualification-eager`, no restart. This is a candidate, not yet an accepted speedup. A warm-file-cache controlled comparison is still required if the candidate is viable.

E02 reached listening in **170.681 s**. Docker reported **15.5 GiB** working memory; host MemAvailable was **3880452 KiB (~3.70 GiB)** and total GPU-used memory **5202309120 bytes (~4.85 GiB)** before the first chat. The identical first chat completed in **5.018 s**, with 30 prompt tokens in **0.680 s** and 60 generated tokens in **4.321 s** (**13.655 tok/s**, one sample). Both final and reasoning text matched E01's greedy result. These are individual diagnostics, not six-sample medians or a controlled published speedup; source file-cache warmth differs.

Structured chat, calculator call and tool-result roundtrip passed. The initial smoke exposed a runtime compatibility warning: object-valued named `tool_choice` is ignored by this build's parameter handling. Retest the supported string `required` with the sole calculator tool; do not claim full named-tool-choice compatibility. The 36 mocked qualification tests and shell/Compose syntax checks pass.

Next target qualification: switch to four slots and 1048576 total context with load-mode `none`; reduce microbatch to **16** initially to reserve dense relative-bias scratch headroom. This changes the qualification workload, so do not compare its speed to the one-slot 32K sample as a same-configuration A/B.

## E03: four-slot target qualification in Coolify (starting)

Required-string tool smoke passed on the resident short-context server. It was then stopped gracefully (exit 0) before the next server started. No overlapping GPU inference jobs.

Coolify service `7apmlm8onj5j6qzy9gfrnrwr` now runs container `inkling-7apmlm8onj5j6qzy9gfrnrwr`, image `inkling-coolify:b12588-mix-c0c3de8-e03`, ID `sha256:e64e4e5bda67bc4ebbe2a9b9bff7c4a15a79013c011edbb430e9a55512964246`. Inspected its actual environment: context 1048576, slots 4, load-mode none, microbatch16, q4/q4 KV, expert cache2048, discrete ROCm device0. Verified 22 GiB RAM and identical memory+swap limits (no swap), readonly HDD model mount, no restart, and **no public Traefik router** while testing. Backend is localhost port18080. A memory guard samples every0.5s. Public `inkling.ash-siddiqui.com` remains deferred until qualification succeeds.

See [candidate config](<experiments/inkling/configs/e03.json>). **E03 did not qualify:** the guard caught total GPU use **18541350912 bytes (~17.27 GiB)**, above the 17 GiB cap, with host available **4048289792 bytes (~3.77 GiB)**. The first SIGTERM during startup did not stop the process: it completed initialization and the stop indication appears not to have carried into the initialized server loop. Logs then confirmed four262144-token slots. With no requests active, a second SIGTERM stopped it cleanly (exit0, no OOM). A one-shot startup guard signal is therefore not a sufficient shutdown guarantee; inspect readiness/exit and follow up while idle. This was a GPU-reserve breach, **not host OOM**, and no other service was stopped. Full-slot allocation, retrieval and four-way decoding remain unverified. Next candidate changes only GPU expert cache from2048 to1024 MiB, retaining four256K slots and microbatch16, to recover1 GiB of VRAM headroom.

## E04: reduced-cache allocation confirmed

Changed only expert cache to1024MiB, image unchanged. Replacement container ID `0c3ee92abe2fbefd0bd361b1810891d294e44d6b7f5c2458d1dad0df3a4659ad`. `/slots` confirmed **four slots, each262144 tokens**, all initially idle. Observed total GPU use **17463947264 bytes (~16.26GiB)**; host MemAvailable **3942060KiB (~3.76GiB)**. A four-short-prompt concurrent-decode functional test is running. This does not yet qualify four full histories.

The user's later clarification relaxes the initial17GiB planning target, so E03's17.27GiB allocation is not intrinsically disqualified under the revised budget. E04 remains a useful conservative baseline, not proof that2GiB cache is impossible.

## Next: E05 bounded checkpoints

The exact release source shows that identical-prompt replay needs at least one token reevaluation for logits; hybrid convolution rollback may then force full re-prefill if no snapshot exists. Strict append-only prefixes can still reuse without snapshots. Enable exactly **one partial SWA/convolution checkpoint per slot** (not32), keeping RAM prompt cache0, then test actual warm-prefix reuse on four pinned slots. This snapshot excludes full global KV; measure its real cost and peak RAM. An image is built with configurable `CTX_CHECKPOINTS=1`; actual expert cache remains1024, so only checkpoint count changes from E04. Runtime swap remains disabled. 51 mocked tests (qualification plus memory guard) and syntax checks pass.

### E04 cold four-way functional result

Four independent ~2915–2917-token prompts each produced128 tokens. All **four slots were observed decoding**, not merely admitted. Batch wall time **402.001s**, total512 generated tokens: **1.274 output tok/s including all cold prefills**. Per-slot server generation intervals overlapped other slots' prefills, so their0.43–5.29tok/s intervals are **not isolated decode measurements**. Output degeneration checks passed. This establishes scheduling on four short histories, not four full256K histories.

### E05 protocol corrections and isolated hardware measurements

The first warm-small test correctly failed a too-strict harness assertion: this exact server returns empty content/tokens for `n_predict=0` but records one sampled bookkeeping token (`predicted_n=1`, stop limit, generation_settings.n_predict=0). Accept only that fully evidenced exception and report sampled preparation counts separately; do not claim zero sampled tokens. The model's actual template has no generation-prefix branch, so lack of an assistant prefix is not an endpoint error. Requested effort none remains a request, not proof of no thinking.

A co-resident hardware microbench triggered the3GiB host-free guard at **2991706112bytes (~2.79GiB)** while GPU use remained below budget. The idle model shut down cleanly, no OOM; that benchmark run is invalid as a stable-environment result. Reran standalone with the model stopped, a4GiB no-swap benchmark container, six medians and GEMM output validation. See [hardware results](<experiments/inkling/hardware.json>) and [microbench source](<experiments/inkling/bench-hardware.cpp>): host-copy read+write47.552GB/s, device-copy read+write645.764GB/s, pinned H2D28.119GB/s, dense4096FP16 GEMM89.629TFLOP/s. No clocks or power profiles changed.

## E06: mixed CPU/GPU expert misses (starting functional validation)

Same E05 image/checkpoint1/context/quant/cache/microbatch; change only expert CPU-share0→0.5. This aims to reduce PCIe uploads, not a claimed speedup. Actual container env verified. The conservative3GiB host-free guard tripped during startup at **3155841024bytes (~2.94GiB)**; the server subsequently initialized healthy, showing **15.82GiB** Docker memory. Since3GiB was not a user hard requirement, current functional testing uses a **2.5GiB host-free floor plus a tighter17GiB cgroup cap, no swap**. This protects other workloads and bounds extra CPU workspace; it is not permission to consume all host RAM. VRAM protective ceiling remains18.5GiB. Warm-small retrieval is being rerun after the strict bookkeeping fix. No full-history result yet.

### E06 stopped for RAM headroom, not an output-quality verdict

During the first small warm-prefill phase the2.5GiB floor tripped at **2529677312bytes (~2.36GiB)**, GPU17533214720bytes. Closed test requests and collected a clean server exit0, no OOM. No warm-retrieval result or CPU-share speedup is established. Do not keep lowering the RAM floor to hide this; change the candidate to leave comfortable shared-host headroom.

## E07: Q3 weights plus matched backend candidates (awaiting download)

The source default now selects **UD-Q3_K_XL**, a lossy weight tradeoff explicitly requiring new quality tests, with a17GiB no-swap cgroup cap. Expected file13631778016bytes, pinned HF revision `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`, SHA256 `f72f396d1b479b14d76346df80baa449c8b1f399653bff38fa4764b359a40048`. The existing verified Q4 file is untouched. HDD write approval delayed continuation; the Q3 download began after approval and is still in progress. No inference testing occurred during that approval wait.

Matching builds are ready:

- HIP `inkling-coolify:hip-e07`, ID `sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5cab69ed18c8e645`.
- Vulkan `inkling-coolify:vulkan-e07`, ID `sha256:cd8c5c292e54fdb8edcc099fa5a97f5325a7db7ebcb6164253ccfa23ba0f3afc`. Its pinned engine asset SHA256 is `a04db2e34095f6ff391864a2aa8902f691c499d9130b201c42392e0361e14449`; Ubuntu26.04/Mesa runtime is separately pinned in [Dockerfile](<Dockerfile.inkling-vulkan>). Device detection confirmed **Vulkan0 RX7900XT RADV NAVI31**. Model offload, correctness and speed remain untested on Vulkan.

The source entrypoint checks expected model byte size before engine allocation; a Docker test with a truncated fixture passed. Source scripts/Compose syntax and **64 mocked protocol/guard tests pass**. A workspace-local Docker metadata directory avoids unnecessary writes to the user home when building subsequent images.

Coolify has been configured for the HIP E07 candidate but remains **stopped**, with public routing disabled. Runtime settings to verify after start: Q3, CPU-share0.5, CPU experts/cache1024, checkpoints1, total context1048576, slots4, microbatch16, RAM17GiB/no swap. See [candidate config](<experiments/inkling/configs/e07.json>). **Do not start it until the download job reports checksum OK.** Both current images reject incomplete artifact sizes.

Next actions after verified download: start the configured resource; inspect actual image/env/slot capacities; arm18.5GiB VRAM and3GiB host-free guards; run smoke then a short `--warm-concurrent --warm-retrieval --reuse-preparation` trial (context4096/output1024 is a safe reasoning budget). Warm preparation now strictly handles the pinned server's one-sampled/zero-emitted bookkeeping case. Each decoder must prove real `timings.cache_n` reuse, not merely post-completion `tokens_cached`. If short cache reuse fails, investigate actual checkpoint spacing/template counts before any multi-hour run.

Then compare viable HIP/Vulkan/offload candidates using identical short histories and six **reused** warm rounds, controls and actual outputs. The new `--reuse-preparation` mode prepares four histories once, retains exact slot affinity, and fails rather than silently doing cold re-prefill after cache loss. Aggregate round medians are reported separately from overall weighted throughput, and zero-output preparation never advertises a spurious million-token/sec decode rate. Only the selected candidate proceeds to half-context retrieval and four nearly-full histories, with six warm rounds reusing that single long preparation.

Public route evidence: exact release source emits SSE comment heartbeats every30s during **active streaming prefill**, but not while waiting for an initial slot/start result; nonstreaming has none. Cloudflare documents125s read limits for published Tunnel apps. Use stream:true, admit at most four requests, and prefer local/private networking for cold qualification. No custom heartbeat proxy is currently needed; real public traversal remains untested. The latest Strata and SGLang/vLLM options are ranked in the [research note](<docs/inkling-2-mini-research.md>); this repository name does not constrain backend selection.

## E07 running: verified weights, authentication and short cached retrieval

Original sequential Q3 download completed and its SHA256 check returnedOK before the range-handoff approval arrived. The parallel helper correctly detected a full file and made no handoff/rename. Its31 mocked tests pass, including permission-first safe process discovery and no-clobber publication; **no real parallel-download speedup is claimed**. All96 repository unit tests and syntax checks now pass.

Verified actual HIP image ID and env after recreation, plus17GiB memory and identical memory+swap limits. `/slots` shows four262144-token contexts. Missing/wrong inference keys both returned401. No public router labels are present; Jellyfin remains healthy. Observed idle-ready total GPU use **17076645888bytes (~15.90GiB)** and host available **7217256KiB (~6.88GiB)**. During short tests Docker reported **12.66GiB** model memory. Q3 header inventory:12,198,760,448 physical expert bytes;25,714,012,160 effective expert pass bytes;1,724,957,952 effective other-dense bytes plus318,422,016 output-head bytes. These remain byte inventories, not actual cache-miss traffic.

Chat and calculator roundtrip passed. Four distinct2019–2020-token histories were prepared in207.963s. Two warm rounds both observed four decoding slots, exact three-needle answers on every stream, server/measured prompt-count agreement and **exactly4 tokens replayed per stream**. Round diagnostic aggregate wall rates were16.344 and18.662tok/s, including replay and all generated reasoning/special tokens (2767/169.302s and2651/142.050s). These are **two diagnostics, not six-round medians**, and not a comparison against cold-prefill E04. Full histories are still pending.

### Actual thinking effort and the next performance panel

A live CPU-only template probe resolved an important API quirk: requested `none` renders effort0.9, `minimal` renders0.1, `low`0.2, `high`0.9. The earlier `none` trials therefore used the model's high/default effort and substantial reasoning; no disabled-thinking claim was made. The harness now requests **minimal** consistently in both template and chat calls, records that choice and still makes no zero-reasoning guarantee. Keep effort fixed within a history: changing the early effort header can destroy long-prefix reuse.

An eight-round minimal-effort retrieval run is in progress as a quality/cache soak. **Formal decode comparisons should use native warm essay mode with a fixed256-token output budget, verify every returned count is256, run eight rounds and report the last six after warmup.** Variable-length retrieval answers can have different straggler lengths, so their aggregate rates alone are not a clean cache-speed comparison. Use identical prompts/settings, six eligible samples and neighboring controls. The optional `--progress` reports preparation/round milestones without credentials; concurrent qualification now stops after its first failed round rather than wasting hours on a broken cache.

Startup logs warn that the1024MiB expert budget leaves some layers uncached. Next single model-parameter change to test is2048MiB, which should fit the revised GPU budget. First finish the current run, drain/stop idle, update the cache env and restart; inspect actual allocation/warnings and repeat the same controlled panel. Do not claim causality or a speed gain until measured. Vulkan remains a built, discrete-GPU-detected comparison candidate, not a validated serving backend.

Exact-release source confirms default checkpoint spacing8192 does **not** block near-end snapshots: the checkpoint predicate explicitly ORs `near_prompt_end`, forced splits retainN-4 with limit1, and even2K prompts qualify. Leave spacing unchanged. Actual4-token replay proves the intended behavior here.

Public preflight: wildcard DNS resolves. Normal curl, OpenAI/Python, AI-SDK, node and truthful qualification user agents reach the expected unconfigured404; default Python-urllib received403 at the edge. The harness now identifies itself as `inkling-qualification/1.0`. No credentials were sent in preflight. Actual authenticated public streaming still must be tested after publication; no DNS change appears necessary.

## Qualification gates (pending)

1. Verify model hash; image builds; GPU device identifies discrete card.
2. Load, verify actual per-slot context and four slots; measure host and VRAM peaks. Abort/drain on host pressure or >17 GiB inference VRAM; do not change other services.
3. Chat, reasoning, calculator tool call and tool-result round trip.
4. 50% then approximately full per-slot context retrieval (leave output room); exact needles at multiple depths, real tokenizer counts, prompt truncation disabled.
5. Four distinct long requests active simultaneously, not queued; report per-stream latency and aggregate generated tokens / total wall time.
6. Decode baseline: six samples, real token counts, cold/warm distinguished. Compare one change at a time with controls before/after.
7. Only publish best-config after full qualification. No best-config or speed ceiling exists yet.

## Final evidence: E12 qualified and public promotion verified

This append-only final record supersedes the pending/public-disabled statements above without rewriting the experiment history. The [deployment guide](<docs/inkling-2-mini-deployment.md>) contains the practical API and private reproduction recipes. The evidence establishes retrieval, cache reuse and four-way decoding, not SWE/coding parity or a universal speed ceiling.

### Qualified artifacts and actual configuration

- Serving image remains `inkling-coolify:hip-e07`, immutable ID `sha256:d0a2effe59f39b4005beb2bc911be368bb50d054a917ed0c5cab69ed18c8e645`, engine `b12588-mix-c0c3de8` HIP. Vulkan and optional `gpu-loop-experts` placement remain built/researched/unit-tested only: **not model-qualified, not enabled**.
- HDD UD-Q3_K_XL: **13631778016 bytes**, SHA256 `f72f396d1b479b14d76346df80baa449c8b1f399653bff38fa4764b359a40048`, revision `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`. Verified Q4 weights remain retained, not serving.
- Total context1048576, parallel4 → **262144 total tokens per window including system/tools/input/output**. No unified KV, fit off, no context shift, q4_0 K/V.
- CPU experts, **6656MiB GPU expert cache**, CPU-share0; microbatch1, batch128; threads6 / batch threads8; checkpoint1, load mode `none`, RAM prompt cache0.
- RAM17GiB and memory+swap17GiB mean **no extra swap**; CPU shares512. Source defaults in the [Compose definition](<../../recipes/archlinux/inkling/compose.yaml>) and [entrypoint](<scripts/serve-inkling.sh>) are now synchronized to6656/1. No application/runtime change is part of this documentation finalization.

### Four nearly-full histories: pass

The [final numeric report](<experiments/inkling/results/e12-full-four.json>) records four distinct rendered input histories of **252892, 252890, 252878, 252879 tokens**, each with8192 reply allowance and1024 reserve within a262144-token window. This is **not262144 input tokens plus output**.

All **8/8 rounds passed**, with **32 exact retrieval answers and96 exact needle values**, at approximately10/50/90% depths in each history. All server prompt counts matched the measured rendered counts. All four streams were observed **actually decoding in contiguous overlapping windows**, not merely occupying slots or prefilled together. Every near-full prefix was reused, with at most **4 tokens replayed**.

After two warmup rounds, six eligible samples gave a median **20.87305249429903 aggregate generated tok/s** in four-active-decoder windows (~5.2 mean per stream). The median **whole-batch request-wall throughput was19.95792595818956 tok/s**, not19.9579 seconds of wall latency. Both count reasoning/special tokens; the active-window rate excludes prefill and straggler tails. The earlier short ~1K panel's27.803 versus17.799 baseline is **not the full-context rate**.

Cold full preparation took **47845.8599 seconds =13.29 hours**, around21 prompt tok/s. Massive cold histories take **hours**; normal cached turns reuse the prefix. Keep concurrency≤4 and effort constant. Empirical template mapping remains `none`→0.9, `minimal`→0.1, not zero thinking; requests should use both `reasoning_effort:"minimal"` and `chat_template_kwargs:{"reasoning_effort":"minimal"}`, with `cache_prompt:true` and public `stream:true`.

Long-qualification peak total GPU usage was **17.706GiB**, minimum host available **13.102GiB**, with **0 guard breaches**. The guard used an **18.5GiB total GPU-used cap /3GiB host-available floor**, not a container GPU quota; old17GiB experimental GPU ceilings are historical. Other workloads can change these figures. Jellyfin remained healthy with an eight-day uptime; old Strata was untouched.

### Post-promotion public route: pass

The live endpoint is **https://inkling.ash-siddiqui.com/v1**, model `inkling-2-mini`. Post-promotion checks verified TLS, correct model, **401 for missing and wrong keys**, structured chat and calculator `19+23` tool/result roundtrip returning42. Only **required-string single-tool choice** was validated; named-tool-choice objects are unsupported in this fork. No vision/draft/speculative-decoding claim is made.

Public SSE cold prefill used **8146 prompt tokens**, took **386.493 seconds wall**, first semantic text at **384.98 seconds**, and received **12 comment heartbeats about30 seconds apart before text**, then `[DONE]`; the server reported32 generated tokens. Cloudflare traversal beyond125 seconds worked **without an added heartbeat proxy**. Public HTTPS clients must stream for long prefills and allow adequate timeouts. A fifth queued request is **not qualified**; initial slot waiting is not proven heartbeat-protected.

Private `127.0.0.1:18080` remains a **host-only diagnostic port, not LAN access**. Secrets are operator-provided, not published here. Docker restart policy remains **`unless-stopped`**. The qualification guard job was **stopped after the final check**, not promised as a production daemon. The [guard helper](<scripts/watch-inkling.py>) may run separately: it binds an immutable container ID, must be rearmed after recreation, and must not hardcode a historical ID. A SIGTERM is only a shutdown request; verify exit and follow up only while idle.

## Strata's own Inkling support: reviewed, not migrated

Strata v0.2.20 (engine `strata-inkling` 0.1.66, tag `a34979fc`) now ships real Mini support and a gfx1100 HIP asset, so the earlier "no verified Mini port" note no longer applies. Source review in the [Strata update note](<docs/strata-inkling-update.md>) found two blockers for an immediate swap on this discrete card: HIP host-KV is explicitly disabled in the planner (FP16/FP8 device KV only), and four 262144-token caches alone need 16GiB FP8/32GiB FP16 before weights. `--max-context` is per slot there, unlike llama.cpp's divided total. DSpark speculation also requires one active request, and its fused path wants all experts GPU-resident.

Decision: **keep the qualified llama.cpp HIP deployment** (four windows, four real decoders, measured rates above). A Strata A/B would be a separate, pre-registered experiment with its own memory and correctness gates; it is not a drop-in improvement. No runtime, endpoint or configuration changed for this review.

## E13: Strata engine cross-test — measured, not adopted

Strata v0.2.20 ships a real Mini engine, so it was benchmarked on this card instead of being ruled out on paper. Both runs used `strata launch` on the host (outside Coolify), SQ-10, `k8v4` KV and the built-in DSpark, with the Coolify service stopped so the GPU was free. Results: [host benchmarks](<experiments/inkling/results/e13-strata-host-benchmarks.json>).

| Configuration | Workers | Context/window | Verified input | Peak VRAM | Prefill | Decode/stream |
| --- | --- | --- | --- | --- | --- | --- |
| llama.cpp Q3 (qualified) | 4 | 262144 | 252892 | 17.71 GiB | 21 tok/s | 5.2 tok/s |
| Strata, experts in RAM | 2 | 131072 | 112478 | 16.30 GiB | 225 tok/s | 3.7 tok/s |
| Strata, experts on GPU | 2 | 65536 | 56217 | 18.23 GiB | 1292 tok/s | 29.6 tok/s |

Two 128K windows with GPU-resident experts **thrash**: VRAM reached 19.19 GiB and both slots stalled for over forty minutes, so that combination was abandoned rather than reported as a result. Two 64K windows with the same experts pass, and two 128K windows pass only after moving experts to system RAM.

What Strata does well is unmistakable: **prefill is 10-60x faster** and short-context decode reached **97.7 tok/s aggregate** across two truly parallel streams (both started within 0.27 s). DSpark does not help two decoders, because it only engages with one active request.

What it cannot do here is hold four 256K windows. On a 20 GiB card the choice is two workers at 64K with speed, or two workers at 128K with experts in RAM. Neither replaces the qualified four-window llama.cpp deployment, which was restored and publicly verified (`restored ok`, all four slots at 262144). Strata would become interesting on a 32 GiB card, where four 128K windows and GPU-resident experts could coexist.

## E14: performance window — UB1 vs UB4, UB16 failure, synthetic screens (in progress)

**Status `in_progress`; `64k: pending`; current production restoration: `pending`.** This run held image/engine, Q3 file, 6656 MiB cache, CPU share0, 17g resources, total context1048576 and parallel4 constant, changing only `UBATCH_SIZE` 1→4. Actual slots were4×262144; structured chat and calculator `19+23` tool roundtrip passed. No final64K result and no production-restored claim.

HTTP screen: short832+256 samples2 gave median TTFT41.943→18.897s, prefill19.913→44.428tok/s and decode21.777→21.208tok/s (no proven gain). Medium6420+256 sample1 gave TTFT319.726→140.007s, prefill20.090→45.914tok/s, wall331.643→151.492s and decode21.214→21.976. One cold four-request batch (actual inputs844/835/840/847,256 out each,1024 total) moved request-wall throughput5.117→10.170tok/s and wall200.106→100.684s. That is request-wall, not active-window, throughput; do not compare it directly to20.873 or27.803. Peak VRAM17.3957/17.4286GiB, host minimum19.0237/18.5939GiB,0 guard breaches. Startup values are `startup_seconds_uncontrolled_cache`; the old `startup_seconds_warm_filesystem` name overstates cache control and is not an HDD/NVMe engine-load A/B. The short/medium panels are descriptive, not qualification or SLA.

UB16 failed startup (`RestartCount=1`, `OOMKilled=false`): the log shows allocating4314.91MiB (~4.214GiB) on device0, cudaMalloc out of memory, then graph_reserve failing compute pp buffers. An initial five-minute readiness failure and a bounded retry reproduced it. This is GPU VRAM, not host RAM; no UB16 throughput value exists. Baseline UB1 remains authoritative and unchanged; UB4 is not promoted and has no Coolify target.

Native SQ10 synthetic (engine0.1.66 source2e87c08db18a, actual fp8 KV,32768-token slot,1024+256,8.6GiB GPU experts,0 RAM experts,3072MiB reserve) measured P1 off1894.2/67.9, P1 auto1937.8/87.8 and P4 plain1517.2/129.7 aggregate (32.4/slot) prefill/decode. Draft auto was a request, not proven Beam; there is no semantic-quality proof. The 4×32K filled case measured prefill347.7 aggregate tok/s in374.07s and decode73.8 aggregate (18.4/slot) in13.88s, with14.5567GiB VRAM,29.8001GiB host minimum and0 breaches: synthetic allocation/throughput only, no full-context retrieval/tool/coding qualification. The 64K case remains pending.

Storage reads were HDD137.374MiB/s and NVMe5409.710MiB/s (~39.38x) for2×1GiB O_DIRECT, not engine-load speed. SQ10 was verified and staged to NVMe at10471526400bytes/SHA`ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934`; the HDD cache remains and no cleanup was needed. Next: qualify UB4 on four full256K windows before promotion; treat a fast Strata smaller-context path as separate work needing an HTTP wrapper and semantic tests; keep staging and defer RAM purchases. See [performance findings](<../../docs/inkling-performance.md>), [config](<configs/e14.json>) and [result](<results/e14-performance-screen.json>).

### E14 final tail — complete with negative cases

This final record supersedes the E14 pending status above. The window ended2026-11-23T17:45:25.216705UTC after3170.4946s (52m50.5s) from the original start, with `restored:true`. The 64K trial was stopped intentionally at its seven-minute screen budget after420.32998s (`RestartCount0`, running, `OOMKilledfalse`); it has no completed bench summary, `throughput:null` and `capacity_proved:false`. It is not an OOM and not evidence of full-window completion; no64K throughput value exists. The initial/follow-up CLI exits1 were the recorded GPU-startup-failure and64K-budget-stop outcomes, not restoration failures. Public post-check at2026-11-23T17:46:54Z passed: production healthy on the immutable UB1 image with `UBATCH_SIZE=1`, `PARALLEL=4`, `TOTAL_CONTEXT=1048576`; missing/wrong keys401; redirects0; authenticated models200 for `inkling-2-mini`; arithmetic42; trial containers0; Jellyfin healthy;30 unrelated IDs stable; one sentinel ID changed (cause not asserted, not targeted);0 unrelated mutations requested; HDD SQ10 source retained. Result status is `complete` with completion `completed-with-negative-cases`; UB4 and the Strata candidates remain **not promoted**. See the [performance findings](<../../docs/inkling-performance.md>) and [recorded post-verification evidence](<results/e14-performance-screen.json>).
