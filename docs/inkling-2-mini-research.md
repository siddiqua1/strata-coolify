# Inkling 2 Mini: four 256K agents on the existing AMD host

**Live-budget clarification:** after this source investigation the user clarified that17GiB GPU use is **not a strict limit**. The3GiB reserve used in the original arithmetic below is conservative context from the old deployment, not a new user hard requirement. Current experiments initially protect18.5GiB total GPU-used (~1.5GiB nominal headroom); preserve other services and measure actual peaks. See the [live qualification log](<experiments/inkling/PLAN.md>) rather than treating this research snapshot as deployment status.

Research snapshot: **2026-11-21**. Target: RX 7900 XT 20GB (`gfx1100`), Ryzen 9800X3D, 48GB RAM, Jellyfin sharing the card with **3072MiB reserved**. Priority is **four simultaneous independent 262,144-token contexts**, then decode throughput. Context includes prompt, reasoning, tool history and generated output; 262,144 input tokens plus an answer would need a larger slot. This is a source-based feasibility assessment, **not a measured deployment or speed benchmark**.

## Decision

**Worth a staged llama.cpp/Unsloth experiment; not an established drop-in replacement meeting the goal.** Four full contexts require substantial CPU memory or CPU-resident model weights even with aggressive KV quantization. The important blockers are cache/compute allocation on the exact AMD build, correct looped-model conversion, sufficient *currently available* RAM, and validated four-slot correctness—not the advertised 1M model window. Do not infer RX 7900 XT performance from NVIDIA/Apple demonstrations.

Read the repository's [root README](<README.md>): the current Strata deployment is a different model/runtime, configured for two 128K slots and a 3GiB Jellyfin reserve. Its measurements do not establish Inkling speed or memory. In particular, its 34.4GiB host footprint and approximately 2GiB `MemAvailable` while loaded mean the existing model cannot simply remain loaded alongside this experiment. The coordinating agent reports a newer live snapshot of about 19GiB `MemAvailable`, 4GiB swap already full, and about 20GiB free GPU memory; that is **less** than total installed RAM, and free VRAM is not permission to consume Jellyfin's reserve. Those live figures are reported context, not measurements performed by this research note.

## 1. What was actually released

The [Thinking Machines model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/README.md) dates release to **November 20, 2026**, licenses it Apache-2.0, specifies text/image input and text output, and describes a roughly 20GB mixed NVFP4/MXFP8 checkpoint. It recommends 32GB or more VRAM for other GPUs/platforms; this is not a promise that the original checkpoint fits this 20GB card at long context. The card lists 26.4B total, 3.4B active before extra passes, **5.4B effective active** with three passes. Its local-runtime support is explicitly new and hardware-dependent.

The authoritative [HF configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/config.json) contains:

| Property | Value |
| --- | --- |
| Architecture / text model type | `Inkling2LoopForConditionalGeneration` / `inkling2_loop_text` |
| Maximum model context | 1,048,576 tokens |
| Hidden size / physical decoder layers | 2304 / 24 |
| Query heads / KV heads / head dimension | 24 / **8 / 128** |
| Local attention | 20 physical layers, sliding window **1024** |
| Global attention | Physical layers **5, 11, 17, 23** (zero-based) |
| Loop | Layers **6–17 inclusive**, three passes, fixed (`is_varloop: false`) |
| Experts | 128, top-8, no shared experts |
| Drafter | Separate 3-layer DSpark block drafter, block size 8 |

HF source revision `ed40e7da625f594fc9c4990f5f66be24873c22d7` was obtained from the [first-party model API](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini). A 1M single-sequence training window is **not** a memory guarantee for four 256K sequences.

## 2. KV memory: looping shares weights, not caches

The official [llama.cpp loop implementation at support commit `29b52d3`](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/models/inkling2-loop.cpp) expands 24 physical layers into **48 cache slots** and explicitly states: “each cache slot keeps its own KV and conv state.” Layers 11 and 17 are global and each runs three times. Thus:

- Global cache layers: `2 outside core + 2 inside core × 3 = 8`.
- Local cache layers: `10 outside core + 10 inside core × 3 = 40`.
- Each K or V row: `8 KV heads × 128 = 1024` elements, **not** `hidden_size / query_heads`.

For `S=4`, `N=262144`, `W=1024`, and bytes per element `bK,bV`, the **logical steady-state KV payload** is:

```text
M = S × (8 × N + 40 × W) × 1024 × (bK + bV)
```

These are independently derived byte calculations from the config and runtime cache model, not measured allocations:

| K / V cache | Actual storage per element | Global, one 256K sequence | Global, four sequences | Local, four sequences (minimum) | Four-sequence KV minimum |
| --- | --- | ---: | ---: | ---: | ---: |
| F16 / F16 | 2 / 2 bytes | 8GiB | **32GiB** | 0.625GiB | **32.625GiB** |
| Q8_0 / Q8_0 | 34/32 bytes each | 4.25GiB | **17GiB** | 0.332GiB | **17.332GiB** |
| Q8_0 / Q4_0 | 34/32 and 18/32 | 3.25GiB | **13GiB** | 0.254GiB | **13.254GiB** |
| Q4_0 / Q4_0 | 18/32 bytes each | 2.25GiB | **9GiB** | 0.176GiB | **9.176GiB** |

Q8_0 and Q4_0 block scales are included: the [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/ggml/src/ggml-common.h) store 32 values in 34 and 18 bytes respectively. Calling Q8 “half of F16” or Q4 “one quarter” understates their payload. Quant rows above describe storage arithmetic, **not validated quality or acceptance on the selected binary**.

### Real allocation is larger

The [SWA cache allocator](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/llama-kv-cache-iswa.cpp) uses:

```text
size_swa = PAD256(min(size_base,
                     1024 × (unified ? n_seq_max : 1) + n_ubatch))
```

With non-unified streams, four slots and `n_ubatch=128`, SWA reserves 1280 cells per stream rather than the logical 1024: F16 total KV becomes **32.78125GiB**, Q8/Q8 approximately **17.415GiB**, Q4/Q4 approximately **9.220GiB**. With a unified cache the SWA capacity is pooled and padded differently (4352 cells for those inputs). Check the selected fork's startup logs rather than assuming identical stream defaults. **Do not enable `--swa-full`:** it expands all 40 local caches to the full context, making F16 KV approximately **192GiB** for four independent full contexts.

There is also a per-sequence convolution state for all 48 applications. The [attention implementation](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/models/inkling2.cpp) defines `(2×1024 + 2×2304) × (4−1) = 19968` floats per layer; one F32 state copy for 48 layers × four sequences is about **14.625MiB**, before rollback snapshots, allocation padding and metadata. The [hybrid-memory construction](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/llama-model.cpp) uses F32 recurrent storage in addition to the configurable attention cache.

None of these KV totals includes model tensors, CPU/GPU duplication or staging, logits, attention masks and relative-position bias, graph/workspace, driver allocation, optional vision/drafter, OS/other containers or Jellyfin. Prefix sharing can save memory only for *actually identical cached prefixes*; it is not a capacity plan for four independent agents.

### Why the apparent VRAM fit is misleading

Use approximately **17GiB available to the LLM** as a conservative planning budget (20GiB minus 3GiB reserve); confirm actual byte units and driver overhead on the card. [Unsloth's model-specific guide](https://unsloth.ai/docs/models/inkling-2-mini.md) gives decimal file sizes: UD-Q4_K_XL **17.63GB ≈16.42GiB**, UD-Q3_K_XL **13.63GB ≈12.69GiB**, UD-IQ3_XXS **11.66GB ≈10.86GiB**, UD-IQ2_XXS **8.49GB ≈7.91GiB**, UD-IQ1_S **7.76GB ≈7.23GiB**. Disk size is only a first weight-payload approximation.

- Q4_K_XL weights plus Q4/Q4 four-context KV already total **25.60GiB minimum**, excluding all overhead: not GPU-resident within the reserve.
- IQ2_XXS plus Q4/Q4 KV totals **17.08GiB minimum**—already beyond a 17GiB budget and with no workspace. IQ1_S totals about **16.40GiB minimum**, still not a credible safe full-GPU plan with Jellyfin and long-context attention scratch.
- F16 CPU KV needs roughly 32.8GiB before host overhead; **19GiB currently available cannot satisfy it**. Q8 CPU KV at about 17.4GiB leaves very little of that snapshot for CPU weights/staging/graphs; Q4 CPU KV at about 9.2GiB leaves more headroom but requires quality and kernel validation.
- Moving most weights to RAM and placing quantized KV on GPU is another *experiment*, not free memory: all CPU-resident weights and file-cache residency compete with existing services. Do not add total RAM to VRAM as though they were a unified-memory device.

## 3. Conversion and runtime support traps

### Mainline support exists, but the release-day scale fix matters

Official llama.cpp [PR #32694](https://github.com/ggml-org/llama.cpp/pull/32694), merged as `29b52d398b294509746ec0a3f28948a3107c0213`, adds Mini's `inkling2_loop` architecture. **That commit alone is not a safe pin for NVFP4-preserving Unsloth files.** [PR #32704](https://github.com/ggml-org/llama.cpp/pull/32704) was still open when checked; its head is `2a28df0f9bd55c4975b6bffb35229a6020720f13`. Its bug report says the second/third passes lose expert scales, producing perplexity about 130 rather than 7.65. The [Unsloth mainline README](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/ae9327c5fbc7333116ba32eee78bb5d2bbefae4f/Mainline_Support/README.md) explicitly warns of gibberish until that fix. The PR notes ordinary GGML quants are unaffected by this particular scale bug; do not assume a dynamic filename means no original NVFP4 tensors remain.

**Two incompatible GGUF layouts:** root Unsloth files use the fork's looped `inkling2` layout; the `Mainline_Support` files contain the same tensor bytes with mainline `inkling2_loop` names/metadata and deliberately use the `.gguf_file` suffix. Match files to engine; changing a filename alone does not convert layout. Mainline requires the scale fix for the relevant tensors. Mainline DSpark support is separately pending/not tested with these mainline-layout files, per that README.

The credible initial AMD binary is Unsloth's documented [release `b12588-mix-c0c3de8`](https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8), using **root** GGUFs. Its [release API](https://api.github.com/repos/unslothai/llama.cpp/releases/tags/b12588-mix-c0c3de8) confirms:

```text
app-b12588-mix-c0c3de8-linux-x64-rocm-gfx110X.tar.gz
sha256:e285fda47a14612eb01a0bf9bd759ab0d198c086189676077cb7bb99f918fe3e
```

The release also includes a [combined source archive identifying generated commit `883286076efe5b85fddb31d9cc7035a6b698ba9b`](https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz), SHA-256 `92ee8439f9ae51a40f15c168ac64e1d657bf8b08d301c96f8fb2d58625573607` per the release API. A delegated source check read that exact archive in memory. Direct raw GitHub URLs for the generated commit returned 404: use the **release source archive**, not a similarly named moving branch or the release tag's different Git tree, to reproduce/check the combined build. Pin GGUF revision **`ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`**, obtained from the [Unsloth HF API](https://huggingface.co/api/models/unsloth/Inkling-2-Mini-GGUF), and record each downloaded file's hash.

### Weight quantization is not KV quantization

Unsloth's [model-specific quantization analysis](https://unsloth.ai/docs/models/inkling-2-mini.md) calls UD-Q8_K_XL “full precision”: it preserves the **already quantized original NVFP4 experts**, upcasting remaining MXFP8 weights to BF16. This does **not** mean a pristine all-BF16 original. UD-Q4_K_XL similarly retains the relevant original experts while converting MXFP8 weights to Q8_0. Reported mean KLD/top-token agreement concern their evaluation distribution, **not** 256K tool reliability or task accuracy. Additional low-bit re-quantization can reduce memory but needs the intended coding/tool test suite.

The [generic Unsloth GGUF export docs](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf.md) document `save_pretrained_gguf`, merged-16-bit export, and manual `convert_hf_to_gguf.py`. They are **not a guarantee** that any older converter handles this looped mixed-precision checkpoint. Follow the model-specific requirement for loop support and per-expert NVFP4 scales, preserve the embedded chat template/EOS, and prefer published correctly matched GGUFs for the first test. A full 26.4B BF16 expansion alone is about 52.8GB decimal before conversion overhead, unsuitable as an assumed in-RAM conversion procedure on this 48GB shared host.

### KV quantization: allowed knobs do not prove the optimized path

[llama.cpp context code](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/llama-context.cpp) rejects a quantized **V** cache if Flash Attention resolves disabled. Explicitly disabling FA is therefore not a valid fallback for Q8/Q4 V. Hybrid SWA memory forwards requested K/V types; the arithmetic above is not based on an assumed Inkling-specific ban on quantization.

However, Unsloth's [banded relative-bias implementation carried by the release](https://github.com/unslothai/llama.cpp/blob/523e46559b1e4a538e8c4e6c40d4de3b59fb8bd4/src/models/inkling2.cpp) selects its optimized banded path only for **F32/F16/BF16 K and V**, head dimension 64/128, position-contiguous cache, supported backend, and a suitable mask; small microbatches (at most 32 tokens) stay dense. **Q8/Q4 K or V bypasses that banded path**, falling back to dense/chunked relative-position bias plus normal attention. This is a performance/workspace caveat, not proof that quantized KV cannot run. The exact release source archive independently confirms `ggml/src/ggml-cuda/fattn-banded.cu` accepts only F32/F16/BF16 K/V/relative-bias tensors (lines 837–865); the shared CUDA/HIP backend delegates to that check. Its Vulkan backend has no banded-op support case. A published Vulkan binary therefore does not establish GPU acceleration for this particular optimized operator.

Dense relative bias scales as approximately `n_kv × query_tokens × 24 heads × 4 bytes`: even one 262144-token cache with 128 query tokens means **3GiB for one such tensor** before chunking/reuse. A unified 1,048,576-cell cache can increase that dimension. The fork includes query-row chunking, but exact graph peak needs startup and long-prefill measurement. Small contexts or four short chat requests do not validate four full-context admission.

## 4. AMD and alternative-backend compatibility

- **HIP/ROCm:** official [llama.cpp build docs](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/docs/build.md#hip) identify `gfx1100` for RX 7900 XT/XTX/GRE and use `-DGGML_HIP=ON -DGPU_TARGETS=gfx1100`. Unsloth explicitly publishes the `gfx110X` build above. This establishes a credible build route, **not measured Mini correctness/throughput at the requested load**. Do not use a CUDA-only binary or assume native Blackwell NVFP4 arithmetic on RDNA3.
- **Vulkan:** also an official llama.cpp backend (`-DGGML_VULKAN=ON`), and Unsloth publishes Vulkan binaries. It is a fallback to test, not guaranteed to match HIP operator coverage, quant-cache combinations or performance. For the unsupported custom banded operator, the model's capability probe selects its conventional dense attention graph; lack of that custom Vulkan operator does **not by itself** prove CPU execution of all attention. Detect actual operator placement/fallback in logs.
- **vLLM:** the [official Mini recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) advertises a `vLLM 0.35.0+nightly` route but explicitly says use **`vllm/vllm-openai:inkling-2-mini` until support enters a release**. Its verified hardware is NVIDIA Blackwell/Hopper/DGX Spark. This does not establish RX 7900 XT/ROCm compatibility with this mixed NVFP4/MXFP8 looped architecture. Generic vLLM AMD support, or support for non-looped Inkling 2 Small, is not evidence for Mini. **No verified AMD Mini vLLM command or stable release pin was established here.** Do not choose it for this host on the strength of the model card's general framework list.

Fresh alternative-backend check (2026-11-21): the [official SGLang Mini cookbook](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.md) **does support AMD MI350X/MI355X (`gfx950`)**, using `lmsysorg/sglang:inkling-2-mini-mi35x`, Triton attention, and `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`. It explicitly states **other ROCm GPUs refuse at launch**. Mini support is not yet in a release: use [PR #51926](https://github.com/sgl-project/sglang/pull/51926) or the dedicated images. This is AMD support, but **not RX 7900 XT (`gfx1100`) support**; it does not supply a no-port alternative for this host. NVIDIA desktop examples cannot establish otherwise, nor do variable-loop/shared-cache experimental options preserve the original model's fixed-loop semantics automatically.

The fresh [vLLM Inkling2 module](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/__init__.py) routes implementation classes into `nvidia/`; its [kernel selector](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/ops/__init__.py) describes Blackwell kernels and Hopper replacements. Together with the Mini recipe's NVIDIA matrix, this reinforces the absence of an established Mini/RDNA3 serving recipe; older Inkling ROCm support is a different implementation/model family.

### Ranked options after checking newer releases

1. **Continue the pinned Unsloth HIP route first.** It already supplies the model layout, AMD backend and expert offload/cache facilities required by this investigation. Tune bounded expert-cache CPU share and checkpoint count before changing engines; performance must remain measured on this host. This ranking is based on compatibility and integration risk, not an unmeasured speed comparison.
2. **Controlled Unsloth Vulkan A/B:** the same `b12588-mix-c0c3de8` release publishes `app-b12588-mix-c0c3de8-linux-x64-vulkan.tar.gz`, 32,768,594 bytes, SHA-256 **`a04db2e34095f6ff391864a2aa8902f691c499d9130b201c42392e0361e14449`** ([asset metadata](https://api.github.com/repos/unslothai/llama.cpp/releases/assets/773704355)). Use the same pinned root GGUF and diagnostic server flags in a separate test, changing only the backend initially. Retained NVFP4 experts are **not categorically unsupported**: the exact release source contains `mul_mat_vec_id_nvfp4_f32`, NVFP4 dequant/get-rows pipelines, and indexed-matmul support for `GGML_TYPE_NVFP4` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:3444,3512,3542,16701–16769`). Device pipeline/shared-memory availability, activation precision and tensor layouts still gate offload. Verify actual placement and parity; neither Vulkan NVFP4 kernels nor a published binary proves faster prefill/decode or a safe four-context fit.
3. **Strata upgrade is not an Inkling solution.** A fresh [latest-release check](https://api.github.com/repos/Niko1221/Strata/releases/latest) found [Strata v0.2.17](https://github.com/Niko1221/Strata/releases/tag/v0.2.17), published November 20 with engine 0.1.63, newer than this repository's 0.2.10. However, its [release-pinned GGUF model-family registry](https://github.com/Niko1221/Strata/blob/v0.2.17/engine/include/strata/artifact/model_family.hpp) recognizes `qwen4exp` and `qwen35moe`; `inkling2`/`inkling2_loop` return Unknown. New RX7900 optimization fixes do **not** add Inkling's architecture. No supported Mini launch recipe exists in that checked release; porting it is not a configuration change.
4. **SGLang/vLLM are not established no-port RDNA3 alternatives.** SGLang's Mini-specific AMD path explicitly restricts gfx950; vLLM's checked Mini route is NVIDIA-oriented. Their serving/batching capabilities and NVIDIA/Instinct results must not be extrapolated to RX7900XT. Revisit only when a Mini-specific gfx1100 implementation and compatible mixed-precision kernels are published and validated.

**Bottom line:** no fresh primary source established a different backend that already meets four independent 256K contexts on this RX7900XT without porting or further validation. Vulkan is the nearest controlled alternative, not an advertised cure for HIP throughput.

## 5. Credible commands to investigate (not execution results)

Do not run these while the current model occupies the memory budget. Keep the test bound to localhost and separate from production. The root-layout fork route avoids the known unfixed mainline-layout scale issue. The following paths are illustrative and are **not files created by this note**.

```sh
# Download published AMD binary, verify before extraction/execution.
REL=b12588-mix-c0c3de8
ASSET=app-${REL}-linux-x64-rocm-gfx110X.tar.gz
curl -fL -o "$ASSET" "https://github.com/unslothai/llama.cpp/releases/download/${REL}/${ASSET}"
printf '%s  %s\n' e285fda47a14612eb01a0bf9bd759ab0d198c086189676077cb7bb99f918fe3e "$ASSET" | sha256sum -c -
mkdir -p inkling-engine
tar -xzf "$ASSET" -C inkling-engine
./inkling-engine/llama-server --version
./inkling-engine/llama-server --help

# Use an already installed/pinned compatible huggingface_hub CLI.
hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --revision ae9327c5fbc7333116ba32eee78bb5d2bbefae4f \
  --local-dir Inkling-2-Mini-GGUF
```

**Preferred diagnostic shape, not a safe-fit promise:** after a short-context one-slot smoke test, investigate **GPU-resident Q4 KV with CPU MoE experts and a bounded GPU expert cache**, preserving GPU attention. The coordinating agent verified these flags in the pinned binary and is evaluating this shape separately; this note does not claim its result:

```sh
./inkling-engine/llama-server \
  --model Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --jinja --ctx-size 1048576 --parallel 4 --fit off \
  --n-gpu-layers 99 --cpu-moe --moe-cache-mib 2048 \
  --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on \
  --batch-size 128 --ubatch-size 32 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port 8081
```

A **conditional** budget is about 9.22GiB GPU KV + approximately 2GiB shared GPU weights + 2GiB expert cache, leaving approximately 3.8GiB of a 17GiB GPU budget for graph/bias/staging/driver allocation. If CPU expert residency is about 14GiB, it can nominally fit the reported 19GiB available RAM, but these weight splits and graph peaks must come from the actual loader—not the GGUF file-size sum. At `ubatch=32`, one dense 262144-cell relative-bias tensor is approximately 0.75GiB; multiple live tensors and unified-cache dimensions can change the peak. This is a stronger candidate than moving all attention to the CPU, **not a validated capacity or speed claim**. In the exact release source archive, `src/llama-moe-cache.cpp` caches expert tensors already backed by host weight buffers, allocates device banks separately, and reports GPU cache and host slot-map memory separately (lines 314–344, 555–582, 1025–1033). Therefore a 2048MiB GPU expert cache is **additional to**, not a replacement for, host-resident expert weights; bookkeeping is not another full expert-weight copy. Matching layouts can share device banks, but a loop-specific deduplication guarantee was not established in this check. Neither host weights nor KV should be naively multiplied together by the same looping factor: weights are shared, KV applications are not.

Fallback diagnostic: omit `--cpu-moe --moe-cache-mib 2048` and add `--no-kv-offload` to put quantized KV on CPU, then tune GPU weight offload downward. Check the exact binary's logs: `--no-kv-offload` changes compute placement as well as cache location in relevant paths. Q8 CPU KV needs about 17.4GiB before other host allocations; F16 needs about 32.8GiB and cannot fit the current available-memory snapshot.

The [context implementation](https://github.com/ggml-org/llama.cpp/blob/29b52d398b294509746ec0a3f28948a3107c0213/src/llama-context.cpp) divides a non-unified context pool across `n_seq_max`: **`--ctx-size 262144 --parallel 4` is only 64K each** in that configuration. The 1,048,576 total above targets four 262,144 slots. Inspect `n_ctx_seq` and the four server slot capacities; unified-cache semantics differ. Do not let memory auto-fitting silently reduce the required context/parallelism or overrun the Jellyfin budget. Lower `--n-gpu-layers` if necessary and measure CPU/GPU memory; 99 is a request for all layers, not a fit assertion. Q8/Q8 CPU KV is a less aggressive quality baseline if host memory can be freed; F16 CPU KV requires freeing substantially more than the reported 19GiB available.

For an upstream-only build, the source-level candidate is support commit `29b52d3` **plus PR #32704**, pinning the checked PR head rather than its moving ref; use **mainline-layout** GGUFs. The documented AMD build substitution is:

```sh
# In a separate clone checked out to the reviewed/fixed revision:
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 8 --target llama-server
```

This is an **unmerged-fix evaluation route**, not a recommendation to use unfixed `29b52d3`, not a tested production pin, and not DSpark-enabled mainline support.

### HDD-backed CPU experts: cold-request diagnostic

The exact [release source archive](https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz) warns about **CPU tensor overrides with mmap**, recommending consideration of `--load-mode none` (`src/llama-model-loader.cpp:1346–1352`). This is a configuration warning, **not detection of a deadlock or storage bottleneck**.

- The cache reads routed IDs and synchronizes the GPU, then uploads misses from original host expert pointers (`src/llama-moe-cache.cpp:805–847`). Cold HDD-backed pages can plausibly stall uploads with low GPU/CPU utilization; a 2GiB cache does not remove first-use reads of selected experts.
- mmap is not necessarily cold: Linux population/prefetch is attempted, excludes lazy ranges, and additional nonlazy population is conditional on an estimated RAM budget (`src/llama-mmap.cpp:709–746`; `src/llama-model-loader.cpp:1546–1601`). Inspect population logs and major-fault/process-I/O counters before blaming mmap.
- `--load-mode none` eagerly reads host weights into allocated host buffers via `read_raw` instead of attaching mapped storage (`src/llama-model-loader.cpp:1900–1943`). It does **not** expand those quantized experts to BF16 in this path, and is **not** the same as `mlock`. Budget resident weights, loader staging and potentially overlapping reclaimable file cache; anonymous buffers are not free headroom.
- Conditional CUDA/HIP host registration exists (`ggml/src/ggml-cuda/ggml-cuda.cu:6230–6244`), but source inspection alone does not establish registration of the actual selected expert buffer.

For a stalled first microbatch, capture disk latency, process `read_bytes`, major-fault deltas and thread wait states; low GPU utilization and zero reported processed prompt tokens alone do not establish the cause. After a timeout-controlled request has completed/drained, test `--load-mode none` as a controlled A/B if resident host weights plus overhead fit. It is a source-supported diagnostic option, **not a confirmed fix or measured speed improvement**.

### Warm multi-turn reuse needs bounded checkpoints

The exact release source distinguishes **active-slot prefix reuse**, **per-slot partial-state checkpoints**, and the separate **RAM prompt cache**. Setting `--cache-ram 0` does not disable per-slot checkpoints, nor does `--ctx-checkpoints 0` universally disable active-prefix reuse.

- For hybrid models, `n_swa_reuse=0` because the minimum retained position is the recurrent/convolution state position, not merely the SWA window (`tools/server/server-context.cpp:1462–1465`). The reuse scheduler accepts suitable live state, otherwise searches older checkpoints, and resets `n_past=0` if neither is usable (`tools/server/server-slot-sched.cpp:13–55`). The server explicitly logs full prompt reprocessing in that case (`server-context.cpp:4240–4242`).
- **Strict append-only token continuations can stay warm with zero checkpoints.** Rewritten/trimmed template suffixes, earlier edits, and identical-prompt replay can need an older state. Ordinary global KV history is insufficient to reconstruct that state. Partial recurrent rollback is limited to available last-microbatch snapshots (`src/llama-memory-recurrent.cpp:198–217`).
- **Identical-prompt prefill-only → decode is not an all-token reuse guarantee.** The scheduler accounts for re-evaluating the last token, and the server insists on evaluating at least one token to obtain logits (`server-context.cpp:4263–4267`). No special `n_predict=0` guarantee preserving reusable last-token logits was established. With zero checkpoints, this qualification strategy can accidentally trigger a complete re-prefill.
- With checkpoints enabled, prompt processing deliberately splits at **`4 + n_ubatch`** and **4** tokens before the end, saving checkpoints **before** the next batch decode (`server-context.cpp:4463–4469,4540–4543`). **One checkpoint per slot** can therefore retain a near-end state and support identical-prompt replay by reprocessing a small tail; it cannot guarantee reuse after arbitrary earlier edits. Two checkpoints retain more rollback coverage. Verify actual checkpoint positions and cached-token counts rather than assuming the last checkpoint suffices.
- Each checkpoint uses `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` (`server-context.cpp:2727–2730`). Serialization includes SWA and recurrent state, while non-SWA/global KV is skipped (`src/llama-memory-hybrid-iswa.cpp:196–199`; `src/llama-kv-cache-iswa.cpp:257–260`; `src/llama-kv-cache.cpp:2316–2318`). Thus cost is **not another complete 256K global cache**, but SWA/conv state, metadata, and optional draft/speculative state. It is saved state memory in addition to live GPU caches; measure actual `size = … MiB` checkpoint logs (`server-context.cpp:2734–2737`) and host/device peaks. Four slots × one checkpoint bounds the count, not the exact bytes.

Source defaults are **32 checkpoints per slot**, ordinary minimum spacing 8192, and an independent 8192MiB RAM prompt cache (`common/common.h:678–681`). With tight host headroom, do **not** restore those defaults blindly. For the four-agent target, test `--cache-ram 0 --ctx-checkpoints 1` first (or two if measured headroom permits), keep stable prompts and explicit slot affinity for qualification, and confirm four distinct warmed histories remain reusable. Prefill-only/identical-prompt tests should document tail reprocessing; they must not quietly count a new full prefill as warm decode.

### Public Cloudflare Tunnel: active-prefill heartbeats exist, queued waits differ

The exact [pinned release source archive](https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz) **does emit real SSE heartbeat bytes during an active streaming prefill**, before the first generated token. Do not confuse internal polling with this separate network heartbeat path:

- `/v1/chat/completions` streaming first posts tasks, then blocks on the first `rd.next(req.should_stop)` **before installing the SSE callback** (`tools/server/server-context.cpp:5364,5413–5416`). A request waiting in the slot queue has no guaranteed headers/heartbeat yet.
- Once the slot starts, the normal streaming path sends a begin/status marker before prompt decoding (`server-context.cpp:4277–4284`; `server-task.cpp:1031–1034`). After receiving that first result, the HTTP path sets status 200 and `text/event-stream`, then installs its next-chunk callback (`server-context.cpp:5434–5446`).
- While the result queue is quiet, this callback explicitly produces **`:\n\n`** SSE comments on the ping interval (`server-context.cpp:5494–5511`). Defaults are **30-second pings**, 3600-second HTTP read/write timeouts (`common/common.h:671–673`). The HTTP adapter writes nonempty chunks and sets `X-Accel-Buffering: no` (`tools/server/server-http.cpp:755–786`): these pings are actual bytes, not just internal wakeups. Read/write timeouts are not proof of an unlimited end-to-end request lifetime.
- `stream:false` waits for completion without this streaming heartbeat (`server-context.cpp:5372–5374`). Long slot queues, prefix-reuse/checkpoint work before the start marker, proxy buffering, and clients' independent total/first-token deadlines remain possible failure points. A client need not count ignored SSE comments as generated tokens or reset its own first-token timer.

Cloudflare's [connection-limit documentation](https://developers.cloudflare.com/fundamentals/reference/connection-limits/) (updated November 13, 2026) specifies a **125-second Proxy Read Timeout**, not the often-quoted 120 seconds, and explicitly applies CDN read/write limits to **published Tunnel applications**. Private network routes do not inherit those CDN limits. Its [524 guidance](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/) recommends long-process polling or a nonproxied endpoint; Enterprise timeout increases still do not establish an hours-long silent-request route.

**Lowest-complexity deployment:** retain `stream:true`, keep admitted demand within the available slots, and prewarm long histories over LAN/private networking. Built-in 30-second pings mean **active long prefill alone is not a reason to add a new heartbeat proxy shim**. If public callers must tolerate long silent queue admission, prefer a LAN/VPN/private-network agent endpoint or explicit admission/retry handling; only then consider a shim that immediately establishes SSE and forwards periodic comments while the backend is queued. Such a shim must handle buffering, cancellation/authentication, backend errors after headers, and client deadlines; it does not make prefill faster. No public Cloudflare endpoint timeout or successful heartbeat traversal was measured in this research.

### Optional DSpark, only after the baseline

The [pinned drafter documentation](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/ae9327c5fbc7333116ba32eee78bb5d2bbefae4f/dspark/README.md) gives a 0.40GB Q8_0 drafter (0.65GB BF16), `--model-draft … --spec-type draft-dspark --spec-draft-n-max 3 --n-gpu-layers-draft 99`; draft length clamps at seven because block size is eight. The drafter borrows target embedding/output tensors; do **not** pin it to a different device with `-devd`. `--mtp` / `draft-mtp` are not substitutes. Extra draft KV, target feature capture and rollback state require more than the drafter's download size. The official guide demonstrates **one slot**, not four long-context AMD slots. A scoped check of the exact release source found per-sequence DSpark contexts/RNGs and output allocations sized with `n_parallel` in `common/speculative.cpp` (lines 1378–1392, 3327–3330), and no source-proven single-slot restriction; the guide's `--parallel 1` is not itself such a restriction. Four-slot draft scheduling/correctness and actual accepted-token benefit remain tests, not established speedups. Benchmark both draft off/on with the same prompts and sampling, tracking each agent and aggregate throughput.

## 6. Recommended acceptance gates and remaining blockers

1. **Recover a real memory budget first.** Inventory/free RAM without relying on already full swap; preserve Jellyfin headroom under actual transcodes. Do not change this production repository/deployment merely because a download fits disk.
2. **Verify matching engine/model pins and output correctness.** Check version, hash, GGUF architecture and scales; run deterministic short text plus real tool-call round trips and coding repair tasks. Keep reasoning/output/agent-turn caps—the model card warns of repetitive reasoning and destructive/unreliable agent actions.
3. **Prove the requested capacities.** Require four admitted slots with 262,144 tokens each, then prefill four *distinct realistic* long histories, leaving explicit output room. Validate long-range retrieval near the beginning/end, tool schema/history, and no cross-agent cache contamination. Four queued requests or four tiny prompts is not success.
4. **Validate KV quantization on that precise path.** Compare Q4/Q4 against Q8/Q8 and, where affordable, F16. Confirm FA remains enabled and whether attention runs CPU/GPU; record actual SWA/base cache allocation and long-prefill scratch. Quantized cache is conditional until this test passes; weight KLD alone cannot validate it.
5. **Only then optimize decode.** Measure cold/warm time-to-first-token, prefill tokens/s, per-agent decode tokens/s, aggregate decode tokens/s, tail latency, draft acceptance, RAM/VRAM peaks and Jellyfin stability at realistic output lengths. Test HIP versus Vulkan and offload placement without changing context/quality constraints between comparisons. No verified speed number for this host was found in the primary sources examined.

**Recommendation:** prioritize a pinned **Unsloth gfx110X + root GGUF** baseline, text-only and drafter-off; first investigate **GPU Q4 KV + CPU experts + bounded GPU expert cache**, then CPU Q4/Q8 KV as a fallback, all with explicit memory/correctness gates. Keep Q4_K_XL weights as the initial quality target but reduce GPU offload/cache size if workspace consumes the reserve; consider IQ3_XXS only after task-quality comparison. If four full contexts cannot run safely or are too slow after validation, this is an actual hardware/runtime limitation: reduce context/concurrency only with explicit acceptance of a changed goal, or use a larger-memory accelerator/remote service. Do not present two slots, four queued agents, or a reduced fitted context as meeting four simultaneous 256K contexts.
