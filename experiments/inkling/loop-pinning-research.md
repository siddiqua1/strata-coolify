# Inkling loop-core pinning: exact b12588 source review

**Decision:** a single permanent GPU copy of physical blocks 6–17's experts is supported by this source. Replace (do not supplement) `--cpu-moe` with the outer-block CPU override below. This is a plausible experiment, **not a demonstrated speed, quality, peak-memory or four-slot 262144-context result**. The running long test was not touched; no model/API/GPU/runtime/credential operations were performed.

## Source identity and citation convention

Primary source inspected: [b12588-mix-c0c3de8 source archive, filename commit 883286076efe5b85fddb31d9cc7035a6b698ba9b][src], extracted root `llama.cpp-b12588-mix-c0c3de8`. All source paths and line ranges below refer to that archive, not current upstream. The commit-addressed GitHub raw URL returned 404, so citations deliberately use the obtainable release archive; its filename identifies the requested commit, not an independently verified Git checkout.

## 1. Repeat passes share GPU weights: no threefold core allocation

- The Inkling2 loader creates expert tensors only over physical layers (`n_layer - loop_n_extra()`), naming them by physical `i`: `src/models/inkling2.cpp:120–130,171–176`.
- After loading physical layers, the generic loader assigns `layers[il] = layers[ip]`, where `ip = loop_layer(il)`: **copies of the layer's pointers, not copies of tensor storage** (`src/llama-model.cpp:2087–2093`). The graph then reads `model.layers[il]` for each logical visit (`src/models/inkling2.cpp:364–366,618–634`). Placement uses physical tensor block IDs mapped to their first visit (`src/llama-model.cpp:2632–2642`). [Primary source][src]
- Important fork-specific detail: `llama_model_loop_views` makes separate **views of host weights only** on later visits, retaining their host buffer/name. Its comment explains these prevent scheduler offload copies staying alive across all loop passes. Non-host GPU weights skip this code, keeping the identical GPU tensor pointer (`src/llama-model.cpp:1745–1788`). Thus there are neither three permanent GPU copies nor a required host copy of core weights. Each logical visit still has separate computation/state; pinning does **not** reduce 48 logical KV layers to 24. [Primary source][src]

## 2. Proposed placement fragment

For a later, root-authorized Q4 test (retain the independently selected context/KV/batch settings):

```sh
-ngl all --moe-cache-mib 0 --load-mode none \
  --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_.*exps.*=CPU'
```

**Remove `--cpu-moe`, `--n-cpu-moe`, and any conflicting override/environment equivalents.** Do not add a competing GPU override. Core layers then use normal GPU layer placement, subject to backend support and automatic-fit behavior; verify final placement logs rather than inferring success from the flag.

Source facts:

- `--cpu-moe` simply appends a CPU tensor-buffer override. Its regex is `\.ffn_(up|down|gate|gate_up)_(ch|)exps` (`common/arg.cpp:2736–2757`; `common/common.h:1309–1318`). It is not an execution-only MoE switch. [Primary source][src]
- Loader applies `std::regex_search` in array order and **breaks on the first match**. A CPU override invokes CPU-compatible buffer selection (which can include an optimized/pinned host buffer); it does not require literal ordinary malloc storage (`src/llama-model-loader.cpp:1339–1370`). [Primary source][src]
- Inkling2 expert names are `blk.N.ffn_gate_up_exps.weight` and `blk.N.ffn_down_exps.weight`; templates are in `src/llama-arch.cpp:580–581`, creation in `src/models/inkling2.cpp:175–176`. Optional per-expert `.scale` tensors are created by the generic loader (`src/llama-model.cpp:1984–1999`). The proposed unsuffixed pattern covers weights, scales and any matching input-scale suffix; internal K-quant scales are already inside the weight bytes. It intentionally does **not** move router `ffn_gate_inp`, norm, convolution or loop-controller tensors to CPU. [Primary source][src]
- Buffer names are enumerated from actual backend default buffer names, not arbitrary device aliases (`common/arg.cpp:229–259`). No explicit GPU name is needed. If one were needed, this backend constructs `GGML_CUDA_NAME + device_number`; under HIP this is **`ROCm0`** for device 0 (`ggml/include/ggml-cuda.h:10–12`; `ggml/src/ggml-cuda/ggml-cuda.cu:1350–1362,7211`), not `HIP0` or `CUDA0`. HIP compiles these CUDA-named sources with `GGML_USE_HIP` (`ggml/src/ggml-hip/CMakeLists.txt:60–86`). [Primary source][src]

## 3. CPU placement is not unconditional CPU execution

**With unchanged UB1 and cache zero, outer expert matmuls should execute on CPU under the default offload threshold.** But CPU placement alone is not that guarantee:

1. Scheduler prefers the weight's backend. If `op_offload` is enabled (default), it can instead select a higher-priority GPU supporting the op and requesting offload (`ggml/src/ggml-backend.cpp:1368–1396`; default in `src/llama-context.cpp:4512`).
2. HIP uses the shared CUDA implementation. Its offload batch size for `MUL_MAT_ID` is `op->ne[2]`; it requests offload at **>=32**, configurable by `GGML_OP_OFFLOAD_MIN_BATCH` (`ggml/src/ggml-cuda/ggml-cuda.cu:198–200,6995–7014`). UB1 is below that default; four slots are not themselves a request to execute each outer expert matrix on GPU. Actual process environment/build configuration was not inspected. [Primary source][src]
3. To make CPU execution independent of that heuristic, a separate experiment could add `--no-op-offload` (parser `common/arg.cpp:2958–2966`). This also affects other host-weight operations, so do not silently equate it with the current configuration.
4. If a larger microbatch or changed threshold causes GPU offload, **cache zero still permits explicit uploads**, not transparent GPU demand paging. The context always installs `sched_copy_experts` (`src/llama-context.cpp:823–825`); cache construction itself requires size >0 (`:652–654`). For a split beginning with the expected `MUL_MAT_ID`, the callback reads routed IDs and uploads only used expert ranges plus up to 512 bytes padding (`:3220–3301`). If its eligibility checks fail, scheduler falls back to a normal tensor copy (`ggml/src/ggml-backend.cpp:2134–2148`). Destination layout is nevertheless duplicated at whole-tensor shape (`:1795–1806`): **selective transfer is not proof of small GPU scratch allocation**. CPU execution avoids those outer weight uploads, but activations/IDs/results still cross backend boundaries. [Primary source][src]

## 4. `--load-mode none`: host peak and budget correction

`none` disables mmap (`src/llama-model-loader.cpp:571`; parser `common/arg.cpp:2674–2688`). Host tensors read directly into final storage. GPU tensors do **not** require a whole-GGUF host duplicate:

- Async-capable device path: four pinned 1MiB staging buffers, streamed chunks; disabled when checking tensors or if required backend capabilities are missing (`src/llama-model-loader.cpp:1767–1855,1941–2002`).
- Fallback: one reusable aligned **tensor-sized** CPU staging buffer, shrinking when oversized; tensors are loaded staged-first/largest-first. Temporary upload resources are freed (`:1869–1884,2003–2045`). This is not a second host allocation equal to the entire GPU weight buffer. [Primary source][src]

From the existing Q4 inventory in [THEORY.md](<THEORY.md#L36>), not a fresh model read:

```text
core = (29,557,305,344 - 15,797,866,496) / 2
     = 6,879,719,424 bytes = 6.407238 GiB
outer CPU experts = 8,918,147,072 bytes = 8.305672 GiB
```

The **6.407GiB host saving is relative to all-CPU-expert Q4**, not relative to the currently running Q3. Q3→Q4 changes both outer CPU and dense GPU sizes. Replacing a 6.5GiB cache with 6.407GiB Q4 core leaves only ~95MiB nominal difference before those changes; that does not prove the existing ~17.5GiB GPU usage will remain unchanged. The outer 8.306GiB inventory makes a 17GiB host budget architecturally plausible, but final CPU buffers, largest staged tensor (fallback), graph/KV/driver allocations, other apps and reclaimable buffered-I/O page cache still matter. Source proves no mandatory whole-file private duplicate, **not** a peak RSS/cgroup/system-memory bound.

**Root's next decision:** preserve the running full-long test. If trying this alternative afterward, first validate loader placement and short four-stream correctness/throughput plus RAM/VRAM peaks, then decide whether a full cold-prefill run is worthwhile. Neither faster prefill/decode nor Q4 quality improvement is established by this source review.

[src]: https://github.com/unslothai/llama.cpp/releases/download/b12588-mix-c0c3de8/llama.cpp-source-commit-883286076efe5b85fddb31d9cc7035a6b698ba9b.tar.gz
