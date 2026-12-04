# Qwen4 / Strata ceilings (provisional, not qualification)

## Context arithmetic

Required: 4 × 131072 = 524288 combined prompt-plus-output tokens.

The existing model planning inventory reports 10 full-attention layers, 2 KV heads, head dimension 256; 30 GDN layers require recurrent state rather than full KV. Verify against the selected Strata pack; do not assume loop visits share state/cache.

For an unlooped pass, raw KV elements/token = 10 × 2 (K,V) × 2 heads × 256 = 10240.

- FP16: 20480 bytes/token → **10 GiB** at 524288 tokens.
- FP8: 10240 bytes/token → **5 GiB**, plus scale/page metadata.
- GGML q8_0: 10240 × 34/32 = 10880 bytes/token → **5.3125 GiB**.
- GGML q4_0: 10240 × 18/32 = 5760 bytes/token → **2.8125 GiB**.

**Source audit correction:** Strata also stores an attention indexer (~128–129 bytes per token per attention layer), omitted from raw K/V above. Unlooped q4_0 KV + indexer is approximately **3.44 GiB** at the target combined cells; int8 + indexer approximately **5.79 GiB**. Batch GDN, scratch, RoPE, page metadata and expert/dense copies are additional. Verify GGUF batch implementation's allocation against this estimate.

Loop T=2 executes 56 rather than 40 layer bodies, with **14 attention state slots rather than 10** and 42 GDN slots rather than 30; the adapter expands BF16 weights to FP32 (~0.27 GiB). The simple fit calculator does not include that multiplier, so its Loop estimates are insufficient. Native Compact is below Q3 precision and is not an allowed substitute. These Loop calculations are deferred because the user chose four-way concurrency without Loop after learning the release limitation.

**GGUF batch correction:** four client windows require **five** resident contexts including the solo/admission context. At 131072 per context that is 655360 allocated cells, not 524288. Native q4_0 full pinned host K/V = **3.515625 GiB**, int8 = **6.4453125 GiB**, before process/arena/PLE overhead. With `--kv-resident 20480`, five VRAM sessions are provisionally ~1.9–2.0 GiB (q4_0), including resident rings plus non-streamed indexer/state; actual allocation must be confirmed in native logs.

The initial **18.5 GiB total GPU** protective ceiling applies to driver-used memory, including other services. Q4 whole-model residency is not assumed. E02a uses a 3072MiB reserve and auto expert cache; source estimates target ~16.75 GiB before unexpected late allocations. Host/NVMe expert caching/offload must fit available RAM without paging other services. See CAPACITY.md for source-derived bounds; those are not runtime qualification.

## Bandwidth / compute

**Fresh E02a standalone six-sample medians, original inference stopped:** device-copy read+write **647.673 GB/s** (logical copy 323.836 GB/s), host-copy read+write **48.963 GB/s** (logical 24.482 GB/s), pinned H2D **28.037 GB/s**, 4096 FP16 GEMM **88.093 TFLOP/s**, output check exactly 4096.0. Calibration ran in a device-mapped 4GiB/no-swap container using the existing pinned HIP runtime; no power/clock changes. Telemetry covers the maintenance window. These are large-copy/dense-GEMM medians, not model throughput or routed-MoE compute efficiency. Historical comparable values were 645.764 / 47.552 / 28.119 GB/s and 89.629 TFLOP/s.

## Prepared Q4 target inventory and reference bounds

Header-parsed 40-layer trunk: **17,448,304,640 expert bytes**, **1,696,272,896 dense/shared bytes**, **417,177,600 LM-head bytes**, **349,634,560 embedding bytes**. PLE is separate. Routed active fraction8/256 gives **545,259,520 expert bytes/token** before batch union/cache misses. Linear active parameter reference =1,808,233,600 dense/shared +508,559,360 head +1,006,632,960 active expert =**3,323,425,920**.

A raw-file all-GPU, no-KV/no-state reference reads **2,658,710,016 bytes/token**: 647.673GB/s /2.65871GB =**243.60tok/s**. Half measured dense GEMM / (2×3.32343B params) =**6626.67prefill tok/s** before attention/GDN/routing overhead. These are **reference bounds, not practical ceilings**: runtime HC8 quantization changes dense bytes, packed copies do not all get read, QSA is sparse/indexed, and CPU misses plus recurrent state and prompt-lookup verification matter. Do not publish87.59/243.60 as a percent of a practical ceiling.

E02b native logs materially narrow the next lever: expert arena16.25GiB, cache7054experts/11.19GiB, decode hit rate rose92.4%→97.4–98.4% over the six short samples; the neutral initial profile adapts during serving. **Cache occupancy is not hit rate.** Short requests had a small amount of prompt-lookup speculation (e.g.2/18 accepted first, mostly0 later); no MTP file loaded.

The four-request native window logged257windows, average3.96rows, **20.18ms/window**; GPU-reach wait17.32ms and CPU experts0.73ms, ~99% routed entries in VRAM. This is source/runtime telemetry, not a full GPU profile or HTTP-active-window measurement. It suggests main GPU kernels, rather than CPU misses, dominate this short warmed workload. It does not establish the bottleneck at128K, where KV streaming and indexer traffic are larger.

General decode lower-bound accounting must sum GPU active bytes/GPU bandwidth, host executed bytes/host bandwidth and transfers/PCIe bandwidth, with overlap only if demonstrated. Long-context and batch ceilings remain unquantified until actual sparse-KV read traffic and batch expert union are known.

Practical prefill ≈ 0.5 × measured GEMM FLOP/s / (2×active linear parameters + attention + recurrent overhead). With fresh GEMM this numerator is **44.0465 TFLOP/s**. Qwen4 QSA is indexed/sparse, so blindly assuming a dense read of every historical K/V cell would produce the wrong context-dependent ceiling. Actual dense/active expert bytes, host misses, batch expert union and sparse attention traffic remain to quantify from the prepared target and runtime. No numeric tok/s, TTFT, startup ceiling or percent-of-ceiling is claimed yet. This uncertainty is explicitly not substituted with throughput estimates from another GPU.
