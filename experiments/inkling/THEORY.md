# Memory arithmetic before tuning

**Budget clarification:** the initial17GiB inference budget below was conservative planning, not a user hard limit. The user later clarified17GiB is flexible. Initial tests now use18.5GiB total GPU-used as a protective ceiling, preserving about1.5GiB nominal card headroom; actual other workloads and peaks still matter. The model/KV arithmetic is unchanged.

Source configuration: [Thinking Machines config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json). Loop core layers 6–17 execute three times; full attention at stored layers 5, 11, 17, 23 becomes eight full-attention layer passes. Forty other passes use a 1024-token sliding window. Each pass has 8 KV heads × 128 head dimension, separate K and V.

At four × 262144 tokens, full-attention KV alone:

```
F16: 4 × 262144 × 8 × 2 × 8 × 128 × 2 = 32 GiB
Q8_0: same values × (34/32 bytes) = 17 GiB
Q4_0: same values × (18/32 bytes) = 9 GiB
```

SWA adds at least 0.625 GiB F16, 0.332 GiB Q8_0 or 0.176 GiB Q4_0, plus padding, microbatch slack and metadata. Do not count only the 24 stored layers or the four stored global-attention layers. Do not allocate full context to all SWA layers (`--swa-full`).

The selected weight download is 17.63 GB decimal (~16.42 GiB); file size is not exact resident allocation. Even Q4_0 full KV plus all weights exceeds 25 GiB before compute buffers: **all-GPU residency cannot meet the target on this 20 GiB GPU**, especially with 3 GiB reserved for Jellyfin.

Candidate split: expert weights in host RAM, shared weights + attention KV on the GPU, bounded GPU expert cache. Both RAM and GPU peaks must be checked separately. This is not unified memory; summing RAM and VRAM is not proof that a particular placement fits. The integrated GPU's reported GTT capacity is not extra dedicated VRAM.

Quantized KV disables the model's float-only optimized banded relative-attention path. Small microbatches bound dense relative-bias scratch, trading prefill speed for memory safety. At one 262144-token stream × 32 microbatch × 24 query heads × 4-byte bias, one dense bias tensor is 0.75 GiB. Actual graph allocation may differ and multiple tensors can coexist.

## Measured hardware limits and a conditional traffic roofline

A standalone clean run, with the model server stopped, measured six-sample medians. See [results](<hardware.json>) and [bounded HIP/CPU source](<bench-hardware.cpp>):

| Microbenchmark | Median | Convention |
| --- | ---: | --- |
| Host memcpy |23.776GB/s logical;47.552GB/s read+write |96MiB source plus96MiB destination, larger than CPU L3 together |
| Device memcpy |322.882GB/s logical;645.764GB/s read+write |128MiB device buffers |
| Pinned host→GPU |28.119GB/s |16MiB pinned copies; negotiated PCIe16GT/s×16 |
| Dense4096 FP16 GEMM |89.629TFLOP/s |FP32 accumulation; first output verified4096 |

No power/clock settings were changed. Large dense GEMM throughput is not routed-MoE throughput; memcpy read+write is not identical to a read-only kernel's sustainable bandwidth. Pageable expert staging, cache hit rates, concurrent host-memory traffic and scheduling must still be profiled before publishing a precise practical tok/s ceiling or percentage of it.

[Header-only inspection](<inspect-gguf.py>) of the pinned Q4_K_XL found734 unique tensor storage offsets,24 physical layers,15,797,866,496 expert bytes and1,819,914,240 other bytes (including input embedding and output head). Counting the extra core-layer passes yields29,557,305,344 effective expert bytes and2,276,284,416 non-embedding dense/head bytes per full pass. Offset spans include alignment; these are byte inventories, not measured traffic.

For a simple **all-miss, pinned-expert, top8-of128** hypothetical path:

```
active expert bytes/token ≈29,557,305,344 ×8/128 =1,847,331,584bytes
PCIe time alone ≈1.8473GB /28.119GB/s =65.7ms/token (~15.2tok/s)
GPU dense/head read floor ≈2.2763GB /645.764GB/s =3.5ms/token
```

That explains why a short-context14tok/s diagnostic is plausible even though dense GPU compute is fast. It is **not** a measured no-cache baseline or a strict ceiling: GPU expert hits can avoid transfers, pageable staging can add traffic, CPU miss computation can bypass PCIe, and four streams share some weights but have independent KV. CPU and GPU misses also share host DRAM bandwidth, so their bandwidths cannot simply be added. Q3 weight traffic must be reinspected rather than reusing this Q4 inventory.

Record c1 decode separately from four-stream aggregate throughput and cold prefill/TTFT. Server generation intervals in a cold multi-slot batch can include stalls caused by siblings' prefills; do not label them isolated decode speed. HDD weight reads are startup costs when eagerly resident; persistent mmap faults invalidate a steady-state comparison. Full256K KV attention and real cache-miss behavior remain unmeasured.
