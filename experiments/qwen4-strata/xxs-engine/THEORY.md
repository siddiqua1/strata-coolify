# Capacity before timing

Reuse [same-host E02a calibration](../THEORY.md) on the discrete 20 GiB RX 7900 XT and 48 GB Ryzen 9800X3D. Median 647.673 GB/s device read plus write, 28.037 GB/s pinned host transfer, 88.093 TFLOP/s dense compute. Half the measured compute divided by 6.647 GFLOP per token gives about 6627 prompt tokens/s before routing, attention and recurrence. These are historical references.

At 5760 bytes/token for raw q4_0 KV, four 131072-token windows take 2.8125 GiB, or 3.515625 GiB including the solo session if fully allocated. The previous 20480-cell resident setting uses a GPU ring and host backing. The new build must confirm actual allocation. Neither the 16.61 GB shard nor a single-stream MTP rate determines batch throughput. Different expert selections, host transfers, sparse KV traffic and accepted draft lengths prevent a defensible practical decode ceiling before profiling.

## Q3_K file inventory

The prepared 40-layer trunk is 16,127,950,144 bytes, including 12,635,340,800 routed bytes per native_experts.txt. Eight of 256 experts per layer imply 394,854,400 active expert bytes per token. Subtract the 1,017,118,720-byte input embedding table from the non-expert remainder and count one 4096-byte row. That gives about 2.87 GB per token including file metadata, or roughly 226 tok/s at the historical device copy rate. Four rows with perfect dense reuse and no expert reuse would read about 4.06 GB per step, around 639 aggregate tok/s at that rate. Both are idealized traffic references before KV, GDN, layout changes, CPU misses and drafting. They do not predict observed throughput.

For Q3_K_XXS the 13,973,740,864-byte trunk contains 10,548,674,560 routed bytes. The same calculation gives 2.74 GB per solo target pass, about 237 passes/s at the measured copy rate. A 400 tok/s target needs at least 1.69 emitted tokens per pass at that idealized rate, before draft, attention, state and scheduling costs. A 131072-token solo q4_0 KV window is 0.703125 GiB of raw KV.

## Q4 attention and memory budget

Ten QSA layers × two KV heads × two sides × 144 bytes per rotated Q4_0 head × 131072 cells = 720 MiB of K/V storage. This excludes selection indices, scratch, checkpoints, the draft layer and page tables. Changing the score reduction schedule alone cannot reduce that allocation. The six short reference requests used roughly 16.06 GiB of total device memory. The earlier engine loader reported an additional 1275 MiB for 110 packed Q8 matrices alongside the original GGUF projection weights used during prompt processing. Removing that copy is a candidate for saving 1.245 GiB, subject to measuring whether the engine falls back to a slower path or changes the generated output.

For each A/B/A triplet keep the same executable, greedy sampling and Q4 KV. Compare serialized message digests including reasoning. Also check retrieval and six near-full prompts with the same input prefix on any finalist. The model goal requires 2.5 ms per generated token. With 762 accepted proposals in 1536 generated tokens on the earlier reference, about 774 target steps were needed if each step emits one non-draft token. This would allow about 4.96 ms for the complete draft and verification step at the same acceptance rate. This calculation is a budget estimate, not a measured kernel time.
