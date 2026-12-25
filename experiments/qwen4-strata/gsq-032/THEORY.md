# Capacity before timing

Reuse [same-host E02a calibration](../THEORY.md) on the discrete 20 GiB RX 7900 XT and 48 GB Ryzen 9800X3D. Median 647.673 GB/s device read plus write, 28.037 GB/s pinned host transfer, 88.093 TFLOP/s dense compute. Half the measured compute divided by 6.647 GFLOP per token gives about 6627 prompt tokens/s before routing, attention and recurrence. These are historical references.

At 5760 bytes/token for raw q4_0 KV, four 131072-token windows take 2.8125 GiB, or 3.515625 GiB including the solo session if fully allocated. The previous 20480-cell resident setting uses a GPU ring and host backing. The new build must confirm actual allocation. Neither the 16.61 GB shard nor a single-stream MTP rate determines batch throughput. Different expert selections, host transfers, sparse KV traffic and accepted draft lengths prevent a defensible practical decode ceiling before profiling.

## Q3_K file inventory

The prepared 40-layer trunk is 16,127,950,144 bytes, including 12,635,340,800 routed bytes per native_experts.txt. Eight of 256 experts per layer imply 394,854,400 active expert bytes per token. Subtract the 1,017,118,720-byte input embedding table from the non-expert remainder and count one 4096-byte row. That gives about 2.87 GB per token including file metadata, or roughly 226 tok/s at the historical device copy rate. Four rows with perfect dense reuse and no expert reuse would read about 4.06 GB per step, around 639 aggregate tok/s at that rate. Both are idealized traffic references before KV, GDN, layout changes, CPU misses and drafting. They do not predict observed throughput.

For Q3_K_XXS the 13,973,740,864-byte trunk contains 10,548,674,560 routed bytes. The same calculation gives 2.74 GB per solo target pass, about 237 passes/s at the measured copy rate. A 400 tok/s target needs at least 1.69 emitted tokens per pass at that idealized rate, before draft, attention, state and scheduling costs. A 131072-token solo q4_0 KV window is 0.703125 GiB of raw KV.
