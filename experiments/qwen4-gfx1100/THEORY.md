# Qwen4 on Navi 31

The [same-card calibration](../qwen4-strata/THEORY.md) measured 647.673 GB/s
device copy traffic, 28.037 GB/s pinned H2D and 88.093 TFLOP/s FP16 GEMM.
These are historical component measurements. The [previous pilot](../qwen4-strata/xxs-engine/THEORY.md)
estimated 2.74 GB read per target pass with one row and eight active experts
per layer. That gives an optimistic 236 passes/s before KV, recurrent state,
drafting and scheduling. At half measured GEMM throughput and 6.647 GFLOP
per token the dense prefill reference is about 6,627 tokens/s. Both numbers
exclude model-specific overheads.

The 10,548,674,560 routed bytes fit in 20 GiB. Q4_0 K/V for one 131072-cell
slot adds 720 MiB before scratch and metadata. Leave packed Q8 projection
copies off. They cost about 1.25 GiB on the previous build. Require all
10,240 expert slots. The PLE table uses direct NVMe reads.

The previous three-row MTP profile emitted 2.01 tokens per verification
window. At that acceptance, 400 generated tokens/s would require a whole
step in 5.025 ms. Wider verification can amortize target weight reads but
also touches more experts. Measure generated tokens including reasoning,
draft acceptance and elapsed time separately. The 236-pass reference cannot
be used as a ceiling on speculative output. No practical end-to-end ceiling
has been measured.
