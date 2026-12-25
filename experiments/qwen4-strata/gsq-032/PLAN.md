# Qwen4 GSQ-RCO on RX 7900 XT

## 2026-12-16 07:22 UTC · Compatibility screen

Target four independently advancing workers. Use the earlier 131072-token window per worker as the initial target, inclusive of output. Prioritize active decode across four streams, check single-stream costs, retrieval and stability before considering production. Q3_K changes quality. No production change.

The previous E35 Balanced run reached 97.9 aggregate tok/s in warm four-way windows around 15K but subsequently failed under long agent load. The documented Avalon baseline serves one 262144-token window. Local Avalon was already stopped. Neither historical result is a matched control.

Strata 0.2.32, Control 0.1.82, engine 0.1.81 HIP gfx1100 on amdgpu Linux 7.2.14-arch1-1. The parallel selector declines all four K builds on HIP. The actual generic GGUF server command retains an explicit --batch 4. Test it directly using the stock release. Limit the isolated no-swap container to 11 GiB given about 14 GiB available. Stop on host available below 3 GiB or total VRAM above 19.3 GiB. Record active slots with the repository FourDecoderWindow harness. Separate short feasibility from promotion.

## 2026-12-16 07:33 UTC · Preparation

The tagged terminal source pointed to a different prerelease checksum, so the initial comparison failed. Verified the public shard against both the shipped Control manifest and the upstream file metadata at ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF revision fb2076cf859b596140ca665b2f51b4d5ed91568d, SHA-256 9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5. Q8_0 table from Unsloth 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c, SHA-256 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e. Public engine build fb649f5f43bb, Control 99c01cf004ee0a05b36e8a26722b5b5bb1c3888c. Both archives verified against release digests. Reused the 0.1.74 trial container solely as a runtime with both engine and Control directories replaced by read-only mounts.

## 2026-12-16 07:43 UTC · Short decode screen

Six serial prompts followed by six simultaneous four-way groups, greedy low effort, 256 generated tokens each, different topics per worker and round. Sample counters from /metrics about every 100 ms. Count a contiguous interval of at least one second with all four slots decoding and all advancing. Single-stream figures use server predicted_per_second. Wall throughput includes prompt, scheduling and the slowest response. These short list-generation prompts are not an agent quality test.

- plain, 3072 MiB reserve, 161.35 aggregate tok/s. Partial RAM expert residency and file reads. The next MTP launch failed preflight because MemAvailable was below 12 GiB. No timings for that attempt.
- plain-2g, 2048 MiB reserve, 195.79 aggregate tok/s. Resident experts avoided file reads during the short batches. The single 3072 vs 2048 comparison is directional.
- mtp-2g, same reserve, 155.94 aggregate tok/s and 121.0 solo. Four MTP drafters confirmed. Extra memory pressure brought back file reads. Reject for the four-worker target.
- after-2g, control interrupted by a separate HIP process. Total VRAM rose from 18.024 to 19.961 GiB. The guard stopped the trial. Discard the partial run.

## 2026-12-16 07:48–08:01 UTC · Four-slot follow-up

The replacement 2048 MiB control completed six four-way short samples at 199.92 aggregate tok/s median, 165.55 including prefill and tails. The native batch log shows about 20 ms per four-row step (400 tok/s would need 10 ms). The follow-on 64086-token check was cancelled at 32768 on the host RAM floor. The ledger marks the memory minimum across the whole run, including the failed retrieval. On retry the 64086-token check returned all three needles in order, 1633.1 tok/s prefill and 140.9 decode for that one answer. The 129616-token check hit the host guard after 69632 tokens. Other processes were using several GiB of RAM. No four-full-slot evidence. The request changed to single-worker optimization.

## 2026-12-16 08:05 UTC · Single worker, 131072 total tokens

Target 400 generated tokens/s. Remove batch flags and the streamed KV ring, use the built-in draft layer with window 3. For each short sample ask for a numbered list of Rust learning tips with a different round identifier, low effort, greedy, 256-token cap. Count server-generated tokens including reasoning. The cap can end a sample before visible content. Exact copy tests and retrieval outputs are separate workloads.

Q3_K median 114.05 tok/s over six short samples. Exact echo of 55 lines of indexed random hex strings passed at 200.3 tok/s (1206 generated, 939 of 960 draft proposals accepted). Another job consumed host RAM and the guard cancelled the half-context check after 16024 tokens. Treat these as provisional screens.

Q3_K_XXS source at the same public revision, SHA-256 34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe. Trunk SHA-256 21a9f89d10930567a39b283eac61d224514705f933d719bdda5a80d36de9ad4b.

## 2026-12-16 08:11–08:22 UTC · Q3_K_XXS

The smaller build held all 10240 experts in 9.82 GiB of GPU cache. The server reported max_context 131072 and q4_0. Six short questions at depth 3 gave 137.1 tok/s median, 123.3–156.4 range. The indexed hex echo returned exactly at 258.8 tok/s (1195 generated, 930 of 956 drafts accepted). Both single-worker screens ended with interference in subsequent long checks, so neither is a qualified A/B win. No evidence for 400 tok/s.

Cancelled the Q3_K_XXS half-context request when another GPU client appeared. The near-full retries xxs-deep and xxs-full stopped during startup and prefill respectively for the same reason. A further five-minute wait for an idle interval to test depth 2 expired before launch. No speed at 129616 tokens and no production recommendation. Retest with exclusive GPU time using the full fixture first, then six distinct generation questions with the same long prefix. Compare draft depths 3, 2, 3 under the same conditions. The target is 2.5 ms per generated token.

No production, power, engine code or client changes. The configs are records of trial inputs with container paths. The model downloads remain on HDD. Temporary prepared weights and stopped trial containers removed. No winner selected.
