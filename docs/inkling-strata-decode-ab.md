# Deployed Inkling vs stock Strata: decode A/B on the RX 7900 XT

**Screen, not qualification. 2026-12-02 UTC.** The live container was stopped with user authorization from 01:18:58 to 01:31:45 UTC (~12.8 min). The same container was then restarted (not redeployed) and passed the public post-check: 401 for missing and wrong keys, `/runtime` slot limits, chat 42, the calculator tool round trip, and an unchanged key. Raw record: [e16 result](<../experiments/inkling/results/e16-strata-decode-ab.json>).

## Setup

Same card, same `Inkling-2-Mini-SQ-10.strata`, and the same official `strata-control` 0.1.70 HTTP server for every setup. Identical prompts (SHA-256 in the record), sent one request at a time, streaming, thinking off, 512 max tokens. Short prompts are counting, code and chat. The long prompt is 30,750 tokens of this repo's Python plus a coding task, matching live traffic, which ran 15–46K. Decode is client-side tok/s, which matches the engine's own `timings` to within 0.5% wherever both exist.

| Setup | What it is |
| --- | --- |
| deployed | live recipe: bounded 0.1.70 engine, 1×262144 + 3×32768, FP8 KV, `--draft off` |
| deployed + DFlash 2 | same, plus `--draft dflash2 --draft-beam 1 --draft-adapt` (launcher bypassed for the screen) |
| stock, off | official rx7900 0.1.70 engine, `--parallel 1 --max-context 32768`, default KV (FP16), `--draft off` |
| stock, off, FP8 | stock, off, plus `--kv fp8` |
| stock + DFlash 2 | stock with the DFlash 2 drafter, Strata's advertised setup |

## Results (median decode tok/s, n=2 unless noted)

| Prompt @ temperature | deployed | deployed + DFlash 2 | stock, off | stock, off, FP8 | stock + DFlash 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| counting @0 | 74.7 | 151.0 | 78.9 | 74.7 | **156.5** |
| counting @1 | 75.1 | 114.0 | 80.1 | 72.6 | 113.3 |
| code @0 | 73.4 | 121.0 | 77.9 | 71.1 | 131.5 |
| code @1 | 73.0 | 110.5 | 77.5 | 74.1 | 112.6 |
| chat @0 | 73.8 | 82.3 | 77.7 | 75.1 | 85.0 |
| chat @1 | 73.2 | 70.5 | 77.6 | 74.2 | 75.0 |
| 30.7K code @0 | **39.7** | 60.4 | 52.8 | 40.0 | **89.2** |
| 30.7K cold prefill tok/s | 1,034 | 1,045 | 1,270 | 1,138 | 1,276 |
| Peak card VRAM (GiB) | 16.96 | 17.39 | 12.40 | 11.57 | 12.83 |

Strata's RX 7900 XT claim reproduces: stock + DFlash 2 counts at 156.5 tok/s, against the advertised 153.8 (SQ-15, test build).

## What explains the gap

1. **No drafter (all of the short-context gap).** The deployed launcher pins `DRAFT_MODE=off`, and `dflash2.safetensors` is not staged. DFlash 2 gives ~2× on counting and ~1.7× on code with greedy sampling, ~1.45× at temperature 1, and nothing on chat at temperature 1. On this card it engages only while **one** request is active (`n_active == 1`). Batched drafting exists only on the R9700 and Strix Halo.
2. **FP8 KV (−25% at 30K).** RDNA3 has no FP8 hardware, so attention converts FP8 KV in software, and the cost grows with context. Stock FP8 (40.0) matches the deployed config (39.7). FP16 lifts it to 52.8. But FP8 is what makes the 360,448-token one-long/three-short budget fit (5.5 GiB). FP16 would need ~11 GiB and does not fit alongside 8.6 GiB of experts.
3. **Everything else is noise.** The bounded-KV patch, four slots, forced BGEN and the 262144 max context cost under 1% (deployed vs stock FP8).

The drafter fits the deployed shape: +0.43 GiB, peak 17.39 GiB, under the 18.5 GiB guard. It lifts 30.7K decode from 39.7 to 60.4 tok/s. Enabling it would mean a launcher/recipe change, staging the pinned drafter beside the model, and requalifying. None of that is done, and output-quality parity with drafting is not proved.

## Live traffic: latency is mostly prefill and queueing, not decode

A `/metrics` snapshot just before the window showed 1,862,704 prompt tokens processed, of which only 48,813 (2.6%) were reused from cache. Requests over 32K can only use the long slot, and they queued for it ("waited 90 s for a free slot", 10 times in 40 min). Several 34–39K requests were cancelled by the client at exactly 125.5 s and re-sent. At ~1,000 tok/s cold prefill, a 30–46K prompt costs 30–45 s before any decode. Decode at 40 tok/s for a typical 100–300-token reply costs 2.5–7.5 s. Prefix reuse and the long-slot queue are the larger lever; this screen did not test fixes for them.

## Not proved

Drafted-output quality, drafter benefit under concurrent requests, FP16 KV in the deployed shape, and any change to the live recipe. Harness and raw logs are in the ignored `.generated/strata-compare/`.
