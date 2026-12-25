# Local Qwen4 DFlash2 on RX 7900 XT

This experiment uses the [Strata HIP release](https://github.com/Niko1221/Strata/releases/tag/v0.2.32)
for the 20 GiB gfx1100 card. It borrows the block drafting and repeated-code
workloads from [qwengine](https://github.com/satellitedown/qwengine).
The NVIDIA engine's NVFP4 weights, CUDA kernels and benchmark numbers do
not transfer to this build. See [capacity and timing assumptions](THEORY.md).

## Run the prepared recipe

Use the repo root. The recipe shares the GPU with every other model.
Wait for other GPU jobs to finish and stop any live inference first.
Check for at least 13 GiB available host RAM. Keep the card's power
policy unchanged. Run one request at a time.

```sh
set +x; set -a; . ./.env; set +a
recipe=recipes/archlinux/qwen4-gfx1100/compose.yaml
docker compose -f "$recipe" up -d --no-build --pull never --wait
python3 experiments/qwen4-gfx1100/screen.py
docker compose -f "$recipe" down
```

The API is loopback-only on port 18080 with the existing bearer and
`qwen4-35b-a3b` alias. This text-only profile has one 131072-token
window including output. The [recipe](../../recipes/archlinux/qwen4-gfx1100/compose.yaml)
has no Coolify target. Keep Avalon as the qualified profile.
The GSQ-RCO Q3_K_XXS quantization can change answer quality.

The generic `strata` binary in the rx7900 bundle supports Qwen4 taps.
Control's automatic Qwen4 drafter selection on HIP falls back to MTP.
The [fixed config](../../recipes/archlinux/qwen4-gfx1100/run.json)
uses manual drafting, RadixArk's block-input taps, the Q4 selector
and a 106299-token draft vocabulary. The target still verifies proposals.
The six-row draft setting leaves room for suffix matches up to eight
rows. Readiness checks the loaded model, authentication, K/V format,
context and active drafter. Verify all 10240 experts in the screen.
An interrupted run is invalid. Abort on a competing GPU process, host
availability below 3 GiB or total GPU use above 19.3 GiB. Drain before stopping.

## Rebuild on this host

The [Dockerfile](../../Dockerfile.qwen4-gfx1100) checks release hashes.
It uses engine 0.1.81 and Control 0.1.82. The preparation helper requires
the original complete GGUF and separate Q8_0 PLE table. It needs about
60 GiB free during conversion, refuses an existing target and downloads
only the drafter through Control. The final read-only model tree takes
about 36 GiB including the MTP files for controls.

```sh
set +x; set -a; . ./.env; set +a
docker compose -f recipes/archlinux/qwen4-gfx1100/compose.yaml build
scripts/prepare-qwen4-gfx1100.sh /mnt/hdd/models/gsq-213/downloads/xxs.gguf /mnt/hdd/models/gsq-213/downloads/ple.gguf
```

The model pins are ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
`fb2076cf859b596140ca665b2f51b4d5ed91568d`, Unsloth PLE
`252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` and
RadixArk/Qwen4-35B-A3B-Dflash2
`e2d573467f835d61d460885e34eb2b0fdd52f187`.
The [preparation helper](../../scripts/prepare-qwen4-gfx1100.sh)
pins the two source files and split trunk. The [launcher](../../scripts/serve-qwen4-gfx1100.py)
checks the prepared draft pack, vocabulary, expert profile and index hashes
and the three large file sizes at startup.

## Screens on 2026-12-17 UTC

The isolated pilot used the same release binaries as the image, mounted
read-only in a local trial container. The configurations in this directory
record its container paths. Measure server-reported decode including
reasoning on six greedy, low-effort Rust prompts with a 256-token cap.
Keep exact code copying separate. Compare per-message SHA-256 digests
including reasoning before making any equivalence claim.

- 05:37 UTC — the initial wait for the card expired. Three subsequent MTP
  starts were interrupted by unrelated GPU work. No timing retained.
- 05:42 UTC — DFlash2 loaded with 10240 expert slots and no MTP layer.
  Six generations had median 125.45 tokens/s and 14.628 GiB peak total
  VRAM. One spent the entire budget on reasoning. The next MTP start
  tripped the swap guard during load. No paired win established.
- 05:48–05:53 UTC — two attempts to check the built image on the GPU
  and a fresh control series timed out waiting for other GPU clients.
  No repeated-code or long-context result. No winner selected. The
  [ledger](ledger.jsonl) includes all launched pilots. The same binary
  SHA-256 (`d3a4f6c2a6cf086247f81b1e78264415ab46b5ea28d4deb8fdc605889d4f0baa`)
  was verified in the image and pilot. Control preserved the complete
  draft arguments, and the pilot config matches the recipe after mounting
  its three input directories under one root. Replaying the six responses
  through the screen reproduced all six message digests. In a network-isolated
  container with Control's mock engine, the API refused an unauthenticated
  model listing, served an authenticated one and blocked the admin page.
  Live readiness of the packaged service and output parity against MTP
  still need a quiet GPU interval.
