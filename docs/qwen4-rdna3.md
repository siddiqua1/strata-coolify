# Qwen4 on RX 7900 XT with private Strata

Local packaging candidate. Only a full pass in
[qualification.json](../recipes/archlinux/qwen4-rdna3/qualification.json)
counts as HTTP qualification. The fork's native M5B screens do not qualify
this image. Avalon and this recipe share the existing `inkling` service,
route, key, model alias and diagnostics port. Never run them together or
create a second resource.

## Build

The [Dockerfile](../Dockerfile.qwen4-rdna3) builds main `strata` (0.1.84,
Release, HIP, gfx1100, q4_lite) and uses the matching Python Control sources
from private fork `siddiqua1/strata-rdna3`, branch `rdna3-dev`. The
`STRATA_COMMIT` build argument defaults to the revision below. BuildKit
checks the Git archive commit before extraction. ROCm 10.2.0 gfx110X is
pinned to SHA-256 `b44d68543cd33d4fa85ecbb386c1ef56177508f7fb3e9feb63857db37e4f4fca`.

Run from the repository root. The local archive contains tracked engine and
Control sources only. Keep it private in the ignored build directory.
No Git credentials or model directory are needed in the build.

```sh
set +x; set -a; . ./.env; set +a
mkdir -p .generated/rdna3
git -C /home/ash/projects/strata-rdna3 archive 5898616bbbffd972fab29b0426086a5bdb36d62a engine terminal LICENSE > .generated/rdna3/source.tar
docker compose -f recipes/archlinux/qwen4-rdna3/compose.yaml build inkling
docker image inspect -f '{{.Id}}' qwen4-candidate:rdna3-5898616-gfx1100
```

Compare the local image ID to `coolify.json` before using it. Rebuilds can
change the ID. `coolify.json` still holds the earlier `9605550` smoke-build
digest until the updated Dockerfile is rebuilt and qualified on a staged model
tree. Qualify the actual build and update its pin before projection.

## Serving profile

[run.json](../recipes/archlinux/qwen4-rdna3/run.json) owns the engine flags
and switches. [model.json](../recipes/archlinux/qwen4-rdna3/model.json)
pins runtime file sizes and SHA-256 values from the fork's
`rdna3/model/SHA256SUMS`. The launcher checks every runtime input on startup.

| Setting | Value |
| --- | --- |
| API | Text only, alias `qwen4-35b-a3b`, bearer from `API_KEY`, loopback port 18080 |
| Read-only tree | `/home/ash/models/qwen4-rdna3`, abliterated v3 GSQ-RCO Q3_K_XXS trunk and native experts |
| PLE | BF16 direct I/O, 40,960,917,696 bytes, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |
| Capacity | 3 × 262,144 tokens including output, 786,432 total |
| KV | q4_0, 180,224 resident cells per slot, prefix mapping, fixed allocation, no prefill borrowing |
| Admission | 10,240 resident experts required, mapped main session, slim slots, 1,024 MiB VRAM reserve |
| Host | 8 GiB reserve, 40 GiB cgroup ceiling including swap, unlimited memlock |
| Prefill | 1,024 tokens, `--prompt-cache 6` (multi-turn prefix reuse), conversation cache off |
| Decode | M3 graph/QSA/fuse/stagefuse/verify/rows + `SH_STREAM` + `SIDE_MIXER=1`, exact batched MTP (`--mtp-q4 all` + `draft_vocab.bin`), suffix-first fast-skip cap 8, depth 1, overlap on, spec 4 |

For Pi, merge this entry into `~/.pi/agent/settings.json`. The reserve
leaves 176,128 tokens before compaction, 4,096 below the 180,224 resident
budget. Count tools and messages in that allowance.

```json
{
  "compaction": {
    "modelOverrides": {
      "local/qwen4-35b-a3b": { "reserveTokens": 86016 }
    }
  }
}
```

## Local checks

Check running containers first. Wait for live inference to be released by
its operator. Use the following commands individually. Each invocation
uses the sibling checkout's `rdna3/gpu-lock.py`, starts one disposable
Compose container on loopback and removes it on exit. Retry if another
worker holds the lock. The watchdog appends to the fork's benchmark ledger.

```sh
set +x; set -a; . ./.env; set +a
python3 -m unittest discover -s tests -v
python3 scripts/qualify-qwen4-rdna3.py --smoke
# Full qualification requires a separate long GPU window.
python3 scripts/qualify-qwen4-rdna3.py
```

Smoke checks readiness, missing-key 401, alias, chat and restart counts.
Full qualification also checks tools and reasoning in both modes, three
advancing decoder counters at 65,536 and 176,128 tokens, three distinct
codes in each of three approximately 250,000-token prompts and immediate
history replay with a follow-up. Rates exclude prefill and the tail.
The watchdog's per-window foreign clients determine clean versus contended
after excluding this container's own PIDs. A single window is a screen.
Smoke never overwrites earlier full evidence.

## Promotion and rollback

Follow the [deployment workflow](deployment-workflow.md) after qualification
and explicit deployment authorization. Check that the shared target is idle,
the local image matches its pin and the model tree is present. Review the
dry run before deploying. Verify the live image, three slot capacities,
unauthenticated 401 and authenticated chat after the change.

```sh
set +x; set -a; . ./.env; set +a
python3 scripts/project-coolify.py --machine archlinux --recipe qwen4-rdna3 --output .generated/qwen4-rdna3.json
python3 scripts/deploy-coolify.py .generated/qwen4-rdna3.json --dry-run
python3 scripts/deploy-coolify.py .generated/qwen4-rdna3.json --timeout 900
```

To roll back, verify [Avalon's](qwen4-avalon.md) local image and weights
and reproject it onto the same service. Verify its single 262,144-token slot.

```sh
set +x; set -a; . ./.env; set +a
python3 scripts/project-coolify.py --machine archlinux --recipe qwen4-avalon --output .generated/qwen4-avalon.json
python3 scripts/deploy-coolify.py .generated/qwen4-avalon.json --dry-run
python3 scripts/deploy-coolify.py .generated/qwen4-avalon.json --timeout 900
```
