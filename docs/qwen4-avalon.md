# Qwen4-35B-A3B on Avalon (`gfx1100`)

This note covers the Avalon engine migration of the RX 7900 XT Qwen4 endpoint,
the serving profile, the DSH compaction settings that go with it, and the
deployment/rollback path. It complements
[deployment-workflow.md](deployment-workflow.md), which owns the generic Coolify
steps.

## Why Avalon

The Strata recipe (`recipes/archlinux/qwen4-strata`) grows its KV cache
elastically. On this 20 GB card `KvElastic` eventually takes 20-chunk steps
from the resident MoE expert arena, and the HIP context faults with
`Memory access fault by GPU node-1` / `SIGABRT` (Strata issues #7884, #8005,
#8135, #9002; PR #9036). After the fault the Control layer respawns a cold
engine, DSH resends the same transcript, and the fault repeats — the
`529ms` cold-restart loop recorded in issues #1 and #2.

Avalon is a llama.cpp fork for MoE models on one consumer GPU. It computes the
compute and KV reserves up front, keeps the dense weights and KV cache in
VRAM, keeps the routed experts in host RAM, and lends the unused tail of the KV
budget to a VRAM expert cache instead of evicting experts at run time.

## Pinned artifacts

| Item | Value |
|---|---|
| Engine | `freriadoc/Avalon` commit `9c7ae989ac20569224b4a7e0b8a3800b6c177de2` (2026-12-09, `main`; the `qwen4-fixes-2026-12-05` tag is `ebeae3fd`) |
| Runtime | AMD ROCm 10.2.0 rootless archive, `therock-dist-linux-gfx110X-all-10.2.0.tar.gz`, 2,845,535,074 B, SHA-256 `b44d68543cd33d4fa85ecbb386c1ef56177508f7fb3e9feb63857db37e4f4fca` |
| Image | `qwen4-candidate:avalon-9c7ae98-gfx1100`, built by `Dockerfile.qwen4-avalon` |
| Model | `freriadoc/Qwen4-35B-A3B-Avalon-GGUF` at `/home/ash/models/qwen4-avalon` (read-only bind) |
| Files | `Qwen4-35B-A3B-Avalon-IQ4K-0000{1,2,3}-of-00003.gguf` (12,340,568,928 / 11,427,773,088 / 15,360,344,256 B) and `MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf` (926,117,632 B) |
| Quantization | routed experts `IQ4_K`/`IQ5_K`/`IQ6_K` (5.09 bpw), attention/SSM/shared expert `Q8_0`, PLE `Q5_1`, MTP head `Q8_0` |

The image contains only the pinned ROCm user space, `llama-server`, and the
`en-fr` MTP draft vocabulary. The model, the bearer, and any generated tree are
never copied into it. There is no Avalon-published container image or release
binary; the engine is compiled from the pinned commit in a builder stage.

## Serving profile

`scripts/serve-qwen4-avalon.sh` owns the fixed profile; the Compose recipe does
not pass tuning arguments.

| Flag | Value | Why |
|---|---|---|
| `--alias` | `qwen4-35b-a3b` | keeps the stable client model id |
| `--ctx-size` / `--parallel` | `262144` / `1` | one slot so the whole KV tail can feed the expert cache; more slots each keep their KV |
| `--batch-size` / `--ubatch-size` | `32768` / `32768` | issue profile; each prompt runs in the largest ubatch the cache can lend |
| `--cache-type-k` / `--cache-type-v` | `q8_0` / `q4_0` | issue profile |
| `--model-draft` / `--spec-type` | MTP `Q8_0` / `draft-mtp` | MTP speculative decoding |
| `--spec-draft-n-max` | `2` | measured best for this head; Avalon's variable default of 4 is ~10 % slower |
| `--spec-draft-ubatch-size` | `1024` | installer profile |
| `--cache-type-k-draft` / `--cache-type-v-draft` | `q8_0` / `q8_0` | installer profile |
| `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB` | `256` | measured Qwen4 setting: cache experts of 256 KiB and more |

Text only: the vision projector and the optional language-fix LoRA are not
loaded, so the card and host RAM keep their headroom for KV and experts.

Operational constraints:

- **One active worker at a time.** Avalon's single slot is what lets the unused
  KV capacity feed the GPU expert cache, and DSH's prefix/recurrent state hits
  across tool turns only hold when the same slot stays warm. Queue autonomous
  agents; do not fan out concurrent sessions against this endpoint.
- **No second endpoint on `18081`.** Any other model on the card takes the
  expert cache's VRAM and moves Avalon back into the memory-fault regime.
- **Host memory.** The routed experts and the PLE table are ~36 GiB resident in
  host RAM; the Compose recipe caps the container at `40g` (host is 46 GiB) and
  sets `memlock: unlimited` so ROCr can register the arena. Below that budget
  Avalon re-reads experts from disk instead of failing, but prefill and decode
  degrade.
- **Storage.** Model pulls need ~44 GiB free; the canonical tree is
  `/home/ash/models/qwen4-avalon`.

## DSH auto-compaction

`dsh web` disables the host-level `compaction-basic` row and mounts an isolated
instance inside each agent preset. A profile patch such as
`- id: compaction-basic` therefore patches the disabled host row and **has no
effect** on a preset session; the preset's own row never passes through the
boot-time patch index (`packages/bundle/web-app/cordis.patch.yml`,
`packages/bundle/web-app/presets/standard.patch.yml`,
`vendor/include/src/patch.ts`).

The defaults compute the trigger from the routed model's context window `W`
and output cap `O`:

```text
trigger = min(W * 0.8, W - O - 65536)
```

With the route declaring `contextWindow: 262144` and `maxTokens: 32768`, that
is `min(209715, 163840) = 163840` tokens — the issue's 256K long-horizon
profile, leaving a ~98K-token prompt burst inside the server window.

The declaration lives in the `siddixa-dev` workbench config, not in the DSH
checkout:

```yaml
models:
  - id: local/qwen4-35b-a3b
    type: model
    name: local
    params:
      context_window: 262144
      max_tokens: 32768
```

`workbench dsh render --into-profile` writes it into
`~/.dsh/profiles/web/cordis.patch.yml`, from where the route's generated model
entry carries `contextWindow: 262144` and `maxTokens: 32768`. Without the
explicit `maxTokens`, llama-server's listing discloses `n_ctx` but no output
cap, so `O = 0` and the trigger would drift to `196608`. Restarting
`dsh-web.service` is required before a running server picks the profile up.

The fast-loop alternative (compact earlier) is to declare
`context_window: 131072` / `max_tokens: 16384` and keep `-c 262144` on the
server as a hard ceiling; that triggers at `49152` tokens.

## Qualification (2026-12-09)

The deployed instance (image `sha256:208c521c…`, container
`5de311a68319…`, one `262144`-token slot) passed:

- alias/auth: `/v1/models` returns `qwen4-35b-a3b`, no key returns `401`;
- smoke: `Reply with the single word OK` → `OK` in `0.46 s`;
- short decode: `121.6 tok/s` over two 512-token rounds;
- long context: all three needles at `234,451` prompt tokens
  (`234,498` prefilled at `5,654 tok/s`, `119.2 tok/s` decode);
- the Strata crash scenario: an immediate follow-up after the near-full window
  succeeded in `0.23 s` with zero container restarts;
- route: `https://llm.ash-siddiqui.com/v1/models` returns `401` without a key
  from both the public and origin URLs.

Host memory is the tight resource: the 46 GiB host leaves ~3 GiB available
after load, below the upstream installer's 56 GiB comfort threshold. The server
keeps working and does not fault, but a second model on the card or a second
host workload is not affordable. The evidence is in
[`qualification.json`](<../recipes/archlinux/qwen4-avalon/qualification.json>).

## Deploy and rollback

The recipe is `recipes/archlinux/qwen4-avalon` and projects to the same Coolify
resource as the Strata recipe: UUID `7apmlm8onj5j6qzy9gfrnrwr`, service
`inkling`, origin `http://llm.ash-siddiqui.com`, local port `18080`, alias
`qwen4-35b-a3b`. The recipes are exclusive alternatives; never create a second
resource.

```sh
set +x; set -a; . ./.env; set +a
python3 scripts/project-coolify.py --machine archlinux --recipe qwen4-avalon --output .generated/qwen4-avalon.json
python3 scripts/deploy-coolify.py .generated/qwen4-avalon.json --dry-run
python3 scripts/deploy-coolify.py .generated/qwen4-avalon.json --timeout 900
```

Rollback is the Strata recipe on the same UUID:

```sh
# Restore the archived weights first: the Strata launcher refuses rotational storage.
rsync -a /mnt/hdd/models/qwen4-strata-native/ /home/ash/models/qwen4-strata-native/
python3 scripts/project-coolify.py --machine archlinux --recipe qwen4-strata --output .generated/qwen4-strata.json
python3 scripts/deploy-coolify.py .generated/qwen4-strata.json --timeout 900
```

The Strata tree was moved off the NVMe on 2026-12-09 to
`/mnt/hdd/models/qwen4-strata-native`; its three pinned weights still match
their recorded SHA-256 values. The recipe keeps the NVMe bind path because the
launcher rejects a rotational backing device.

A local run uses the same recipe and requires the GPU to be free first:

```sh
API_KEY="${API_KEY:?provision securely}" docker compose -f recipes/archlinux/qwen4-avalon/compose.yaml up -d
```
