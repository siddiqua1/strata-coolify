# Qwen4-35B-A3B on Strata 0.2.26 — release facts and the offline UD-IQ4_XS bring-up

Research note, 2026-12-04. **No GPU work, no downloads and no service changes were made for this
note.** Everything below was read from the pinned release sources, the Control bundle and the Hugging
Face APIs; commands are written for a later maintenance window.

Decision recorded here: **4 × 128K concurrent (524,288 cells total), Loop deferred, no `.strata`
Compact**. Primary weights are **Unsloth `UD-IQ4_XS`** (Q4, accepted); **`UD-IQ3_XXS`** (Q3) is the
smaller fallback. The existing `Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB, plain K-quant) is **not** an
artifact Strata accepts.

Relation to the other Qwen4 docs: `docs/qwen4-35b-a3b-plan.md` describes the **currently deployed
llama.cpp `b12973` stack** (plain GGUF, `N_CPU_MOE`, `--kv-unified`); this note is about the
**Strata 0.2.26 migration**, which is a different engine, a different file layout and a different
serving contract. Nothing here changes the running stack.

---

## 1. Pins (verified)

| Item | Value |
|---|---|
| Release | **v0.2.26**, published 2026-12-04T15:58:49Z — <https://github.com/Niko1221/Strata/releases/tag/v0.2.26> |
| Tag object → commit | `6a8d154877807874357b78b5f495bb201d841501` (annotated) → **`119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`**, 2026-12-04T13:44:16Z |
| `main` HEAD | `067c61cde981cb20703cad2961608107b644a8a5` — **one commit after the tag**, README only (“Qwen4-35B-A3B first in Models”) |
| App / Terminal | 0.2.26 |
| Control | **0.1.74**, `COMMIT` = `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3` |
| Qwen4 engine component | `strata-q4-lite` **0.1.74**, `engine-component.json`: backend `hip`, archs **gfx1100, gfx1101, gfx1102**, build `b57bcbc45e1a+rocm`, `hipblaslt_version` 100200. One component, two programs: `strata` (qwen4exp engine — the Unsloth GGUF path) and `strata-q4-lite` (standalone host — the `.strata` tiers) |
| `.strata` packs / side files | `strata-engine/Qwen4-35B-A3B-Strata` @ **`e41f3637798568c4e0f7844bf14c217bbbe0f69e`** (2026-12-04T13:14Z) — <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata> |
| Unsloth GGUFs | `unsloth/Qwen4-35B-A3B-GGUF` @ **`85a51187d937d87d799be9a10fa30732ee31432c`** |
| Base model | `Qwen/Qwen4-35B-A3B` (tokenizer copy pinned at rev `849378c8`, per `qwen4_family.TOKENIZER_FILES` comment) |
| Author announcement | <https://x.com/coldniko/status/2128881917902660037> (links the v0.2.26 tag) |

Source of truth for the numbers: `terminal/strata_control/qwen4_family.py`, `qwen4_fit.py` and
`terminal/setup.py` at the commit above (extracted under
`.generated/qwen4-strata-0.1.74/{control,source/Strata-119f81f2…}`).

---

## 2. Which weights Strata 0.2.26 accepts

`GGUF_BUILDS = ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS")` — those three Unsloth quants only, plus the
three `.strata` tiers. This matches the author’s own wording: *“Supports only Unsloth’s Q4 and Q3
packs and .strata quantizations. I’ll add more quant support in the next update.”*

| Build | Download | Quality vs BF16 (top-1 / KL) | 20 GB gfx1100 |
|---|---:|---|---|
| `UD-Q4_K_XL` | shard1 24.72 GB + shard2 11.52 GB | 97.69 % / 0.0153 | hybrid, ~26 GiB ask → spills |
| **`UD-IQ4_XS`** | **shard1 20.52 GB + shard2 11.52 GB** | **97.05 % / 0.0207** | hybrid, ~22 GiB ask at one 128K slot |
| `UD-IQ3_XXS` | shard1 17.21 GB + shard2 11.52 GB | 96.44 % / 0.0337 | resident at one 128K slot |
| `.strata` Compact | 11.49 GB + PLE-Q4 11.52 GB | 89.29 % / 0.2131 | **rejected for this box** (below the Q3 allowance) |
| `.strata` Balanced / Ultra | 22.64 / 28.08 GB | 96.79 / 97.62 % | HIP floors 22 / 29 GiB → do not start on 20 GB |

`UD-IQ4_XS` is the Q4 choice: same two-shard shape as Q4_K_XL, ~4 GB smaller trunk, and the same
prepared-file pipeline. Quality note from the card’s own method: 36 prompts × 160 tokens, one test set.

---

## 3. Downloads (exact)

Base: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/`

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (shard 2 = PLE table, identical in all quants) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| *(alternative)* `UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | 17,214,963,808 | `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` |
| *(alternative)* `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| optional pictures `mmproj-BF16.gguf` (repo root) | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

Keep the two shards under exactly these names in one folder. The packer is pointed at the trunk view
you generate; the engine reads the PLE table from the shard 2 you name with `--ple-gguf`, so that
file must stay on disk.

Disk budget for `UD-IQ4_XS`: 32.0 GB download + ~20.0 GB trunk view (estimate: `GGUF_QUANTS`
marks `trunk_view` for IQ4_XS as an ESTIMATE 20,000,000,000 B, not yet measured) + ~0.8 GB pack =
**~53 GB peak**. `UD-Q4_K_XL` is ~66 GB.

No MTP sidecar is downloaded for this build: the drafter is built at install from the Qwen repo
(`tools/mtp_fetch.py` → `mtp_pack.py` → `mtp_rt.py`, 923 MiB runtime). We are not using MTP in the
first bring-up (`"drafting": "off"`, plain `--spec 2`).

---

## 4. Offline preparation pipeline (exact commands)

Tools come from the pinned source or the Control bundle:
`$S = .generated/qwen4-strata-0.1.74/source/Strata-119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`,
interpreter `control/python/bin/python3` (3.12, numpy 2.5.3) or the host `python3` (numpy 2.5.4).

```sh
S=.generated/qwen4-strata-0.1.74/source/Strata-119f81f2eff98c9a4516fe563c90cb51ff9fd9f3
PY=.generated/qwen4-strata-0.1.74/control/python/bin/python3   # 3.12 + numpy; host python3 + numpy also works
M=/home/ash/models/qwen4-35b-a3b                     # host staging = /models/qwen4-35b-a3b in the container
P=/home/ash/models/strata/qwen4/packs/qwen4-35b-a3b-ud-iq4_xs   # host staging = /data/packs/...

# 1. trunk view: 41 blocks (40 trunk + in-file MTP block blk.40) -> 40 blocks, merged tensors split
$PY $S/terminal/tools/qwen4_split_gguf.py \
    --gguf $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --out  $M/trunk40-ud-iq4_xs.gguf

# 2. pack: experts stay in GGUF form, dense/float tensors converted, tokenizer exported
$PY $S/terminal/tools/iq_pack.py \
    --gguf $M/trunk40-ud-iq4_xs.gguf \
    --out  $P --compat-bf16

# 3. expert profile: uniform 40 layers x 256 experts (STRP v1, 81,944 B)
$PY $S/terminal/tools/qwen4_neutral_profile.py $M/expert-profile-40x256.bin
#    (equivalent: $PY $S/terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256)
```

Verified locally (static): `qwen4_split_gguf.py --help` and `iq_pack.py --help` both run under the
bundled interpreter; `iq_pack` arguments are `--gguf --base --out --skip-experts --compat-bf16
--experts-bin`.

What each step does (from the tool docstrings and `setup.py:11394`):

- **`qwen4_split_gguf.py`** reads shard 1, requires `general.architecture == "qwen4exp"`, sets
  `qwen4exp.block_count` to 40 and drops `nextn_predict_layers`, cuts `attention.compress_ratios`
  and `attention.recurrent_layers` to the trunk, and splits `attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_{attn,ffn}_down_inject` along the output dimension in llama.cpp’s order. Quantized rows are
  byte-exact slices, not re-quantized. It writes a normal single-shard GGUF; the PLE table is left
  out on purpose.
- **`iq_pack.py --compat-bf16`** writes `index.txt`, `dense.bin`, `native_experts.txt`,
  `conversions.json`, `compat-bf16.json` and `tokenizer/`. The experts are **not** copied
  (`native_experts.txt` points into the shards; no `experts.bin`). `--compat-bf16` is required for
  files whose small projections are stored as F32/F16/Q8_0 while the engine reads BF16 — it
  round-to-nearest-even dequantizes them and records every conversion; it does **not** reconstruct
  the original BF16 weights. Never add `--experts-bin` (it would write a second copy of the experts).
- **`qwen4_neutral_profile.py`** writes the `STRP` v1 uniform ranking (same bytes as
  `qwen4_family.write_uniform_profile`).

Prepared-check used by setup: `$P/native_experts.txt` exists **and** `$P/tokenizer/vocab.json`
exists. The engine is started with `--pack $P`.

---

## 5. Tokenizer sources

Two paths, in setup’s order:

1. **Pack export (primary).** `iq_pack` exports `tokenizer/` from the trunk GGUF via
   `tools/strata_tokenizer.py` (`tokenize.extract`). The GGUF’s `tokenizer.ggml.pre` is `qwen4`,
   which Strata maps to the `qwen35` splitting rule with `ignore_merges=true` (llama.cpp
   `src/llama-vocab.cpp`), so the GGUF copy is authoritative.
2. **HF four-file fallback** (`qwen4_tokenizer_dir`): if `tokenizer/vocab.json` is missing, the
   control looks for the four published files — beside the model, in `<models>/tokenizer/`, in
   `<packs>/tokenizer-hf`, or downloads them from the configured source base (`tokenizer/<name>`) —
   checks each at its pinned size and SHA-256, then runs
   `strata_tokenizer.extract_hf(raw, out.parent, pre="qwen35")`:

| File (HF `strata-engine/Qwen4-35B-A3B-Strata` @ `e41f3637…`, folder `tokenizer/`) | Bytes | SHA-256 |
|---|---:|---|
| `tokenizer.json` | 13,305,274 | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |
| `tokenizer_config.json` | 8,645 | `316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9` |
| `chat_template.jinja` | 11,897 | `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0` |
| `generation_config.json` | 201 | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |

`tokenizer.json` has no shipped copy — without it setup reports the tokenizer missing. The run
config’s `"tokenizer"` key points at the converted directory (`…/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer`,
containing `vocab.json`, `merges.txt`, the converted `tokenizer.json`, `chat_template.jinja`).
Stop ids come from `generation_config.json`: 248046 (`<|im_end|>`), 248044 (`<|endoftext|>`).

---

## 6. Memory math for a 20 GB card / 46 GiB RAM

Constants (`qwen4_fit.py`): trunk `UD-IQ4_XS` 19.11 GiB; `UD-IQ3_XXS` 16.03 GiB; PLE shard 10.73 GiB;
work 1.5 GiB; OS reserve 6 GiB; MTP runtime 0.90 GiB; GDN state 60 MiB per sequence; K/V int8
**10,560 B/token** plus the QSA indexer **1,280 B/token** ⇒ `kv_gib(ctx, parallel) =
(ctx × 11,840 + 62,914,560) × parallel / 2^30`.

| ctx (per conversation) | 1 slot | 4 slots |
|---|---:|---:|
| 131,072 | 1.50 GiB | **6.02 GiB** |
| 524,288 | 5.84 GiB | — |

Control’s own rule at one 128K slot (`gguf_plan(20, 46, ctx=131072, kv=int8, build=UD-IQ4_XS)`):
**22.11 GiB VRAM / 18.84 GiB RAM, mode hybrid**. Re-deriving for `--batch 4` by swapping the 1.50 GiB
slot for 6.02 GiB:

| Build, 4 × 128K, int8 KV | VRAM ask | Expert spill | RAM (PLE + spill + pinned KV + OS) |
|---|---:|---:|---:|
| **UD-IQ4_XS** | 19.11 + 6.02 + 1.5 = **26.6 GiB** | ~6.6 GiB if all KV lives on the card; ~1–2 GiB with `--kv-resident 32768` | ≈ **23–25 GiB** |
| UD-IQ3_XXS | 16.03 + 6.02 + 1.5 = **23.6 GiB** | ~3.6 GiB (≈0 with `--kv-resident`) | ≈ **22–23 GiB** |
| UD-Q4_K_XL | 23.02 + 6.02 + 1.5 = **30.5 GiB** | ~10.6 GiB | ≈ **27–29 GiB** |

Notes:

- `--kv-resident N` (elastic K/V) is what makes this work: `N` cells stay on the card, older pages
  stream to pinned host RAM. For a 20 GiB card at ≥64K, Control’s `unsloth_kv_resident_default`
  returns **32768**. With four slots the pinned share is ≈ (524,288 − 4×32,768) × 11,840 B ≈
  **4.6 GiB** if the window is per slot (≈5.6 GiB if global) — budget 5–6 GiB. The engine also prints
  its own choice at start.
- The PLE table (`--ple-gguf`, shard 2) is read with **`--ple-io direct` by default**: the mapping is
  released after the header parse and each row comes from an **unbuffered `O_DIRECT` pread** on a
  worker pool (`engine/src/platform/direct_file.cpp`), i.e. it bypasses the OS page cache. That is
  why the PLE table costs no resident RAM by default, and why an NVMe SSD matters. `--ple-io mmap`
  maps the file (page-cache backed); `--ple-io ram` maps it and **locks** every page (~10.73 GiB
  resident). The engine switches from direct to mmap automatically if direct measures slow; do not
  lock the table on this box.
- The box has 46 GiB total and ~26 GiB free while the current stack runs. At ~23–25 GiB for IQ4_XS
  **the current inference service is stopped for the window** (planned maintenance); no other
  service is touched, and it can be restarted immediately after. IQ3_XXS is the safer pick if
  46 GiB must include more headroom.
- The pack itself is small: `dense.bin` (~0.8 GB) is loaded at start and the experts are not in it
  (they stay in the shards). `--pack` is a path to the prepared directory, not a model copy.

**Correction carried into this note.** An earlier draft estimated “Compact + Loop at 512K ≈ 18.2 GiB
with int8 KV”. That number is superseded: a source audit of the Loop path (`q4_loop`, `SessionState`)
**derives** that the add-on adds **~40 % to the per-sequence K/V and recurrent state** (each extra
pass gets its own isolated GDN/QSA state) and a **~0.27 GiB FP32 adapter** for `T=2`. These are
static derivations, not measurements. Use the control’s formula above plus those two terms if a Loop
plan is ever revisited; do not reuse the 18.2 GiB figure.

---

## 7. Full engine arguments (HIP, 4 × 128K)

`qwen4_family.gguf_engine_args(...)` for `UD-IQ4_XS`, `backend="hip"`, `ctx=131072`, `kv="int8"`,
`vram_gb=20`, `ram_gb=46` produces this order; the only manual addition is `--batch 4`:

```sh
/opt/strata/engine/strata --serve \
  --pack            /data/packs/qwen4-35b-a3b-ud-iq4_xs \
  --native          /models/qwen4-35b-a3b/trunk40-ud-iq4_xs.gguf \
  --native-dense-gguf /models/qwen4-35b-a3b/trunk40-ud-iq4_xs.gguf \
  --ple-gguf        /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile  /models/qwen4-35b-a3b/expert-profile-40x256.bin \
  --expert-cache auto --prefill 4096 --vram-reserve-mib 512 \
  --kv int8 \
  --spec 2 \
  --max-context 131072 \
  --kv-resident 32768 \
  --batch 4
```

Flag notes:

- `--expert-cache auto` is the VRAM tier, sized by the engine from what is free after the weights,
  the sessions and the KV state, minus `--vram-reserve-mib` (the reserve covers the CUDA graphs, the
  hit scratch and the head — `generate.cpp` option comment, plan v0.3 P4). The fixed form is a
  **count of expert blobs, not MiB**: `--expert-cache N` keeps N expert blobs resident in VRAM and
  computes their rows on the card (help text at `generate.cpp:1473`); the parser is
  `auto → -1, else atoi(value)`, so `auto` is the only word. Do not hand-pick N before measuring;
  the per-slot session/KV arithmetic under `--batch 4` is the capacity agent’s job.
- `--vram-reserve-mib 512` is Control’s value (`GGUF_RUN_ARGS`); the engine’s own default is 700.
  Raise it if the desktop needs VRAM.
- `--prefill 4096` is Control’s value for this engine on HIP (the standalone q4-lite host defaults to
  1024-token chunks; not used here).
- `--spec 2` is mandatory with a native pack even without a drafter (`GGUF_PLAIN_SPEC`). With MTP it
  becomes `--mtp <rt> --spec 3 --spec-min-p 0.5`.
- **There is no `--threads` flag on this engine** (the arg parser has none; `--threads` is only in
  the standalone q4-lite “accepted and ignored” list). CPU work is the expert fetch arena: override
  its worker count with `"env": {"STRATA_FETCH_THREADS": "<n>"}` only if expert reads are the
  bottleneck (the engine picks a default otherwise). `--aux-cpus` moves thread placement only. On a
  RAM-limited host, `--resident-budget-gib N` is a **host-RAM** budget for the resident expert copy
  (setup’s default is RAM − 17 GiB; from 64K context the KV cache counts against it; the engine keeps
  a 4 GiB headroom on top). It **implies `--mmap-experts`** (`generate.cpp:4445`), not the reverse,
  and it does not bound the VRAM tier above; `N=0` means “SSD tier, no resident copy”.
- Do not add `--vision` for this build unless `mmproj-BF16.gguf` is present and a `"vision"` section
  is in the config; the GGUF path does support pictures, the `.strata` path does not.
- `--parallel` is **not** an engine flag (only `--batch` / `--slots`); the config key `parallel` is
  the server’s accounting.

---

## 8. Official Control run config (hand-written, same keys setup writes)

`strata-<tag>.json`. `setup.py` writes this shape (`install_qwen4_gguf`), so a hand edit stays
compatible with `strata launch` / `strata serve`. Unlike setup we point `exe` at the **program
explicitly** — no `component:` reference, which only resolves inside an app-managed install:

| Root | Container path used here | Host staging path |
|---|---|---|
| `$ENGINE` | `/opt/strata/engine` | `.generated/qwen4-strata-0.1.74/engine` (the extracted 0.1.74 hip-rx7900 package) |
| `$MODELS` | `/models/qwen4-35b-a3b` | `/home/ash/models/qwen4-35b-a3b` (the two Unsloth shards, the trunk view, the profile) |
| `$DATA` | `/data` | `/home/ash/models/strata/qwen4` (`packs/`, log) |

```json
{
  "exe": "/opt/strata/engine/strata",
  "args": [
    "--pack", "/data/packs/qwen4-35b-a3b-ud-iq4_xs",
    "--native", "/models/qwen4-35b-a3b/trunk40-ud-iq4_xs.gguf",
    "--native-dense-gguf", "/models/qwen4-35b-a3b/trunk40-ud-iq4_xs.gguf",
    "--ple-gguf", "/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile", "/models/qwen4-35b-a3b/expert-profile-40x256.bin",
    "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512",
    "--kv", "int8",
    "--spec", "2",
    "--max-context", "131072",
    "--kv-resident", "32768",
    "--batch", "4"
  ],
  "cwd": "/opt/strata",
  "tokenizer": "/data/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer",
  "model_name": "qwen4-35b-a3b-ud-iq4_xs",
  "arch": "qwen4exp_q4_lite",
  "log": "/data/strata-qwen4-ud-iq4-xs.log",
  "lib_dirs": ["/opt/strata/engine"],
  "port": 18090,
  "host": "127.0.0.1",
  "backend": "hip",
  "parallel": 4,
  "drafting": "off",
  "effort": "low",
  "thinking": "on"
}
```

(`effort` = `low` here is the supported bench floor; the model’s own default is **`high`**
(`qwen4_family.DEFAULT_EFFORT`). Add `"gpu": 0` only if the card must be pinned explicitly — setup
writes that key only for a multi-GPU start or an explicit `--gpu`.)

- `exe` is the **GGUF build’s program, `strata`** (`PROGRAM_BY_SOURCE_BACKEND[("gguf","hip")]`),
  not `strata-q4-lite`; `lib_dirs` must contain the same directory (Control exports it as
  `LD_LIBRARY_PATH`). `component:strata-q4-lite` is what setup writes when the app owns the install;
  it is deliberately not used here.
- `--pack`, `--native`, `--native-dense-gguf`, `--ple-gguf` and `--expert-profile` are the four
  prepared artefacts plus shard 2, all explicitly named. The two `--native*` entries must be the
  **same trunk view**; `--ple-gguf` is the **original shard 2**.
- `"arch": "qwen4exp_q4_lite"` is what makes serve treat it as Qwen4 (chat template dialect, effort,
  refusal list); `model_name` is `qwen4-35b-a3b-` + the build in lower case.
- `"parallel": 4` feeds admission/telemetry; `--batch 4` in `args` is what actually gives the engine
  four slots. Both are needed.
- `effort` must be one of `off|low|high|xhigh` (the server also maps `medium`→`high` and
  `max`→`xhigh` for Qwen4). A request that sends an unsupported level — `minimal`, an empty string,
  or a numeric level — gets **HTTP 400** from the chat template; that is what broke the first
  baseline request. Bench adapter: send `low` (supported floor), or `high`/`xhigh`, or omit.
- Loop keys are absent on purpose (`qwen4_loop`, `loop_direct_t1`): deferred, and not available for
  the GGUF source on HIP anyway (`LOOP_READY[("gguf","hip")] = False`).
- `--serve` is added by the server; do not put it in `args`.

Start and verify:

```sh
strata serve --config /data/strata-qwen4-ud-iq4-xs.json     # or: strata launch --config …
curl -s 127.0.0.1:18090/health | jq .
curl -s 127.0.0.1:18090/v1/status | jq '.concurrency'        # expect serving: 4
grep -m1 "INFO" /data/strata-qwen4-ud-iq4-xs.log             # expect batch_slots=4, context=131072
```

---

## 9. Serving behaviour and limits (Qwen4 engine)

- Endpoints: `/v1/chat/completions`, `/v1/messages` (Anthropic), `/v1/responses`; OpenAI-compatible
  base `http://127.0.0.1:<port>/v1`, model name `qwen4-35b-a3b`.
- Refused by this engine: `logprobs` / `top_logprobs` and `logit_bias` (“not supported by the
  Qwen4-35B-A3B engine yet”); `top_k` is capped at 64. Sampling keys are the base set only
  (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `penalty_*`, `pen_from`, `thinking`).
- Context is **per conversation**: `--max-context 131072` × 4 slots = 524,288 cells. The engine
  reports `INFO … context=… batch_slots=4`; `/metrics` exposes each slot (`live.slots`).
- Slots share the expert cache: every slot’s session takes VRAM from the expert cache, so per-stream
  decode falls as slots rise. The author’s own 3×V100 numbers (QWEN4_35B.md §6–8): 4 slots × 256K
  total → 166.6 tok/s aggregate, 47–72 per stream; 8 slots × 1M total → 200.2 tok/s, 24–51 per
  stream. Our 4 × 128K on one card will be far below that; measure, don’t extrapolate.
- A long prompt read still slows the other slots’ decode; `STRATA_PIPED_CONCURRENT=1` mitigates it
  (author measurement: writers 9–33 → 29–47 tok/s while one 45K prompt reads).
- `.strata`-only limitations do not apply here, but two do: no `hold=`/slot save-restore with
  `--batch`, and the per-request `loop_passes` key is silently dropped when no Loop is loaded.
- Serving an empty/minimal `reasoning_effort` is a 400 from the template — not a server bug.

---

## 10. Author claims vs verified facts

| Claim | Status |
|---|---|
| “Qwen4-35B-A3B is now officially in Strata” (§v0.2.26) | **Verified**: release notes, HF packs, engine component present |
| “Loop boosts quality by around 15 % from base” (tweet) | **Not supported by any published measurement.** The same release’s pack card says the 36-prompt test *“left quality about the same”* and measured −34 % speed on Compact (79–80 → 51–53 tok/s). Treat the 15 % as marketing until a benchmark exists |
| “Only Unsloth’s Q4 and Q3 packs and .strata” | **Verified**: `GGUF_BUILDS` is exactly UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS |
| AMD Linux support (RX 6000/7000/9000, Strix Halo) | **Built, not run as shipped.** Release notes: “the Linux AMD and Linux NVIDIA packages as shipped … not run on a card yet”; RX 7900 XT ran **12 of 36** quality prompts (R9700: 36/36). `ENGINE_PICK` marks RDNA3 `level: compiled` = “built for it, not run with this model yet” |
| Loop on AMD (`strata`+`hip`) | Table says ready; **runtime evidence is R9700 (RDNA4) only**; RDNA2/RDNA3/gfx1151 are compile-checked. Moot here: Loop is off for the GGUF source on HIP |
| `.strata` 512K context | Needle test 3/3 at 512K with Compact and Ultra; hardware not stated in the note |
| Harness adapter | **Not shipped** — the tweet says “next up” |

---

## 11. Risks and open items before the window

1. **gfx1100 is compile-checked, not tested** with this model in the shipped package. Budget a
   first-start smoke test (`--info <trunk> --kv`, then a 4K prompt) before trusting throughput.
2. **RAM is the tight resource**: 46 GiB total, ~23–25 GiB needed for IQ4_XS at 4 slots. The
   **current inference service** is stopped for the window and restarted afterwards; no other
   service is touched. IQ3_XXS is the fallback if the box needs headroom.
3. **Trunk-view size is an estimate** for IQ4_XS (20.0 GB); disk check before unpacking.
4. **`--batch 4` is not wired by setup** for Qwen4: `gguf_engine_args` has no slot flag, and the
   only setup path that turns a parallel count into an engine flag is Inkling’s
   (`build_inkling_import_args`). The run config must carry `--batch 4` by hand. Verify
   `INFO batch_slots=4`; if the engine logs a smaller number, the expert/KV budget could not hold
   four sessions.
5. **`--help` is not usable** on this build: `strata-q4-lite` has no `--help` (prints usage with no
   args), and `strata --help` segfaults after 205 lines on the host (observed by the lead). Probe with
   `--info FILE --kv` instead.
6. **Control reads context for this arch from `--ctx`** (`models.py:167`), while these args use
   `--max-context`. The model list may show no context; it is a display quirk, not a start failure.
7. Quality of IQ4_XS is 97.05 % top-1 on 36 prompts — the author’s own one-set caveat applies.

---

## 12. MTP add-on — exact preparation (GGUF build, no GPU)

MTP is a **speed-only, output-preserving** lever: the drafter proposes, the engine verifies, and for a
greedy request the emitted ids equal the non-draft run (`q4_mtp.hpp`: “greedy: the ids are the plain
greedy ones”; sampled requests go through the host-accept cycle, which keeps the sampler’s
distribution). Runtime artefacts are the same for all three routes: a directory with `dense.bin`,
`dense.txt`, `experts.bin`, `experts.txt`, passed as `--mtp <dir>`.

Three routes, in order of preference for this box:

**A. Control’s own route (smallest runtime, needs network range reads).** Fetches only the 31 `mtp.*`
tensors of the BF16 checkpoint, packs them (q8_0 experts, Q8_0/bf16/f32 dense) and writes a ~923 MiB
runtime — what `setup.py:qwen4_gguf_mtp_rt` does at install:

```sh
$PY $S/terminal/tools/mtp_fetch.py fetch --out $M/mtp-bf16 \
    --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/
$PY $S/terminal/tools/mtp_pack.py --src $M/mtp-bf16 --experts q8_0 --out $M/mtp-bf16/mtp-q8_0.gguf
$PY $S/terminal/tools/mtp_rt.py --gguf $M/mtp-bf16/mtp-q8_0.gguf --out $M/mtp-rt
```

Pin: `Qwen/Qwen4-35B-A3B` @ `849378c8db0d4537b7c6731738147378729d8920` (`qwen4_family.HF_REVISION`).
Transfer: only the `mtp.*` ranges; control budgets **5.2 GB** temporary (`GGUF_MTP_FETCH_BYTES`,
ESTIMATE), deleted after the runtime is written. `mtp_fetch` refuses a proxy answer that is not a 206
with the exact `Content-Range`, but note the hash table is pinned to Qwen3.8-Flash-Next
(`PINNED_REVISION de4b8e4d…`): with `--repo` pointing at Qwen4 the tensors are **not** checked against
those SHA-256s (`mtp_fetch.py:53`), and `mtp_fetch verify` must not be used for this repo. The pin
that does apply is the revision in the URL (`849378c8…`).

**B. One pinned sidecar (single file, no range logic).** The Unsloth Q8_0 MTP GGUF:

```sh
# 2,006,805,984 B, sha256 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
curl -L -o $M/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
$PY $S/terminal/tools/qwen4_mtp_rt.py --gguf $M/mtp-Qwen4-35B-A3B-Q8_0.gguf --out $M/mtp-rt --experts q8_0
```

`--experts native` keeps the file’s own Q8_0 blocks; `q8_0` re-quantizes to the same width.
`qwen4_mtp_rt.py` maps `nextn.*`/`blk.<trunk>.*` to the runtime names (`fc_embedding`/`fc_hidden`,
hyper-connection mixer, `[gate|up|down]` native experts). This is the route the QWEN4 doc measured
(“the drafter is 1.96 GB of VRAM; `STRATA_MTP_STAGE0=1` puts it on the first card”).

**C. Zero download — only if the IQ4_XS shard 1 carries the MTP block.** Not guaranteed: the
ggml-org `Qwen4-35B-A3B-Q4_K_M.gguf` on this box reports `block_count = 40`, no
`nextn_predict_layers`, and **no `blk.40` tensors** (checked with the bundled `gguf` reader) —
llama.cpp’s converter drops the MTP head (`supports_mtp_export = False`, `mtp_pack.py` docstring).
Unsloth’s UD file in `QWEN4_35B.md` had `block_count` 41, so IQ4_XS probably does, but check first:

```sh
$PY - <<'EOF'
import sys; sys.path.insert(0,'$S/terminal/tools')
from _paths import gguf_lib; g=gguf_lib()
r=g.GGUFReader('$M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')
m={k:f.contents() for k,f in r.fields.items() if not k.startswith('GGUF.')}
print('block_count', m.get('qwen4exp.block_count'), 'nextn', m.get('qwen4exp.nextn_predict_layers'))
print('blk.40 tensors', sum(1 for n in r.tensors.keys() if n.startswith('blk.40.')))
EOF
# if >0:
$PY $S/terminal/tools/qwen4_mtp_rt.py --gguf $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --out $M/mtp-rt-iq4xs --experts q8_0
```

The in-file block is quantized at the tier’s own precision, so its acceptance is unmeasured; A or B
is the reference.

**Wiring (4 × 128K):** add to the §7/§8 argv `--mtp /models/qwen4-35b-a3b/mtp-rt --spec 3
--spec-min-p 0.5 --batch-mtp` (`--batch-mtp` is what gives the **slots** drafts). Without it, a
request alone drafts (solo path) and a batch window does not — which is the “batch no MTP” the
first soak saw.

**Memory.** Runtime file 923 MiB (A) but the drafter’s draft head and buffers add ~1 GiB: the doc
measured **1.96 GB of VRAM**; control’s fit rule counts 0.90 GiB (`GGUF_MTP_BYTES`). Budget **~2
GiB** on the 20 GB card — that comes straight out of the expert cache, so expect the IQ4_XS spill in
§6 to grow by ~1 GiB.

**`--batch-mtp` limits (source: `generate.cpp:8199-8230`).** It is dropped with a warning unless:
`--batch ≥ 2`, `--mtp` set, `--spec ≥ 2`, `--serve`, one GPU (or every stage of a layer split on its
own GPU, no helper expert caches), and **no `--batch-groups`** (`--batch-groups 1` or
`STRATA_BATCH_MTP_SERIAL=1` keeps serial windows). Not on Metal. Each slot verifies **one** proposal
per window, so a 4-slot window is 4×(token + 1 draft) = **8 rows**, exactly the narrow window
(`kVerifyNarrowT`); more slots leave no row for a draft. Per-request stats come back as
`draft_n` / `draft_n_accepted` (`BDONE`), which `tools/strata_bench.py` already records as
`drafts_offered` / `drafts_accepted`.

**Prompt lookup is already on without MTP.** `--suffix-draft` defaults to **3**, so `--spec 2`
becomes a 4-token lookup window (`mtp_max_t` stays 2 for MTP; `generate.cpp:5253`). The larger
`--lookup-max-t` default of 12 applies only to a narrow 8-row build, serve, one GPU, **no batch** —
so with `--batch 4` the suffix drafter runs at the `--spec+2` window and only for solo requests.
That is why the logs show “accept 2/18” on the repeated template early and mostly 0 on novel text:
that is prompt lookup, not MTP.

**Greedy parity fixture (recommended before the soak).** No MTP-specific parity harness ships in
0.2.26. Use the existing pattern: fixed prompts, `temperature 0`, `--suffix-draft 0` to isolate MTP,
run once with `--mtp` off and once on, and require byte-identical ids plus `draft_n_accepted > 0` in
the second run (`tools/batch_test.py` already does the solo-vs-batch token equality;
`tools/conversation_cache_parity.py` is the A/B/A gate pattern, GPU-window only). Compare ids, never
logits or token counts, since the two runs use different window sizes.

---

## Appendix — source map

| Question | File |
|---|---|
| Builds, sizes, sha256, loop/KV readiness, engine args | `terminal/strata_control/qwen4_family.py` |
| Fit rule, context menus, KV bytes, `gguf_plan`, GPU table | `terminal/strata_control/qwen4_fit.py` |
| Install pipeline, tokenizer, config shape | `terminal/setup.py` (`install_qwen4_gguf`, `qwen4_gguf_prepare`, `qwen4_tokenizer_dir`) |
| Trunk view / packer / profile | `terminal/tools/qwen4_split_gguf.py`, `iq_pack.py`, `qwen4_neutral_profile.py` |
| Engine CLI (`--batch`, `--kv-resident`, `--expert-cache`, `--ple-io`) | `engine/src/program/generate.cpp` |
| MTP drafter (fetch / pack / rt) and the sidecar converter | `terminal/tools/mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py`, `qwen4_mtp_rt.py` |
| Prompt lookup / `--batch-mtp` gates | `engine/include/strata/core/lookup_default.hpp`, `engine/src/program/generate.cpp:5253,8199` |
| Standalone `.strata` host (single-stream protocol) | `engine/src/q4lite/q4_main.cpp`, `q4_serve.hpp` |
| Serving gates (refusals, loop keys, slots) | `terminal/serve/server.py`, `serve/qwen4_kind.py` |
| Public narrative + measurements | `docs/QWEN4_35B.md`, `docs/UNSLOTH_Q4.md`, `docs/SETTINGS.md`, v0.2.26 release notes |
