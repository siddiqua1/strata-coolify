# E06 warm-cache diagnosis — SOAK-0 tail checkpoint loss

Status: read-only diagnosis. No source edit, no service/GPU/test run.
Evidence: `experiments/qwen4-strata/results/e06-native.log`,
`experiments/qwen4-strata/results/e06-soak.json`,
`experiments/qwen4-strata/results/e06-memory.jsonl`,
candidate config `experiments/qwen4-strata/configs/e06-q4-four-slot.json`,
and the pinned 0.1.74 source in
`.generated/qwen4-strata-0.1.74/source/Strata-119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`.

## 1. What the evidence says

The loss is not a full prompt re-read. It is a **partial carry of one slot's state**:

- Warm SOAK-0 normally resumes at its turn checkpoint:
  `prompt 129616 = 129612 reused + 4 read` (E06 lines 147, 184, 273; `cached_values` 129612).
- The two failures resume only at the **last periodic checkpoint**:
  `slot 3 gave back 114688 tokens ... (its turn checkpoint)` (209, 281)
  `prompt 129616 = 114688 reused + 14928 read in 11710 ms / 9871 ms` (213, 282)
  `114688 = 7 × 16384`, exactly the last periodic `--prompt-cache-every 16384` checkpoint before the turn at 129612. The missing tail is 129616 − 114688 = 14,928 tokens.
- The other three slots and the other rounds retain their turn points (129612/129615/129617 and the 129826 “all it holds” cases). The loss is **specific to SOAK-0 in slot 3** and repeats on its second and later warms (E06 soak rounds 3 and 6).
- E06 soak JSON: rounds 3 and 6 have `cached_values` starting `114688`; round 3 also has no four-decoder window. All 28 requests still return correct answers and 84 needles; this is a **cache/performance defect, not a correctness defect**.
- The failures are immediately preceded by the two **extra solo generations**:
  - 141–142: `slot 3 gave back 129618 tokens ... (all it holds)`, then `prompt 129619 = 129618 reused + 1 read ... 208 generated`.
  - 277–278: `slot 2 gave back 129826 tokens ... (all it holds)`, then `prompt 129827 = 129826 reused + 1 read ... 2 generated`.
  The first failure is at 209; the second at 281 and 282. This correlation is the strongest ownership clue.

Also note a **separate harness gate failure** in the same E06 run: every warm round has
`observed_slot_prompt_tokens = [129616, 129617, 129619, 129621]` while the fixture
expects `[129616, 129616, 129619, 129621]` (`e06-soak.json`), so
`all_warm_rounds_slots_match_soak_documents` is false even on the four good rounds.
That is a `/metrics prompt_tokens` +1 mapping issue, not the 114688 checkpoint loss; see §5.

## 2. Source mechanism

### 2.1 The moving checkpoint

`STRATA_SLOT_CKPT_MOVE=1` is the gfx11 discrete parallel default:

- `engine/include/strata/core/gfx11_extra.hpp:125-130`
- `engine/src/core/arch_defaults.cpp:230`
- `engine/src/program/generate.cpp:574-586`:
  “a batch admission MOVES its own turn checkpoint into the slot instead of copying it …
  The main session's chain no longer holds it … an active slot holding it gives it back like an idle one”.

The move is conditional (`generate.cpp:24384-24428`):

```cpp
const bool move_best = slot_ckpt_move_env() && best != nullptr && !best_lent && !sl.img &&
                       !best->pinned && ((turn_at > 0 && (int64_t) best->ids.size() == turn_at) ||
                                        (int64_t) best->ids.size() == moved_in);
```

and `best` is found only among checkpoints **strictly shorter than the live prompt**
(`generate.cpp:24384-24389`):

```cpp
if (c.ids.size() < live.size() && (best == nullptr || c.ids.size() > best->ids.size()) &&
    std::equal(c.ids.begin(), c.ids.end(), live.begin())) { best = &c; ... }
```

That is sufficient to lose the turn point on an admission where the turn checkpoint equals the
prompt length (or on the same-slot `moved_in` path): the turn stays in the main chain instead of
the slot, or moves out of the slot into the chain and is not moved back. The slot is left with the
periodic 114688 chain; the next request takes the slot as its source and gets
`114688 + 14928 read`.

### 2.2 The partial-slot path

`slot_tokens` and `slot_ck` come from the slot's held ids/checkpoints
(`generate.cpp:19915-19946`); `copy_from_slot` restores only `upto = at->ids.size()` or
`bs[b].ids.size()` (`17503-17516`). A slot left `partial` by a BYIELD/prompt read
(`20527-20530`, `21692`) can be a source at exactly 114688 while the rest of the prompt is read
on the main session. That matches the log line
`the prompt was read in 4 parts, the slots decoding 2617 ms between them` (211), and the
`slot 3 gave back 114688 ... (its turn checkpoint)` line.

The admission/end path also resets the slot:

- `park_slot`/`copy_to_slot` at `generate.cpp:24299-24316`; the slot is reset and its old
  checkpoints are given to the pool after the copy.
- `slot_checkpoint` (`18280-18316`) replaces the slot's checkpoints with the one at the slot's
  current ids.
- `slot gave back` (`20579-20595`) uses `slot_tokens` and `slot_ck`; 114688 with a non-null
  `slot_ck` is reported as “its turn checkpoint”, even though it is only the periodic point.

### 2.3 What the 114688 is not

- It is not a pruned turn point. The turn checkpoint is the newest item; the pin/LRU policy in
  `conv_cache.hpp` protects the root and evicts the least-recently-used non-root, so a cap of 6
  (`generate.cpp:1104`) would not evict the newest turn before the older periodic 114688.
- It is not the `--prompt-cache-tail` item. That flag (`generate.cpp:1146,1367`) adds one extra
  checkpoint at an existing near-tail chunk boundary, requires `--prompt-cache` and
  `--prompt-cache-every > 0`, and is the **first to go** (`conv_cache.hpp:43`). It cannot restore the
  turn at 129612; at best it would shorten the 14,928-token replay.
- It is not the checkpoint pool failing. `STRATA_CKPT_POOL` is dropped-checkpoint **storage reuse**
  (`generate.cpp:14312-14318`, `14394`); the exception lines
  “took 0 checkpoints ready … allocated 1 fresh” (214, 283) show a pool refill, not a checkpoint
  ownership rule. Turning the pool off would allocate more, not preserve the turn.

## 3. Ranked, falsifiable hypotheses

### H1 — `STRATA_SLOT_CKPT_MOVE` moves the turn point out of the slot (most likely)

Mechanism: on the gfx11 default the admission moves the turn checkpoint between main chain and
slot; the strict `c.ids.size() < live.size()` `best` rule and the same-slot `moved_in` path can
leave the slot with only the periodic 114688 chain. The extra solo GEN at 141–142 / 277–278 is the
ownership handoff that makes slot 3 partial.

Prediction: with `STRATA_SLOT_CKPT_MOVE=0`, every warm SOAK-0 slot hand-back becomes
`129612/129616 (its turn checkpoint)`, the following prompt resumes `129612 reused + 4 read` (or
the same small tail), the 11.7 s / 9.9 s 14,928-token replays disappear, and all six warm rounds
show four-decoder windows. The 114688/14,928 pattern should vanish, not just shrink.

Falsified if: the same 114688 + 14928 appears with move off. Then the solo-fallback ownership
(H2) or retention (H3) is causal.

### H2 — BGEN→solo GEN fallback leaves the slot partial / clears its turn checkpoint

Mechanism: the two “all it holds” hand-backs are followed by a **solo** generation on the main
session (141–142, 277–278), not a slot decode. The solo path can overwrite the main session's
branch, and `copy_from_slot`/`copy_to_slot` (17503-17516, 24299-24316) then treat the slot's
partial 114688 state as the source. The ownership of the turn checkpoint is lost at the
fallback boundary, independently of the simple move rule.

Prediction: the failures should disappear when the same requests stay on the BGEN path (or when
the fallback no longer owns/clears the slot checkpoint). An A/B that logs `slot_read`, `partial`,
`moved_in`, and `lent_slot` at the two fallback points should show a slot that is `partial` at
114688 or whose turn checkpoint was moved to the solo/main branch. If `STRATA_SLOT_CKPT_MOVE=0`
does not fix it, this is the next causal layer.

Falsified if: move off fixes both failures while the extra solo GENs still occur; then H2 is not
the primary mechanism.

### H3 — checkpoint retention / tail flag / pool starvation (least likely)

Mechanism: `--prompt-cache` defaults to 6 (`generate.cpp:1104`), `--prompt-cache-every` to 16384
(`1145`), and `--prompt-cache-tail` is not set (`1146`). 114688 is 7×16384; a cap/tail/pool
shortage could drop the turn point and fall back to the periodic chain. The exception requests
also report `checkpoint pool: took 0 ready … allocated 1 fresh` (214, 283).

Prediction: `--prompt-cache-tail` (or a larger `--prompt-cache`, e.g. 8) should retain a point
deeper than 114688 and remove the 14,928 replay; `STRATA_CKPT_POOL_READY=4` should prevent the
pool line. If none changes the 114688 hand-back, H3 is false.

Why it is ranked last: the turn point is the newest item and is not the LRU victim; the tail
checkpoint is explicitly the first to go and only at a near-tail chunk boundary; the pool is
storage reuse, not retention. The observed 114688 is a **movement/partial-slot** signature, not a
cap signature.

## 4. Recommended single lever

**Set `STRATA_SLOT_CKPT_MOVE=0` for the next A/B, with the existing gfx11 parallel stack otherwise
unchanged.**

```sh
# same image, weights, --batch 4, --max-context 131072, --kv q4_0,
# --kv-resident 20480, --expert-cache auto, --vram-reserve-mib 3072,
# --prefill 4096, --prompt-cache 6, --prompt-cache-every 16384
STRATA_SLOT_CKPT_MOVE=0
# keep the pool that the gfx11 stack already sets:
STRATA_CKPT_POOL=1
STRATA_CKPT_POOL_READY=4
```

Why this is the safest first lever:

- It changes only the checkpoint handoff (move → copy); it does not change tokens, K/V bytes,
  sampling, batch windows, expert residency or the `--prompt-cache` policy.
- The copy path is the pre-existing behavior (`copy_to_slot`, `copy_from_slot`) and the engine
  already supports it; no source patch.
- It keeps the pool on (`STRATA_CKPT_POOL=1`) for the same allocation reuse; the gfx11 default
  already sets it, so explicit is belt-and-braces.
- Cost is host-side: the comment at `generate.cpp:574-575` puts the moved turn at **~112 MB of
  host vectors**. Four slots worst case ≈ 448 MiB transient; E06 has 6.57 GiB host available
  (minimum in `e06-memory.jsonl`) and a 3 GiB floor, so the copy stays above the floor. VRAM/KV
  footprint is unchanged; no extra GPU cache or expert slots.
- It is directly falsifiable: one env, same seven rounds, compare `slot 3 gave back` and
  `cached_values`.

Expected A/B result under H1:

- `slot 3 gave back 129612/129616 (its turn checkpoint)`, not 114688.
- SOAK-0 warm `cached_values = 129612`, `reused 129612 + 4 read`; no 11.7 s / 9.9 s replay.
- All six warm rounds have a four-decoder window and near-full reuse (assuming the separate
  `slots_match` issue below is also fixed).
- Host minimum stays above 3 GiB; VRAM maximum stays under the 18.5 GiB cap.

If H1 is false, do **one** next A/B, not several at once: H2 first
(`STRATA_BATCH_SELF_COMMIT=0`, with the rest unchanged) because the two extra solo GENs correlate
with the failures; H3 (`--prompt-cache-tail`, then `--prompt-cache 8`) only if the ownership
tests are negative. Do not stack `STRATA_SLOT_CKPT_MOVE=0` with `--prompt-cache-tail` in the first
A/B; that would make the cause ambiguous.

### Why not `--prompt-cache-tail` first

`--prompt-cache-tail` adds one extra checkpoint at an existing near-tail **chunk boundary**
(`generate.cpp:1367`), and the retention policy drops it first
(`conv_cache.hpp:43`). It does not restore the turn at 129612; it can only reduce the 14,928-token
replay. It also adds one checkpoint's host/slot budget. It is a useful H3 probe, not the first
fix.

### Why not `--prompt-cache` limit first

The default 6 already retains the newest turn in the normal path; the turn is not the LRU victim.
Raising it to 8 adds checkpoints (host memory) without addressing the move/partial-slot ownership.
It is an H3 probe only.

### Why not `STRATA_CKPT_POOL=0`

The pool is storage reuse for dropped checkpoints (`generate.cpp:14312-14318`); disabling it
does not change which checkpoint the slot holds and may increase allocation cost. Keep it on.

## 5. Separate harness blocker found in E06: `/metrics prompt_tokens` +1

`e06-soak.json` shows `all_warm_rounds_slots_match_soak_documents = false` on **all** warm rounds,
including rounds 1, 2, 4, 5 where reuse and four-decoder windows are good:

```text
observed: [129616, 129617, 129619, 129621]
expected: [129616, 129616, 129619, 129621]
```

The four request `usage.prompt_tokens` are exact (129616/129619/129621/129616), and
`all_prompt_token_counts_exact` is true. One slot's `/metrics live.slots[].prompt_tokens` is
129617, one more than the request prompt. The `FourDecoderWindow` stores that value in
`last_prompt_tokens`, and `slots_match` compares it exactly, so the gate can never pass. This is a
**metrics/slot mapping** issue, not the 114688 checkpoint loss. It is likely the slot's live
sequence includes the admission/first token for the slot that continued through the BGEN→solo
fallback; the `+1` is not a prompt token the request reported.

Fix independently: compare the multiset with a documented `+1` allowance for one slot, or map
slots to requests using the request `usage.prompt_tokens`/held tokens rather than the raw
`/metrics prompt_tokens`. Do not hide the checkpoint diagnosis behind this gate; it is a second,
independent reason E06 could not pass.

## 6. Host/GPU guard bounds for the recommendation

E06 actuals (`e06-memory.jsonl`, 968 samples):

- max `vram_total_used_bytes` = **17.038 GiB**; cap **18.5 GiB**, reserve 3,072 MiB; no breach.
- min `host_available_bytes` = **6.569 GiB**; floor **3 GiB**; no breach.

`STRATA_SLOT_CKPT_MOVE=0`:

- No VRAM/KV change: the same slot K/V bytes and the same 4×0.70 GiB pinned KV; expert cache
  (7,054 slots, 11,462 MiB), arena 16,640 MiB and `vram_free_mib` stay as in E06.
- Host-side copy of the turn checkpoint: ~112 MiB per admission (comment at 574-575); four
  concurrent worst case ~448 MiB. Host minimum 6.57 → ~6.1 GiB, still >3 GiB.
- No extra GPU state or expert allocation; no extra checkpoint in the cache; no `--prompt-cache-tail`
  or `--prompt-cache` increase needed.
- The copy is transient; after admission the slot copy is the same bytes as the move. Monitor
  host available and VRAM in the A/B; the guard should remain untouched.

If H3 is probed later, `--prompt-cache-tail` adds one checkpoint (host only, roughly ~112 MiB,
within the same E06 headroom); `--prompt-cache 8` adds two (roughly ~224 MiB). Neither changes the
GPU cap, but both are less targeted than H1.

## 7. Answer

**Most likely cause:** `STRATA_SLOT_CKPT_MOVE=1` (gfx11 default) moves/loses the SOAK-0 turn
checkpoint at the BGEN→solo/partial-slot boundary, leaving the slot with the last periodic
checkpoint at 114688 = 7 × 16384; the next warm reads the 14,928-token tail. The extra solo GENs at
141–142 and 277–278 are the ownership fingerprint.

**One safe lever:** `STRATA_SLOT_CKPT_MOVE=0` (keep `STRATA_CKPT_POOL=1`), no source patch. A/B the
same E06 config and check that slot 3 hands back 129612/129616 and resumes 129612 + 4, not 114688 +
14928. Host/VRAM stay within the 26 GiB / 18.5 GiB guard; the copy costs ~0.45 GiB host transient.

**Second blocker before qualification:** fix the `/metrics prompt_tokens` +1 mapping that makes
`slots_match` false on all warm rounds, even after the checkpoint fix.
