# Strata 0.1.70 bounded-KV engine: build and provenance

Snapshot **2026-12-01**. This note describes the source-built 0.1.70 candidate
and its scoped patch. **No Docker build, GPU start, inference, or model download
was performed for this candidate.** It inherits the previous 0.1.66 build and
COMGR-packaging history, not a successful 0.1.70 run. The host ROCm clang was
reported to fail inside an Ubuntu 24.04 container with `GLIBC_2.44` missing, so
the recipe uses AMD's pinned Ubuntu 24.04 SDK image instead of the host SDK.

## Pins

| Item | Value | Source |
| --- | --- | --- |
| Strata release | `v0.2.23` | <https://github.com/Niko1221/Strata/releases/tag/v0.2.23> |
| Annotated tag | `3cc9d598dcf98b7e7efd3cc706d818c97fceb292` → commit `4560d03793482ef367294cfbd86a4df8d5679e72` | tag API |
| Immutable source URL | <https://codeload.github.com/Niko1221/Strata/tar.gz/4560d03793482ef367294cfbd86a4df8d5679e72> | codeload |
| Source archive SHA-256 | `218fbc70f96f74e404d4597647d5d9405b7ce8f40590965bee11d7d915888d9f` | downloaded and hashed |
| Engine version in source | `0.1.70` (`INKLING_VERSION`) | `ink_main.cpp` |
| Official RX7900 asset `BUILD.json` | engine `0.1.70`, source `f-0221-rc1 ebda56cbaa19` | release asset |
| 0.1.70 patch SHA-256 | `e8affe0a8289856193cc2b98b2ef1d7de8d7c12f1c9243a1bdd59f8aee73cfd8` | this repository |
| ROCm SDK image | `rocm/dev-ubuntu-24.04:7.2.4-complete` | Docker Hub tag metadata |
| Image manifest digest | `sha256:92f309c51b52cef8762867848f1529dee821624f23cd5df38455e819538f762f` | registry-1.docker.io `Docker-Content-Digest` |

`ebda56cbaa19` is **not a public commit**. This build uses the public v0.2.23
tag source and makes **no byte-identity claim** about the official 0.1.70 asset.
The official asset cannot be used for this profile anyway: it has no bounded-KV
policy, preallocation, per-slot caps, or strict-device switch.

Validated pristine source-file SHA-256 at `4560d037`:

- `engine/src/inkling2/ink_main.cpp` — `399dadf941846f4ef19bde797391aaf042c1e804bec2df904340af160925c52c`
- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp` — `30c810166a6efaddbb8f8d98d15590cd2fc303b4aa8d5bcef22d899077fad60b`
- `engine/src/inkling2/hip/CMakeLists.txt` — `6ebe67c4bced93601b085b16548ff745c16efaec96656e4940a3c3e7f10d65ca`

The historical bounded-KV patch remains at
[`patches/strata-0.1.66-bounded-kv.patch`](../patches/strata-0.1.66-bounded-kv.patch);
it is **not** applicable to 0.1.70 (4 of 10 hunks fail) and is kept only for
the 0.1.66 record. The 0.1.70 port is
[`patches/strata-0.1.70-bounded-kv.patch`](../patches/strata-0.1.70-bounded-kv.patch).
The [0.2.23 update check](inkling-strata-update-check.md) records the pre-port
4/10 hunk failures; this file describes the implemented port.

The image tag/digest was resolved from first-party registry metadata:

- <https://hub.docker.com/v2/repositories/rocm/dev-ubuntu-24.04/tags/7.2.4-complete>
- `https://registry-1.docker.io/v2/rocm/dev-ubuntu-24.04/manifests/7.2.4-complete`
  (`Docker-Content-Digest: sha256:92f309c5…`; config history shows
  `ROCM_VERSION=7.2.4`, `AMDGPU_VERSION=30.30.4`).

## Build

Only after review; the build needs no GPU:

```sh
docker build -f Dockerfile.inkling-strata-engine \
  -t inkling-build:strata-bounded-kv-0.1.70 .
```

The file has two stages:

- `strata-engine-build`: pinned SDK, source SHA check, owned header copy, patch
  dry-run then apply, one-job Release `gfx1100` compile with
  `-DSTRATA_INK_HIP_EXTRA_FLAGS=-fPIC`, `--version` marker check, and `/out`
  closure collection.
- `artifact`: `FROM scratch`, with the only copy line in the artifact stage:
  `COPY --from=strata-engine-build /out/ /out/`.

For the serving Dockerfile, that stage boundary is:

```dockerfile
COPY --from=strata-engine-build /out/ /opt/strata/engine/
```

The exact CMake configure is in the Dockerfile: `STRATA_ENABLE_HIP=ON`,
`STRATA_ENABLE_CUDA=OFF`, `CMAKE_HIP_ARCHITECTURES=gfx1100`,
`CMAKE_BUILD_TYPE=Release`, `STRATA_BUILD_TESTS=OFF`,
`STRATA_BUILD_HY4=OFF`, `STRATA_BUILD_SPLIT=OFF`,
`STRATA_BUILD_INKLING=ON`, `STRATA_BUILD_INKLING2=ON`,
then `cmake --build build --target strata-inkling --parallel 1`.

`-fPIC` through the existing HIP CMake hook is required: without it the Ubuntu
PIE link fails on `R_X86_64_32 ... cannot be used making a PIE` after all SDK
and source objects compile. This is a build-link flag only; it changes no
policy or numerical behavior.

`/out` gets the engine, its non-OS ROCm/LLVM closure, `BUILD.json`,
`SYSTEM-LIBS.txt`, `NEEDED.txt` and `DYNAMIC.txt`. Only resolved paths under
`/opt/rocm` are copied (named by the `NEEDED` soname) and every copied object
gets `RPATH=$ORIGIN`. libc, libm, ld-linux, libstdc++, libgcc and other OS
libraries are not copied; the serving base provides them. `SYSTEM-LIBS.txt`
records the OS sonames, including the `ld-linux-x86-64.so.2` seed, so the
serving image can prove the expected loader. Expected apt names to confirm from
the artifact:

```text
libnuma1 libdrm2 libdrm-amdgpu1 libelf1t64 zlib1g libzstd1 libpci3 libtinfo6
libgomp1 libatomic1
```

## Dynamic DSO packaging

The previous 0.1.66 parent build produced a 493 MB image. Its first direct GPU
start failed before any weights were read: `hipGetDeviceCount` returned 100
with `/devices 0` while `hsa_init` returned success. The loader log showed
`libamd_comgr.so.3` missing: `/out` carried only `libamdhip64.so.7`,
`libhsa-runtime64.so.1` and `librocprofiler-register.so.0`. An `ldd` closure
follows `NEEDED` only, and HIP reaches COMGR through `dlopen`, so it cannot
discover that DSO.

The collector now seeds `/opt/rocm/lib/libamd_comgr.so.3` explicitly into the
same `/opt/rocm`-only, `$ORIGIN`-rewritten queue. Its COMGR/LLVM/clang/ROCm
closure is collected recursively; `DYNAMIC.txt` records the seed and
`BUILD.json` records `dynamic_entrypoints:["libamd_comgr.so.3"]`. `libhiprtc`
is not seeded: the engine's serve path does not use runtime compilation. A
missing seed, a missing COMGR in `/out`, or any unresolved COMGR closure fails
the build. The serving image adds a CPU-only `ctypes.CDLL('libamd_comgr.so.3')`
smoke; it opens no device. The standalone and serving Dockerfiles keep the
identical `strata-engine-build` stage.

This fix is **not rebuilt or GPU-validated for 0.1.70**; it is carried forward
from the 0.1.66 packaging work.

## Runtime policy

The four budget/role variables are all-or-none; `STRATA_KV_PREALLOCATE` is
additionally optional inside an enabled policy. Integer values are canonical
ASCII decimal: no sign, whitespace, decimal point, exponent, hex form or
leading zeros (except `0`), with checked 32-bit overflow. Negative or
out-of-range tokens fail closed before any numeric conversion without echoing
the supplied value.

```sh
STRATA_KV_TOKEN_BUDGET=360448 \
STRATA_KV_SHORT_CONTEXT=32768 \
STRATA_KV_LONG_SLOT=0 \
STRATA_KV_STRICT_DEVICE=1 \
STRATA_KV_PREALLOCATE=1
```

- **Absent all required variables:** `enabled=false`; the upstream 0.1.70
  lazy pool, doubling/pressure growth, normal SWA/global pool caps, emergency
  host fallback and new R9700 `force_spill` path are unchanged. An optional
  preallocate value without the required four fails closed.
- **Enabled:** slot `STRATA_KV_LONG_SLOT` (normally 0) may touch up to the
  engine's `--max-context`; every other slot is capped at
  `STRATA_KV_SHORT_CONTEXT` tokens. `ensure_page` refuses a global page beyond
  a slot's role cap before it touches the page table or allocates a page. SWA
  pools do not use role caps because their positions are modulo `swa_ring_`.
- **Physical hard cap:** each global `VisitKvPool` may hold at most
  `min(P * ceil(max_ctx/64), ceil(budget/64))` 64-token pages. 0.1.70's
  `grow_pool` now takes `min_vram_headroom`; the port clamps its initial
  doubling, pressure step, headroom step, exact-min retry and preallocation to
  the same hard cap, and refuses a request above it before allocating.
- The current example is `P=4`, `max_ctx=262144`, short `32768`, budget
  `360448` → **5632 global pages** (`4 * 4096 = 16384` virtual pages,
  budget-capped). The long slot has 4096 pages, each short slot 512. Eight
  global visits at FP8 preallocate about **5.5 GiB**.
- 0.1.70's SWA ring is `1024 + max(chunk, 64)`: default `chunk=512` gives
  **1536 positions**, rounded to **24 pages per slot**, so `P=4` preallocates
  **96 SWA pages per visit** (about 12 MiB FP8 per visit, about 480 MiB over
  40 visits) instead of the 0.1.66 64 pages/320 MiB. The policy uses the
  engine's actual `max_swa_pages`, so a larger `--chunk` grows this
  proportionally.
- **`STRATA_KV_PREALLOCATE=1`:** after weights/experts, ShortConv, the SWA
  ring and pool metadata exist, and before the serve loop can print `READY`,
  each global pool is grown once to the capped 5632-page target and each SWA
  pool to its actual maximum (96 at default chunk). This removes the old+new
  live-growth copy. If the startup allocation fails under strict device mode,
  startup fails; it does not fall back.
- **`STRATA_KV_STRICT_DEVICE=1`:** no `hipHostMalloc`/mapped pinned KV fallback
  for the KV pool. It also disables 0.1.70's new proactive `force_spill` path:
  a strict build ignores that request, tries device memory, and fails closed if
  it does not fit. A failed GPU allocation returns false with a safe engine
  error, and the old K/V buffers are not freed until a replacement GPU
  allocation and copy have succeeded. The non-strict branch is unchanged.
- **Marker:** `strata-inkling --version` now prints exactly
  `strata-inkling 0.1.70 kv_budget_patch=1`. The existing name/version tokens
  are first; the extra end token is the launcher's guard. No `READY`, `BGEN`,
  `T`, `DONE` or `STATS` shape was changed. `STATS` was intentionally left
  untouched; pool bytes must be inferred from the startup report and telemetry.

`--version` remains CPU-only. With none of the variables set, the only
observable default-mode change is the `--version` marker; the engine's logical
`--max-context` and the wrapper's reported context remain unchanged
(262144 in this profile); the native role caps are the second, fail-closed
layer behind the separate Python admission/affinity adapter. The startup stderr
report names the role caps explicitly, e.g. `long_slot=0 long_ctx=262144
short_ctx=32768`.

## Validation

CPU-only, no GPU or Docker:

```sh
python3 -m unittest tests.test_strata_kv_policy -v
```

The tests compile `native/strata-kv-policy.hpp` with `-Wall -Wextra -Werror`,
check canonical budget parsing, per-slot role bounds, the global 4096→5632
clamp, the 0.1.70 SWA 96-page prealloc/growth, hard-cap refusal, malformed and
partial environment failure without echoing values, SWA non-regression, strict
host fallback **and** proactive `force_spill` denial, unchanged all-absent
defaults, and patch application to the pinned 4560d037 source with fixed source
hashes and no fuzz. A UBSan `float-cast-overflow` harness checks
that negative out-of-range tokens never reach a float-to-int conversion. The
tests also audit the Dockerfile pins, `-fPIC`, COMGR seed, `DYNAMIC.txt`,
loader seed and stage line.

## Risks / named uncertainties

- The 0.1.70 native binary is **not built or run** in this workspace. The
  parent 0.1.66 build compiled and linked only after `-fPIC`; 0.1.70's source
  reuses the same hook, but the reviewed Docker build must prove it.
- The 360448/32768 profile is tight. Full-GPU experts (`--vram-experts-gb 8.6`)
  plus ~5.5 GiB global KV, **~480 MiB SWA** (not ~320 MiB), dense trunk,
  workspace and reserves may exceed the card. If it does not fit, lower the
  short limit (16K/8K) or expert cache; do not raise the hard safety budget.
  The page cap is token-based, so FP16 rather than FP8 doubles the KV bytes.
- `force_spill` is R9700/gfx1201-only in upstream and receives headroom 0 on
  gfx1100. The strict guard is implemented and CPU-tested at the policy seam,
  but its R9700 path is not exercised here.
- The 0.1.70 source changes the Python adapter seams: `pick_slot` now takes
  `patience_until=` and `_inkling_route` bypasses `_turn_in_slot` for Inkling.
  This native patch does not change the adapter; the separate adapter update is
  required before a serving test. 0.1.70 also defaults thinking effort to
  `"low"` and DFlash 2 is the offered drafter; pin `reasoning_effort: "none"` /
  `enable_thinking: false` and keep `DRAFT_MODE=off` if byte-compatible output
  is required. All are outside this bounded-KV patch.
- Preallocation moves failure to startup (intended fail-fast) and commits the
  full bounded pool even for idle short slots.
- A role-cap or hard-cap violation returns false from the KV/forward path; the
  serve loop's existing error path then exits the engine. It is not a request
  4xx. The Python admission/affinity adapter must reject first; the native caps
  are the fail-closed second layer.
- `STATS`/HTTP telemetry still has no free-page or pool-byte field; the startup
  line is the authoritative runtime report.
- The ROCm 7.2.4 SDK is source-compatible by pin, not proven for this 0.1.70
  build until the reviewed Docker build runs. The artifact's `SYSTEM-LIBS.txt`
  is the authoritative apt-dependency list for the serving base.
- No identity claim is made between the public `4560d037` source and the
  official asset's private `ebda56cbaa19` build source.
