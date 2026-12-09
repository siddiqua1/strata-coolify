# Deployment workflow

Canonical inputs are machine recipes under `recipes/<machine>/<recipe>/`: `compose.yaml` for local runs, plus `coolify.json` only where a Coolify target exists. `scripts/project-coolify.py` projects them into a deterministic, offline JSON bundle; `scripts/deploy-coolify.py` applies that bundle. `archlinux/qwen4-avalon` (normal), `archlinux/qwen4-strata` (fallback), and the older Inkling recipes have Coolify targets on the same service.

> **Status (confirmed, 2026-12-09):** `archlinux/qwen4-avalon` is the deployed
> recipe on the generic origin `https://llm.ash-siddiqui.com/v1` as alias
> `qwen4-35b-a3b`: Avalon `9c7ae98` built against ROCm 10.2 for `gfx1100`,
> Avalon-packed `IQ4K` GGUF plus the Q8_0 MTP head, **one `262144`-token slot**.
> It passed smoke, a 3/3-needle retrieval at `234,451` prompt tokens
> (`5,654 tok/s` prefill, `119.2 tok/s` decode), `121.6 tok/s` short decode, and
> an immediate follow-up after the near-full window with zero restarts; see
> [`qualification.json`](<../recipes/archlinux/qwen4-avalon/qualification.json>)
> and the [Avalon note](qwen4-avalon.md). DSH's route declares
> `contextWindow: 262144` / `maxTokens: 32768`, so preset compaction fires at
> `163,840` tokens.
>
> **Previous (superseded):** `archlinux/qwen4-strata` targets the generic origin `https://llm.ash-siddiqui.com/v1` as alias `qwen4-35b-a3b`: Strata v0.2.28 (`strata-q4-lite` `0.1.75.1` + Control `0.1.75.2`), `Qwen4-35B-A3B-Balanced.strata` + `MTP.strata` (`spec=2`) + `PLE-Q4.gguf` (`q4_0` elastic KV, Loop OFF), **four `262144`-token windows** (`1048576` combined slots). It passed smoke, DSH compaction/token-budget gates (`fit_max_tokens`, `fit_floor(262144)=1024` returning `400` near-full or on `>262K` prompts), full `260,700`-token retrieval (`61.2 tok/s` decode, `300.6 tok/s` prefill), and a 4-agent multi-turn soak (`97.9 tok/s` median 4-decoder window); see [`qualification.json`](<../recipes/archlinux/qwen4-strata/qualification.json>). The previous `archlinux/qwen4-35b-a3b` llama.cpp recipe is superseded but remains a projectable fallback. The Inkling recipes remain the frozen rollback: `inkling-strata-fast` passed the initial-64K mixed gate, and `archlinux/inkling` is the older rollback. The Strata weights are archived at `/mnt/hdd/models/qwen4-strata-native` (SHA-256 verified); restore them to `/home/ash/models/qwen4-strata-native` before a Strata rollback because its launcher refuses rotational storage.

Run the steps in order. Each step ends in a check; if a check fails, stop there.

## Credentials

Both the helpers and the local Compose recipe read `COOLIFY_TOKEN` and `API_KEY` from the environment. On this machine the repo-root `.env` stores both values: it is mode `0600`, ignored by Git through [`.gitignore`](<../.gitignore>), and excluded from the Docker build context by [`.dockerignore`](<../.dockerignore>) with `.env.*`. [`.env.example`](<../.env.example>) lists the two names with blank values and is the file to commit; `.env` itself never is.

`API_KEY` is the durable production model key: keep one value across engine, image, and profile changes and reuse the existing key at every deploy. A new key stops every client configured with the old one, and no deploy step asks for one. `COOLIFY_TOKEN` is likewise the existing deployment token, not a per-deploy value.

Load the file into the current shell from the repository root before running the helpers:

```sh
set +x; set -a; . ./.env; set +a
```

`set +x` keeps the values out of any trace, `set -a` exports each assignment, and sourcing in this shell is what makes them visible to the Python processes the helpers start. The helpers stay environment-only: they never read `.env` or any other credential file, so an unexported value makes them fail at the credentials check instead of being found on disk. Local Compose can also read `.env` for interpolation, but the helpers never do, so load the shell once and both paths see the same values.

Keep the values out of terminal output: let the helpers consume them, and reserve `docker compose config` for the dummy-key syntax check in step 1. To provision another machine, copy the template, restrict it, and fill it in through an editor or secret store rather than a command line or chat:

```sh
cp -n .env.example .env
chmod 600 .env
"${EDITOR:-vi}" .env
```

Quote any value containing spaces or shell metacharacters, since sourcing evaluates each line as shell code.

## 1. Test locally

Validate the Compose file without starting model work:

```sh
API_KEY=dummy docker compose -f recipes/archlinux/inkling-strata-fast/compose.yaml config --quiet
```

That check proves syntax and interpolation only. It does not load a model, answer a request, or qualify a runtime.

Start the host-local recipe:

```sh
API_KEY="${API_KEY:?provision securely}" docker compose -f recipes/archlinux/inkling-strata-fast/compose.yaml up -d
```

The fast Inkling recipe binds `127.0.0.1:18080:8080`, the same host port the frozen baseline uses, so the two are local alternatives as well; the Strata recipe binds `127.0.0.1:18081:8080`. Both use the same GPU and model files as the existing deployments, and their memory limits (Inkling 17g, Strata 40g) exceed this host together. Never start a local recipe while inference is serving, and never run two local recipes together. Check actual container state first; stop or release a serving deployment only as a deliberate, authorized maintenance action, then start one local recipe.

The fast recipe pins `inkling-candidate:strata-0.1.70-bounded-kv1`; the frozen baseline pins `inkling-coolify:hip-e07`. Each `coolify.json` carries its immutable image ID. A rebuild produces a different image ID and is not the qualified image; requalify the rebuilt runtime and update the recipe metadata before calling it qualified.

Actual qualification means a running model passing the documented checks; configuration checks and unit tests are not model qualification. The fast profile's proved scope is the initial 64K mixed gate under [Stable client contract](#stable-client-contract), not full 256K capacity or coding/SWE parity.

## 2. Project

```sh
python3 scripts/project-coolify.py --machine archlinux --recipe inkling-strata-fast --output .generated/inkling-strata-fast.json
```

The projection is deterministic and offline: it reads the recipe and `coolify.json`, captures literal configuration, and writes a bundle under `.generated/` (ignored, not committed). It resolves no secrets and reads no credential files.

The bundle preserves the target route **origin** — scheme and host only, no path. For Inkling that origin is exactly `http://inkling.ash-siddiqui.com`: Cloudflare terminates client TLS, so the origin is HTTP even though clients use HTTPS.

### Stable client contract

The generic **origin** is the long-lived contract: `https://llm.ash-siddiqui.com/v1`, with the existing `API_KEY` from `.env`. The served model alias is a property of the deployed recipe (`qwen4-35b-a3b` today, `inkling-2-mini` for the Inkling recipes), so a client that hard-codes one breaks on a model swap. DSH's `local` route follows `GET /v1/models` and therefore tracks the alias automatically. Clients that cannot discover the id must be updated with the recipe. Do not substitute the `/v1` client URL for the origin in Coolify metadata or projection, and do not put the origin in a client config.

A normal image, engine, or profile upgrade updates the existing resource: same Coolify UUID (`7apmlm8onj5j6qzy9gfrnrwr`), service, hostname, model alias, and key. It is not a new resource, hostname, alias, or generated key.

**Coolify keeps a service's environment across a recipe change.** It retained the old llama.cpp keys (`BATCH_SIZE`, `KV_K`, `THREADS`, `TOTAL_CONTEXT=262144`, …) and retired `STRATA_SLOT_RAM_RESERVE_GIB` across `qwen4-strata` recipe changes. Deploy with `--sync-envs` once to reconcile them: the helper overwrites the bundle's declared keys with their projected values and deletes stored keys the bundle no longer declares (such as `STRATA_SLOT_RAM_RESERVE_GIB`), always keeping `API_KEY` and Coolify's own `COOLIFY_*`/`SERVICE_NAME_*` injections. That leaves the Qwen4 service with only `API_KEY` plus its four declared keys (`TOTAL_CONTEXT`, `PARALLEL`, `KV_UNIFIED`, `ROCR_VISIBLE_DEVICES`); the helper prints the removed names. Without the flag, a leftover key is harmless but noisy: the Qwen4 launcher accepts retired names without applying them and warns once.

The projected Compose declares the deployment contract (`TOTAL_CONTEXT=1048576`, `PARALLEL=4`, `KV_UNIFIED=0`), which is what the helper uses to verify `4 × n_ctx=262144`. The launcher accepts those three as capacity metadata and never applies them; do not copy them into the runtime as tuning values.

Both recipes target that one service: `archlinux/inkling-strata-fast` is the normal recipe, and `archlinux/inkling` is frozen as the rollback recipe. They are exclusive alternatives for the same UUID, service, hostname, alias, and key, not two resources; deploy one at a time and never create a second Coolify resource.

The fast profile is deployed and initial-64K-qualified. Its proved scope is the initial 64K mixed gate at window 5 (all three needles exact, three short workers correct, one cold and one warm round) plus smoke, tool, and auth checks. Configured slot limits are one 262144-token long slot and three 32768-token short slots sharing a 360448-token budget; full 256K capacity and continuous four-decoder operation are unproved, and there is no coding/SWE parity claim. The fast [`qualification.json`](<../recipes/archlinux/inkling-strata-fast/qualification.json>) records the evidence; the baseline [`qualification.json`](<../recipes/archlinux/inkling/qualification.json>) is frozen historical evidence whose `live-and-qualified` label is not current profile truth.

## 3. Dry run

```sh
python3 scripts/deploy-coolify.py .generated/inkling-strata-fast.json --dry-run
```

The dry run validates the bundle and its guards and prints the plan without changing the deployment; it needs no credentials and makes no network calls. It checks the target, the local hostname, and the local Docker image/container read-only; inference slots are not checked, and it reports readiness as incomplete rather than pretending to be a deploy. A real deploy refuses active inference slots, a wrong host, or an image that does not match the bundle, and acts only on the bundle's declared target; both Inkling recipes project to the same service. The helper never reconstructs a payload by hand.

## 4. Deploy

Load the local credentials in this shell as [Credentials](#credentials) describes, then invoke the same bundle:

```sh
set +x; set -a; . ./.env; set +a
python3 scripts/deploy-coolify.py .generated/inkling-strata-fast.json --timeout 900
```

Deploy preflight compares the bundle's origin with the current resource route and refuses a changed endpoint by default. `--allow-endpoint-change` is the explicit opt-in for an intentional migration, after the new endpoint, DNS, and TLS are prepared; a normal upgrade reuses the endpoint and never passes it. The flag relaxes that endpoint check only: target ownership, the host/container/image checks, and busy inference slots still refuse the deploy, and a malformed or multi-domain route fails closed even with the flag.

A real deploy needs both `COOLIFY_TOKEN` and `API_KEY`. Pass credentials to the helpers only through those environment variables: the helpers never read credential files, and never print or commit secrets. Do not write a token into the bundle or recipe.

**Scope:** the two Inkling recipes are projectable and deployable, and both target the same single Coolify service; deploy exactly one of them at a time. The fast recipe is the normal deploy and the frozen baseline is the rollback. The original Strata Coolify resource remains untouched. A local `recipes/archlinux/strata/compose.yaml` exists, but there is no Strata `coolify.json` target and no invented Coolify target for it; do not repoint or recreate the Strata resource from the new helper.

## 5. Verify

Check the running deployment, not just the accepted request:

```sh
curl -sS -o /dev/null -w '%{http_code} %{redirect_url}\n' https://inkling.ash-siddiqui.com/v1/models
```

No key or a wrong key must return `401` with no redirect; the service is healthy, not down. Then verify the actual container image ID, literal environment, service port, and `/slots` capacities against the bundle (the fast profile: one `262144`-token long slot and three `32768`-token short slots sharing the `360448`-token budget; full 256K capacity remains unproved). Finally send an authenticated request to the exact public client URL with the stable key, keeping the key off the command line:

```sh
set +x
printf 'Authorization: Bearer %s\n' "${API_KEY:?load .env first}" | \
curl -sS --header @- --header 'Content-Type: application/json' \
  --data '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply OK."}],"max_tokens":8}' \
  https://inkling.ash-siddiqui.com/v1/chat/completions
```

`--header @-` reads the bearer from stdin, so it stays out of `ps` and shell history, and `set +x` keeps xtrace off. Inspect the returned model id, completion, and limits; the full long-context and tool-call probes are in the [deployment and API guide](<inkling-2-mini-deployment.md>). Allocation or a successful HTTP status alone is not qualification.

## Recovery

The rollback entrypoint is a thin compatibility wrapper, intentionally frozen and left unchanged: it always projects the baseline `archlinux/inkling`, never the fast recipe, so it restores the old qualified UB1 baseline on the same service. It writes a temporary bundle, runs `scripts/deploy-coolify.py` with `sys.executable`, forwards `--dry-run`/`--timeout`, and removes the temporary file:

```sh
python3 scripts/restore-inkling-recipe.py --dry-run
python3 scripts/restore-inkling-recipe.py --timeout 900
```

It contains no independent Coolify constants, recipe values, or environment logic, and reads credentials only from the environment.

## Adding a machine or target

1. Add `recipes/<machine>/<recipe>/compose.yaml` with literal qualified values and a host-only local port.
2. Add `coolify.json` only after the local recipe passes tests and the runtime is actually qualified; never invent a target host or reuse another machine's origin. A second recipe for the same service reuses that UUID as an exclusive alternative; it is not a new target.
3. Add or adjust tests that validate configuration; keep non-Coolify tests free of Coolify knowledge and credentials.
4. Project the new recipe and run a dry run before any deploy.

Dependencies: Python 3, PyYAML, and Docker Compose (v2). Run the local suite with `python3 -m unittest discover -s tests -v`. Launcher and qualification tests are non-Coolify: they use local fixtures and require no Coolify knowledge or credentials.

## Verified migration evidence (2026-11-23 UTC)

These are migration smoke checks that preserve the existing qualification. They are not a rerun of the 13-hour full-context qualification panel and not a new performance qualification.

- **Tests and config:** 247 unit tests pass; both canonical Compose files pass `config --quiet`.
- **Local runtime:** the canonical non-Coolify Inkling recipe started with `up -d --no-build --pull never --wait` and passed image, environment, resource, device, read-only model-mount, command and loopback-port verification. Structured JSON chat and a calculator tool call returned `42`; the local Compose project was removed.
- **Coolify deployment:** the same projected bundle was deployed through the new helper to the existing target. The replacement container is healthy on the same pinned `sha256:d0a2effe...` image with four `262144`-token slots; routing persisted and the exact HTTP origin `http://inkling.ash-siddiqui.com` was verified.
- **Public checks:** `https://inkling.ash-siddiqui.com/v1/models` with missing or wrong keys returns `401` and `0` redirects; authenticated `/v1/models` reports the correct alias, and an authenticated `19 + 23` arithmetic check returned `42`.
- **Isolation:** 30 unrelated IDs remained stable; the sentinel was rotated at `06:16 UTC`, before maintenance began at `06:48 UTC`, and no command targeted another resource.

**Git-backed resources:** any existing resource that still points at a removed root Compose path must migrate its Compose location/target before any future Git-triggered redeploy. The existing Strata resource remains untouched, and no new Strata Coolify target was invented.
