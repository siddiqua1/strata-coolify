# Agent notes

Canonical machine recipes live in `recipes/<machine>/<recipe>/`: `compose.yaml` for local runs, plus `coolify.json` only where a Coolify target exists. `archlinux/inkling-strata-fast` (normal) and `archlinux/inkling` (frozen rollback) share one Coolify target.

**For local recipe changes, Coolify projection, deployment, recovery, or client endpoint/model alias and upgrade work, read [docs/deployment-workflow.md](docs/deployment-workflow.md).** Project from the recipe with the helpers; do not reconstruct a Coolify payload or recipe projection by hand.

```sh
python3 scripts/project-coolify.py --machine archlinux --recipe inkling-strata-fast --output .generated/inkling-strata-fast.json
python3 scripts/deploy-coolify.py .generated/inkling-strata-fast.json [--dry-run] [--timeout 900]
```

- Normal deploy is `inkling-strata-fast`; roll back to the frozen `archlinux/inkling` baseline with `scripts/restore-inkling-recipe.py`. Both share the same UUID; never create a second resource or run both.
- Pass credentials to helpers only through `COOLIFY_TOKEN` and `API_KEY` in the environment; local values come from the repo-root `.env` (mode 0600, gitignored), loaded from the repo root with `set +x; set -a; . ./.env; set +a` before any helper step. Helpers never read credential files; never print or commit secrets. Loading details: [docs/deployment-workflow.md](docs/deployment-workflow.md#credentials).
- Never run local recipes together with each other or alongside live inference; they share the GPU and exceed host memory.
- **Performance, staging, or benchmark evidence:** read [docs/inkling-performance.md](docs/inkling-performance.md) first; screens are not qualification, and model staging uses `scripts/stage-model.py`.
- Run `python3 -m unittest discover -s tests -v`; tests and config validation do not qualify a running model.
- Commit or push only when explicitly requested.
