#!/usr/bin/env bash
# Prepare a new model directory for the local recipe. No GPU access.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ $# != 2 || $1 != /* || $2 != /* ]]; then
    echo "Usage: $0 /absolute/path/to/xxs.gguf /absolute/path/to/ple.gguf" >&2
    exit 2
fi
target=/home/ash/models/qwen4-gfx1100
image=qwen4-candidate:gfx1100-dflash2
docker image inspect "$image" >/dev/null
mkdir -p "$(dirname "$target")"
if [[ -e "$target" || -L "$target" ]]; then
    echo "Refusing to overwrite $target" >&2
    exit 1
fi
work=$(mktemp -d "$(dirname "$target")/.qwen4-gfx1100.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/models"
python3 scripts/stage-model.py --source "$1" --destination "$work/xxs.gguf" \
    --sha256 34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe --reserve-gib 45
python3 scripts/stage-model.py --source "$2" --destination "$work/models/ple.gguf" \
    --sha256 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e --reserve-gib 24
docker run --rm -i --user "$(id -u):$(id -g)" -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 \
    -v "$work:/work" --entrypoint /bin/sh "$image" -eu <<'SH'
py=/opt/strata-control/python/bin/python3
trunk=/work/models/trunk40-gsq-rco-q3_k_xxs.gguf
"$py" tools/qwen4_split_gguf.py --gguf /work/xxs.gguf --out "$trunk"
echo "21a9f89d10930567a39b283eac61d224514705f933d719bdda5a80d36de9ad4b  $trunk" | sha256sum -c -
"$py" tools/iq_pack.py --gguf "$trunk" --out /work/models/pack --compat-bf16
"$py" tools/qwen4_mtp_rt.py --gguf /work/xxs.gguf --out /work/models/mtp.rt --experts native
"$py" - <<'PY'
import runpy
from pathlib import Path
from strata_control import drafting_fetch, qwen4_family
root = Path("/work/models")
qwen4_family.write_uniform_profile(root / "profile.bin")
drafting_fetch.ensure_qwen4(root, engine="/opt/strata-engine/strata")
runpy.run_path("/opt/serve.py")["check_inputs"](root)
PY
SH
mv -T --no-clobber "$work/models" "$target"
test ! -d "$work/models"
