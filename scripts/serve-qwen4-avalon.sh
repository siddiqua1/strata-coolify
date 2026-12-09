#!/bin/sh
# Serve the Avalon-packed Qwen4-35B-A3B GGUF as an OpenAI-compatible server.
#
# The launcher owns the fixed serving profile from the Avalon release notes and
# the issue that introduced this recipe: one slot, 262144-token context, 32k
# batches, Q8_0/K Q4_0/V KV, the Q8_0 MTP head with two draft tokens, and the
# expert cache floor measured for Qwen4's down projections.  It is not a tuning
# interface: the model layout, alias, host, and port are properties of this
# file, and a startup environment that tries to override them is ignored.
#
# llama-server's default 8 GiB host prompt cache is disabled with
# ``--cache-ram 0``: one slot already keeps its prefix, and this host's
# memory budget is tight.
#
# Only API_KEY (the bearer) and ROCR_VISIBLE_DEVICES (restricts ROCm to the
# discrete card) are read from the environment.  The bearer is written to a
# mode-0600 file for ``--api-key-file`` so it never appears in the process
# list, and it is never printed.  The model tree is mounted read-only at
# ``/models``:
#
#     /models/Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf
#     /models/Qwen4-35B-A3B-Avalon-IQ4K-00002-of-00003.gguf
#     /models/Qwen4-35B-A3B-Avalon-IQ4K-00003-of-00003.gguf
#     /models/MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf
#
# llama-server loads the remaining shards from the first shard's name, so only
# the first shard is named on the command line.
set -eu

# The Compose deployment contract requires a non-empty command list; `--serve`
# is the only accepted marker and changes nothing.  Real tuning stays fixed.
case "$#" in
    0) ;;
    1) [ "$1" = "--serve" ] || {
           printf 'Unsupported argument: %s (only --serve is accepted)\n' "$1" >&2
           exit 2
       } ;;
    *) printf 'Unsupported arguments; only --serve is accepted\n' >&2; exit 2 ;;
esac

: "${API_KEY:?set API_KEY as a Coolify secret}"

umask 077
printf '%s\n' "$API_KEY" > /run/llm-api-key
unset API_KEY

MODELS=/models
SERVER=/opt/avalon/llama-server
DRAFT_VOCAB=/opt/avalon/draft-vocab/en-fr.bin

MAIN="$MODELS/Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf"
MTP="$MODELS/MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf"

# Exact sizes catch a partial or wrong download before the card is touched.
check_size() {
    file=$1
    expected=$2
    [ -r "$file" ] || { printf 'Missing model file: %s\n' "$file" >&2; exit 1; }
    actual=$(stat -c %s "$file")
    [ "$actual" = "$expected" ] || {
        printf 'Model file size mismatch: %s (expected %s, found %s)\n' \
            "$file" "$expected" "$actual" >&2
        exit 1
    }
}

[ -x "$SERVER" ] || { printf 'Avalon server is missing: %s\n' "$SERVER" >&2; exit 1; }
[ -r "$DRAFT_VOCAB" ] || { printf 'Draft vocabulary is missing: %s\n' "$DRAFT_VOCAB" >&2; exit 1; }
check_size "$MAIN" 12340568928
check_size "$MODELS/Qwen4-35B-A3B-Avalon-IQ4K-00002-of-00003.gguf" 11427773088
check_size "$MODELS/Qwen4-35B-A3B-Avalon-IQ4K-00003-of-00003.gguf" 15360344256
check_size "$MTP" 926117632

# Avalon packs Qwen4's routed experts in IQ4_K / IQ5_K / IQ6_K; the card caches
# experts of 256 KiB and more, which is the measured setting for Qwen4's
# ~0.7 MiB down projections.  An operator may override it for an experiment.
: "${GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB:=256}"
export GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB

exec "$SERVER" \
    --model "$MAIN" \
    --alias qwen4-35b-a3b \
    --host 0.0.0.0 --port 8080 \
    --api-key-file /run/llm-api-key \
    --jinja \
    --cache-ram 0 \
    --ctx-size 262144 --parallel 1 \
    --batch-size 32768 --ubatch-size 32768 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q4_0 \
    --model-draft "$MTP" \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --spec-draft-vocab "$DRAFT_VOCAB" \
    --spec-draft-ubatch-size 1024 \
    --cache-type-k-draft q8_0 --cache-type-v-draft q8_0 \
    --metrics --slots
