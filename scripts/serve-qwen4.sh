#!/bin/sh
set -eu
: "${API_KEY:?set API_KEY as a Coolify secret}"
# Do not expose the bearer secret in the server's command-line arguments.
umask 077
printf '%s\n' "$API_KEY" > /run/llm-api-key
unset API_KEY

model="/models/${MODEL_FILE:-Qwen4-35B-A3B-Q4_K_M.gguf}"
[ -r "$model" ] || { printf 'Model is missing or unreadable: %s\n' "$model" >&2; exit 1; }

case "${MODEL_FILE:-Qwen4-35B-A3B-Q4_K_M.gguf}" in
    Qwen4-35B-A3B-Q4_K_M.gguf) expected_size=36007915136 ;;
    *) expected_size=${MODEL_SIZE_BYTES:-0} ;;
esac
if [ "$expected_size" -gt 0 ] && [ "$(stat -c %s "$model")" -ne "$expected_size" ]; then
    printf 'Model size does not match its pinned artifact; finish and verify the download first.\n' >&2
    exit 1
fi

extra_args=""
case "${MOE_PLACEMENT:-n-cpu-moe}" in
    cpu-experts)
        set -- --cpu-moe "$@"
        ;;
    n-cpu-moe)
        set -- --n-cpu-moe "${N_CPU_MOE:-24}" "$@"
        ;;
    gpu-all)
        ;;
    *)
        printf 'Unknown MOE_PLACEMENT; choose cpu-experts, n-cpu-moe, or gpu-all.\n' >&2
        exit 1
        ;;
esac

# Unified KV pool shares TOTAL_CONTEXT (e.g. 1048576) dynamically across PARALLEL slots
# so 4 agents can share the 1M token pool rather than statically carving 4x256K.
if [ "${KV_UNIFIED:-1}" = "1" ]; then
    set -- --kv-unified "$@"
else
    set -- --no-kv-unified "$@"
fi

if [ "${NO_MMAP:-0}" = "1" ]; then
    set -- --no-mmap "$@"
fi

exec /opt/llama/llama-server \
    --model "$model" --alias "${MODEL_ALIAS:-qwen4-35b-a3b}" \
    --host 0.0.0.0 --port 8080 --api-key-file /run/llm-api-key \
    --jinja --ctx-size "${TOTAL_CONTEXT:-1048576}" --parallel "${PARALLEL:-4}" \
    --fit off --no-context-shift --n-gpu-layers all \
    --cache-type-k "${KV_K:-q4_0}" --cache-type-v "${KV_V:-q4_0}" \
    --flash-attn on --batch-size "${BATCH_SIZE:-512}" --ubatch-size "${UBATCH_SIZE:-512}" \
    --cache-ram "${CACHE_RAM:-0}" \
    --threads "${THREADS:-6}" --threads-batch "${THREADS_BATCH:-8}" \
    --metrics --slots "$@"
