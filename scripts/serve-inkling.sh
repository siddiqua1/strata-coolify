#!/bin/sh
set -eu
: "${API_KEY:?set API_KEY as a Coolify secret}"
# Do not expose the bearer secret in the server's command-line arguments.
umask 077
printf '%s\n' "$API_KEY" > /run/inkling-api-key
unset API_KEY
model="/models/${MODEL_FILE:-Inkling-2-Mini-UD-Q3_K_XL.gguf}"
[ -r "$model" ] || { printf 'Model is missing or unreadable: %s\n' "$model" >&2; exit 1; }
# Fail cleanly if a host-side download is still incomplete. Download hashes are
# verified separately; rereading a multi-GB HDD model on every boot is costly.
case "${MODEL_FILE:-Inkling-2-Mini-UD-Q3_K_XL.gguf}" in
    Inkling-2-Mini-UD-Q3_K_XL.gguf) expected_size=13631778016 ;;
    Inkling-2-Mini-UD-Q4_K_XL.gguf) expected_size=17629759456 ;;
    *) expected_size=${MODEL_SIZE_BYTES:-0} ;;
esac
if [ "$expected_size" -gt 0 ] && [ "$(stat -c %s "$model")" -ne "$expected_size" ]; then
    printf 'Model size does not match its pinned artifact; finish and verify the download first.\n' >&2
    exit 1
fi
# Fixed placement is opt-in; the default retains the legacy all-CPU experts.
case "${MOE_PLACEMENT:-cpu-experts}" in
    cpu-experts)
        moe_cache_mib=${MOE_CACHE_MIB:-6656}
        set -- --cpu-moe "$@"
        ;;
    gpu-loop-experts)
        moe_cache_mib=${MOE_CACHE_MIB:-0}
        [ "$moe_cache_mib" = 0 ] || {
            printf 'gpu-loop-experts requires MOE_CACHE_MIB=0 (set it explicitly in Compose).\n' >&2
            exit 1
        }
        if [ "${LLAMA_ARG_CPU_MOE+x}" = x ] || [ "${LLAMA_ARG_N_CPU_MOE+x}" = x ]; then
            printf 'gpu-loop-experts conflicts with LLAMA_ARG_CPU_MOE / LLAMA_ARG_N_CPU_MOE; unset them.\n' >&2
            exit 1
        fi
        tensor_override=no
        for arg do
            case "$arg" in
                --cpu-moe|--cpu-moe=*|-cmoe|-cmoe=*|--n-cpu-moe|--n-cpu-moe=*|-ncmoe|-ncmoe=*)
                    printf 'gpu-loop-experts conflicts with CPU expert placement arguments.\n' >&2
                    exit 1
                    ;;
                --override-tensor=*CPU*|-ot=*CPU*)
                    printf 'gpu-loop-experts conflicts with CPU tensor overrides.\n' >&2
                    exit 1
                    ;;
            esac
            if [ "$tensor_override" = yes ]; then
                case "$arg" in
                    *CPU*)
                        printf 'gpu-loop-experts conflicts with CPU tensor overrides.\n' >&2
                        exit 1
                        ;;
                esac
            fi
            tensor_override=no
            case "$arg" in --override-tensor|-ot) tensor_override=yes ;; esac
        done
        # Physical blocks 6..17 stay on GPU; all three loop passes share weights.
        set -- --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_.*exps.*=CPU' "$@"
        ;;
    *)
        printf 'Unknown MOE_PLACEMENT; choose cpu-experts or gpu-loop-experts.\n' >&2
        exit 1
        ;;
esac
# Explicit total context: llama.cpp normally divides this across the slots.
# Disable fitting so it cannot silently reduce context to make allocation pass.
exec /opt/llama/llama-server \
    --model "$model" --alias inkling-2-mini \
    --host 0.0.0.0 --port 8080 --api-key-file /run/inkling-api-key \
    --jinja --ctx-size "${TOTAL_CONTEXT:-1048576}" --parallel "${PARALLEL:-4}" \
    --fit off --no-kv-unified --no-context-shift --n-gpu-layers all \
    --load-mode "${LOAD_MODE:-none}" \
    --moe-cache-mib "$moe_cache_mib" \
    --cache-type-k "${KV_K:-q4_0}" --cache-type-v "${KV_V:-q4_0}" \
    --flash-attn on --batch-size "${BATCH_SIZE:-128}" --ubatch-size "${UBATCH_SIZE:-1}" \
    --cache-ram 0 --ctx-checkpoints "${CTX_CHECKPOINTS:-1}" \
    --threads "${THREADS:-6}" --threads-batch "${THREADS_BATCH:-8}" \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --metrics --slots "$@"
