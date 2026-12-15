#!/usr/bin/env bash
# The loads of run_shared.sh sent over HTTP, to token-tram's server, vLLM or SGLang, all with CUDA
# graphs off and the same KV memory, page size, batch limit and prefill budget. A new server is started
# for each load. Usage: ./run_serving.sh <label> tram|vllm|sglang
#   VLLM_PYTHON, SGLANG_PYTHON  the python of the environment each is installed in
#   ONLY="name name"            just those loads; the rate sweep (sweep-serve-16, ...) is run only so
# vllm-graphs and sglang-graphs are the same with CUDA graphs on: vLLM still with its Triton attention,
# SGLang with its own default. EXTRA="flags" adds server flags.
# Serving loads also report goodput: requests a second whose first token came within 200 ms and whose
# later tokens took at most 15 ms each.
set -uo pipefail
cd "$(dirname "$0")"
label=${1:?usage: ./run_serving.sh <label> tram|vllm|sglang}
engine=${2:?usage: ./run_serving.sh <label> tram|vllm|sglang}
model=weights/Qwen3-0.6B
port=${PORT:-8765}
url=http://127.0.0.1:$port
# prompt tokens a step may prefill, the same for all three. At 512 every engine lost offline throughput,
# SGLang the most (8.1k against 8.9k tok/s on the shared load)
budget=${PREFILL:-2048}
loads=${ONLY:-latency shared-throughput shared-serve-light shared-serve-main shared-serve-stress \
    mixed-throughput mixed-serve mixed-serve-over longctx-throughput longctx-serve longctx-serve-over \
    skew-throughput skew-serve skew-serve-over squeeze-serve prefix-throughput prefix-serve prefix-serve-over \
    prefix-cold-serve prefix3k-serve long-throughput long-serve long-serve-over \
    ctx-128 ctx-512 ctx-1024 ctx-2048 ctx-4096}

start_server() { # <KV GiB>
    # tokens the KV memory holds: K and V, for every layer and KV head, two bytes (bfloat16) a number
    local tokens seq
    tokens=$(python -c "import json
c = json.load(open('$model/config.json'))
print(int($1 * 2**30) // (2 * c['num_hidden_layers'] * c['num_key_value_heads'] * c['head_dim'] * 2))")
    seq=$((tokens - 32 < 16384 ? tokens - 32 : 16384))
    local cmd
    case $engine in
        tram) cmd=(python -m impl.server --model $model --port $port --kv-gib "$1" --prefill-budget $budget) ;;
        vllm | vllm-graphs) cmd=(env VLLM_SERVER_DEV_MODE=1 PATH="$(dirname "${VLLM_PYTHON:?}"):$PATH" "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve $model
                   --port $port --dtype bfloat16 --seed 0
                   --kv-cache-memory-bytes "$(python -c "print(int($1 * 2**30))")" --block-size 16
                   --gpu-memory-utilization 0.8 --max-model-len $seq --max-num-seqs 256
                   --enable-chunked-prefill --max-num-batched-tokens $budget --enable-prefix-caching
                   --async-scheduling --enable-prompt-tokens-details --disable-log-stats
                   # its default here, FlashAttention, is much slower on this GPU: 4.9k against 8.7k tok/s
                   # on the shared-prefix load
                   --attention-backend TRITON_ATTN)
            [[ $engine == vllm ]] && cmd+=(--enforce-eager) ;;
        sglang | sglang-graphs) cmd=(env PATH="$(dirname "${SGLANG_PYTHON:?}"):$PATH" "$SGLANG_PYTHON" -m sglang.launch_server --model-path $model --port $port
                   --dtype bfloat16 --random-seed 0 --schedule-policy fcfs
                   --max-total-tokens "$tokens" --mem-fraction-static 0.8 --page-size 16 --context-length $seq
                   --max-running-requests 256 --chunked-prefill-size $budget --stream-interval 1
                   --enable-cache-report --log-level warning)
            # by default it builds decode graphs only up to a batch of 8 on a 16 GB GPU
            if [[ $engine == sglang ]]; then
                cmd+=(--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled --attention-backend triton)
            else
                cmd+=(--cuda-graph-max-bs-decode 256)
            fi ;;
        *) echo "unknown engine $engine"; exit 2 ;;
    esac
    cmd+=(${EXTRA:-})
    mkdir -p results/$label
    # its own process group, so that stopping it takes its child processes too
    setsid "${cmd[@]}" > results/$label/server.log 2>&1 &
    server=$!
    for _ in $(seq 1800); do
        curl -sf $url/health > /dev/null && return 0
        kill -0 $server 2> /dev/null || return 1
        sleep 0.5
    done
    return 1
}

stop_server() {
    kill -- -"$server" 2> /dev/null
    for _ in $(seq 60); do
        kill -0 -- -"$server" 2> /dev/null || return
        sleep 0.5
    done
    kill -9 -- -"$server" 2> /dev/null
}

server=
trap '[[ -n $server ]] && stop_server' EXIT
# WITH_SERVER="command" runs that once against a server instead of the loads
if [[ -n ${WITH_SERVER:-} ]]; then
    start_server 8 || { tail -20 results/$label/server.log; exit 1; }
    $WITH_SERVER
    exit
fi
failed=()
for load in $loads; do
    [[ -f results/$label/$load.json ]] && { echo "== $load: done already"; continue; }
    kv=8
    [[ $load == squeeze-serve ]] && kv=0.5
    extra=(--backend http --url $url)
    [[ $load == *-throughput ]] && extra+=(--repeats 3)
    [[ $load == *-serve* ]] && extra+=(--goodput ttft:200 tpot:15)
    if start_server $kv; then
        ONLY=$load ./run_shared.sh "$label" "${extra[@]}" || failed+=("$load")
    else
        echo "== $load: the server did not start"; tail -20 results/$label/server.log; failed+=("$load")
    fi
    stop_server
done
if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
