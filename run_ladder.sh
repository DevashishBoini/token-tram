#!/usr/bin/env bash
# The fixed set of loads every rung is measured with. Usage: ./run_ladder.sh <label> [engine flags...]
# A run whose JSON already exists is skipped, so a rerun picks up where it stopped.
set -uo pipefail
cd "$(dirname "$0")"
label=${1:?usage: ./run_ladder.sh <label> [engine flags...]}
shift
extra=("$@")
failed=()

bench() { # <name> <mode> [args...]
    local name=$1 mode=$2
    shift 2
    if [[ -f results/$label/$name.json ]]; then
        echo "== $name: done already"
        return
    fi
    echo "== $name"
    python -m bench "$mode" --label "$label" --name "$name" "$@" ${extra[@]+"${extra[@]}"} || failed+=("$name")
}

bench latency          latency
bench core             throughput --num-prompts 32 --input-len 128 --output-len 64 --range-ratio 0.5
bench throughput       throughput --range-ratio 0.5
bench serve-2          serve --range-ratio 0.5 --request-rate 2
for rate in 1 4 8; do
    bench "serve-$rate" serve --range-ratio 0.5 --request-rate "$rate"
done
bench serve-prefix     serve --dataset shared-prefix --prefix-len 384 --input-len 128 --request-rate 4
bench serve-prefix-cold serve --dataset shared-prefix --prefix-len 384 --input-len 128 --request-rate 4 --cold
bench serve-longprompt serve --input-len 1024 --range-ratio 0.9 --request-rate 2 --prefill-token-budget 512
bench serve-longprompt-alternate serve --input-len 1024 --range-ratio 0.9 --request-rate 2 --prefill-token-budget 512 --schedule alternate
bench pressure         throughput --range-ratio 0.5 --kv-budget-gib 0.3
bench serve-cancel     serve --range-ratio 0.5 --request-rate 4 --cancel-ratio 0.2
bench coldstart        coldstart

python -m bench report
if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
