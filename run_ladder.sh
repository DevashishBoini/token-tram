#!/usr/bin/env bash
# The fixed set of loads this stage is measured with. Usage: ./run_ladder.sh <label> [engine flags...]
# A run whose JSON already exists is skipped, so a rerun picks up where it stopped.
# ONLY="name name" runs just those loads, so two stages can take turns on one load.
set -uo pipefail
cd "$(dirname "$0")"
label=${1:?usage: ./run_ladder.sh <label> [engine flags...]}
shift
extra=("$@")
failed=()

bench() { # <name> <mode> [args...]
    local name=$1 mode=$2
    shift 2
    if [[ -n ${ONLY:-} && " $ONLY " != *" $name "* ]]; then
        return
    fi
    if [[ -f results/$label/$name.json ]]; then
        echo "== $name: done already"
        return
    fi
    echo "== $name"
    python -m bench "$mode" --label "$label" --name "$name" "$@" ${extra[@]+"${extra[@]}"} || failed+=("$name")
}

bench latency latency
# the loads every stage is compared on: 256 tokens in and 128 out, each varied by half
load=(--input-len 256 --output-len 128 --range-ratio 0.5 --repeats 1)
bench ladder-throughput  throughput "${load[@]}" --num-prompts 64
bench ladder-serve-light serve "${load[@]}" --num-prompts 100 --request-rate 0.1
bench coldstart coldstart
bench roofline  roofline

# how a decode step grows with the length of the sequence: one request at a time
for len in 128 512 1024 2048 4096; do
    bench "ctx-$len" latency --batch-size 1 --input-len "$len" --output-len 64 --iterations 5 --num-warmups 1
done
# long prompts (1024 in, 128 out): all at once, then arriving at a rate
long=(--num-prompts 20 --input-len 1024 --output-len 128 --repeats 1)
bench long-throughput throughput "${long[@]}" --num-prompts 8
bench long-serve-low  serve "${long[@]}" --request-rate 0.03
bench long-serve      serve "${long[@]}" --request-rate 0.07

python -m bench report
if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
