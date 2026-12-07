#!/usr/bin/env bash
# The fixed set of loads every stage is measured with. Usage: ./run_shared.sh <label> [engine flags...]
# A run whose JSON already exists is skipped, so a rerun picks up where it stopped.
# ONLY="name name" runs just those loads, so two stages can take turns on one load.
set -uo pipefail
cd "$(dirname "$0")"
label=${1:?usage: ./run_shared.sh <label> [engine flags...]}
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

# arrival rates, calibrated once (about 70% of the continuous engine's capacity on each load:
# 1.20, 1.23 and 1.75 requests per second on an RTX 3050 Laptop) and then frozen
main_rate=0.8   # the common traffic
long_rate=0.8   # the mix with long prompts
prefix_rate=1.2 # the shared-prefix suite

# the loads every stage is compared on: 256 tokens in and 128 out, each varied by half
load=(--input-len 256 --output-len 128 --range-ratio 0.5)
bench latency            latency
bench shared-throughput  throughput "${load[@]}" --num-prompts 64
bench shared-serve-light serve "${load[@]}" --num-prompts 100 --request-rate 0.1 --repeats 1
bench shared-serve-main  serve "${load[@]}" --num-prompts 200 --request-rate "$main_rate"
bench coldstart          coldstart
bench roofline           roofline
bench roofline-batch     roofline --lengths 256 --batch-sizes 1 2 4 8 16

# how a decode step grows with the length of the sequence: one request at a time
for len in 128 512 1024 2048 4096; do
    bench "ctx-$len" latency --batch-size 1 --input-len "$len" --output-len 64 --iterations 5 --num-warmups 1
done
# long prompts (1024 in, 128 out): all at once, then arriving at a rate
long=(--num-prompts 20 --input-len 1024 --output-len 128 --repeats 1)
bench long-throughput throughput "${long[@]}" --num-prompts 8
bench long-serve-low  serve "${long[@]}" --request-rate 0.03
bench long-serve      serve "${long[@]}" --request-rate 0.07

# one load per optimization
varied=(--num-prompts 128 --input-len 256 --output-range 16 512)
bench mixed-lengths throughput "${varied[@]}"
bench pressure      throughput "${varied[@]}" --kv-budget-gib 0.3 --max-batch 32
mix=(--num-prompts 128 --input-len 128 --output-len 128 --long-fraction 0.1 --long-input-len 3072)
bench long-mix           serve "${mix[@]}" --request-rate "$long_rate"
bench long-mix-alternate serve "${mix[@]}" --request-rate "$long_rate" --schedule alternate
bench decode-heavy  throughput --num-prompts 64 --input-len 64 --output-len 512
bench cancel        serve "${load[@]}" --num-prompts 200 --request-rate "$main_rate" --cancel-ratio 0.2 --repeats 1

# shared prefixes: every prompt is 1024 tokens, of which 0 to 960 are shared
prefix=(--dataset shared-prefix --num-prompts 200 --output-len 64 --request-rate "$prefix_rate" --repeats 1)
for point in 0:0 25:256 50:512 94:960; do
    shared=${point#*:}
    bench "prefix-${point%:*}" serve "${prefix[@]}" --prefix-len "$shared" --input-len $((1024 - shared))
done
three_quarters=("${prefix[@]}" --prefix-len 768 --input-len 256)
bench prefix-75      serve "${three_quarters[@]}" --repeats 3
bench prefix-75-cold serve "${three_quarters[@]}" --repeats 3 --cold
for groups in 8 32; do # 32 prefixes are more than the KV cache holds
    bench "prefix-75-g$groups" serve "${three_quarters[@]}" --prefix-groups "$groups" --num-warmups "$groups"
done

python -m bench report
if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
