#!/usr/bin/env bash
# The fixed set of loads this stage is measured with on the RTX 5070 Ti (16 GB). Usage: ./run_shared.sh <label> [engine flags...]
# Stage 05 and later: ./run_shared.sh stage-05-paged   (--max-batch 256 by default: pages, not rows, limit the memory)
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

bench latency latency
load=(--input-len 256 --output-len 128 --range-ratio 0.5 --repeats 1)
bench shared-throughput  throughput "${load[@]}" --num-prompts 128
bench shared-serve-light serve "${load[@]}" --num-prompts 150 --request-rate 0.4
bench shared-serve-main  serve "${load[@]}" --num-prompts 200 --request-rate 3.5
bench shared-serve-stress serve "${load[@]}" --num-prompts 400 --request-rate 8
mixed=(--input-len 512 --output-len 256 --range-ratio 0.5 --repeats 1)
bench mixed-throughput throughput "${mixed[@]}" --num-prompts 200
bench mixed-serve      serve "${mixed[@]}" --num-prompts 200 --request-rate 2.5
bench mixed-serve-over serve "${mixed[@]}" --num-prompts 200 --request-rate 3.3
# prompts of 3,072 tokens, where a prefill is long enough to stall decoding
longctx=(--input-len 3072 --output-len 128 --range-ratio 0 --repeats 1)
bench longctx-throughput throughput "${longctx[@]}" --num-prompts 64
bench longctx-serve      serve "${longctx[@]}" --num-prompts 100 --request-rate 1.5
bench longctx-serve-over serve "${longctx[@]}" --num-prompts 100 --request-rate 2.4
# prompts of 102 to 1,945 tokens: with rows (stage 04, --max-batch 32) every request is given room for the longest
skew=(--input-len 1024 --output-len 128 --range-ratio 0.9 --repeats 1)
bench skew-throughput throughput "${skew[@]}" --num-prompts 200
bench skew-serve      serve "${skew[@]}" --num-prompts 200 --request-rate 3
bench skew-serve-over serve "${skew[@]}" --num-prompts 200 --request-rate 5.5
# a KV cache of 0.5 GiB, about 4,600 tokens: requests are preempted and prefilled again
squeeze=(--input-len 512 --output-len 256 --range-ratio 0.5 --repeats 1 --kv-gib 0.5)
bench squeeze-serve serve "${squeeze[@]}" --num-prompts 100 --request-rate 0.5
# every prompt starts with the same 1,024 tokens (a system prompt) and ends with its own 64 to 192
prefix=(--dataset shared-prefix --prefix-len 1024 --input-len 128 --output-len 128 --range-ratio 0.5 --repeats 1)
bench prefix-throughput  throughput "${prefix[@]}" --num-prompts 200
bench prefix-serve       serve "${prefix[@]}" --num-prompts 300 --request-rate 4
bench prefix-serve-over  serve "${prefix[@]}" --num-prompts 300 --request-rate 12
bench prefix-cold-serve  serve "${prefix[@]}" --num-prompts 300 --request-rate 4 --cold  # the first requests fill the cache
# a 3,072-token system prompt
bench prefix3k-serve serve --dataset shared-prefix --prefix-len 3072 --input-len 128 --output-len 128 --range-ratio 0.5 --repeats 1 --num-prompts 200 --request-rate 2
bench coldstart coldstart
bench roofline  roofline --max-batch 1  # one long request: the whole KV budget in one row
for len in 128 512 1024 2048 4096; do
    bench "ctx-$len" latency --batch-size 1 --input-len "$len" --output-len 64 --iterations 5 --num-warmups 1 --max-batch 1
done
long=(--input-len 1024 --output-len 128 --repeats 1)
bench long-throughput throughput "${long[@]}" --num-prompts 100
bench long-serve      serve "${long[@]}" --num-prompts 100 --request-rate 0.22
bench long-serve-over serve "${long[@]}" --num-prompts 100 --request-rate 0.45

# the rate sweep: the common and the shared-prefix traffic at rising rates, to see where an engine stops
# keeping up. About 20 s of arrivals per point, at least 200 requests. Only run when named in ONLY
for rate in 4 8 16 32 40 48 64; do
    n=$((rate * 20 > 200 ? rate * 20 : 200))
    n=$((n > 1000 ? 1000 : n))
    if [[ -n ${ONLY:-} ]]; then
        bench "sweep-serve-$rate" serve "${load[@]}" --num-prompts $n --request-rate $rate
        bench "sweep-prefix-serve-$rate" serve "${prefix[@]}" --num-prompts $n --request-rate $rate
    fi
done

python -m bench report
if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
