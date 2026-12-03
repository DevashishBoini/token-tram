# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-00-naive | stage-01-kv-cache |
|---|---|---|
| 128 | 35.2 | 35.8 (+2%) |
| 512 | 80.0 | 36.7 (-54%) |
| 1024 | 145.7 | 37.1 (-75%) |
| 2048 | 290.8 | 37.7 (-87%) |
| 4096 | 656.7 | 38.6 (-94%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-00-naive 15306 GFLOP/s and 182 GB/s, stage-01-kv-cache 15263 GFLOP/s and 182 GB/s. Ridge point: 84 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-00-naive | 1 | 128 | 125.89 | 1.19 | 105.6 | compute | 8.2 | 37.3 | 22 | 27.2 |
| stage-00-naive | 1 | 512 | 493.40 | 1.19 | 413.9 | compute | 32.2 | 78.6 | 41 | 75.2 |
| stage-00-naive | 1 | 1024 | 1036.04 | 1.19 | 869.2 | compute | 67.7 | 142.9 | 47 | 139.9 |
| stage-00-naive | 1 | 2048 | 2301.69 | 1.19 | 1931.0 | compute | 150.4 | 277.8 | 54 | 278.2 |
| stage-00-naive | 1 | 4096 | 5554.56 | 1.19 | 4660.0 | compute | 362.9 | 630.3 | 58 | 637.1 |
| stage-01-kv-cache | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 6.6 | 36.1 | 18 | 10.7 |
| stage-01-kv-cache | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 6.9 | 44.2 | 16 | 10.0 |
| stage-01-kv-cache | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 7.2 | 42.8 | 17 | 10.3 |
| stage-01-kv-cache | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 7.8 | 43.6 | 18 | 10.9 |
| stage-01-kv-cache | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 9.1 | 44.2 | 21 | 12.2 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-00-naive | 21379.9 | 16134.6 | 1.0 | 2992.9 | 35.9 |
| stage-01-kv-cache | 20701.5 (-3%) | 15968.3 (-1%) | 1.4 (+36%) | 3296.2 (+10%) | 42.8 (+19%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 131.6 | 145.7 | 9331.6 |
| stage-01-kv-cache | 141.7 (+8%) | 37.1 (-75%) | 3734.0 (-60%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 33.7 | 35.2 | 2435.8 |
| stage-01-kv-cache | 35.9 (+7%) | 35.8 (+2%) | 2296.5 (-6%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 273.6 | 290.8 | 18604.8 |
| stage-01-kv-cache | 276.4 (+1%) | 37.7 (-87%) | 2902.5 (-84%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 630.6 | 656.7 | 42021.3 |
| stage-01-kv-cache | 599.1 (-5%) | 38.6 (-94%) | 3078.3 (-93%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 67.1 | 80.0 | 5602.5 |
| stage-01-kv-cache | 73.3 (+9%) | 36.7 (-54%) | 2543.4 (-55%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 19236.9 | 39.1 | 21673.1 |
| stage-01-kv-cache | 18094.4 (-6%) | 36.9 (-6%) | 20492.8 (-5%) |

## ladder-serve-light

Mode `serve`, workload `44abbd6d884b`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 1049.7 / 9720.4 / 13793.2 | 56.0 / 66.6 / 74.3 | 52.3 / 65.5 / 166.2 | 9857.1 / 15162.5 / 22405.9 | 10.3 | 99 |
| stage-01-kv-cache | 296.4 / 5148.4 / 7667.5 (-72%) | 39.8 / 56.3 / 77.3 (-29%) | 36.8 / 39.8 / 173.8 (-30%) | 6710.0 / 10216.9 / 12787.0 (-32%) | 10.3 (+0%) | 99 |

![throughput](ladder-serve-light-44abbd6d884b-throughput.png)

![latency](ladder-serve-light-44abbd6d884b-latency.png)

## long-serve

Mode `serve`, workload `9cd5c23ee2f5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 61348.3 / 97365.1 / - | 156.4 / 157.1 / - | 155.5 / 159.7 / 162.3 | 81213.2 / 117280.8 / - | 6.0 | 85 **saturated** |
| stage-01-kv-cache | 386.2 / 657.8 / - (-99%) | 38.2 / 43.2 / - (-76%) | 37.1 / 40.5 / 166.6 (-76%) | 5315.4 / 6423.3 / - (-93%) | 7.0 (+16%) | 99 |

![throughput](long-serve-9cd5c23ee2f5-throughput.png)

![latency](long-serve-9cd5c23ee2f5-latency.png)

## long-serve-low

Mode `serve`, workload `89e8ba841943`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 446.1 / 8586.2 / - | 149.3 / 153.5 / - | 150.2 / 155.6 / 159.3 | 19362.2 / 27955.7 / - | 3.0 | 98 |
| stage-01-kv-cache | 399.8 / 429.4 / - (-10%) | 39.1 / 46.9 / - (-74%) | 36.7 / 40.5 / 120.9 (-76%) | 5337.9 / 6376.2 / - (-72%) | 3.0 (+2%) | 99 |

![throughput](long-serve-low-89e8ba841943-throughput.png)

![latency](long-serve-low-89e8ba841943-latency.png)

## ladder-throughput

Mode `throughput`, workload `de0d6a01cd95`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.135 | 16.8 | 50.6 | 210606.9 / 397985.0 / - | 216568.2 / 407291.8 / - |
| stage-01-kv-cache | 0.191 (+42%) | 23.8 (+42%) | 71.7 (+42%) | 162786.6 / 285864.4 / - (-23%) | 166397.9 / 291337.2 / - (-23%) |

![throughput](ladder-throughput-de0d6a01cd95-throughput.png)

## long-throughput

Mode `throughput`, workload `345424fe7b8a`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.051 | 6.5 | 58.8 | 68159.3 / 123275.1 / - | 87668.4 / 142941.9 / - |
| stage-01-kv-cache | 0.183 (+259%) | 23.4 (+259%) | 210.8 (+259%) | 18743.8 / 34730.2 / - (-72%) | 24570.8 / 39834.8 / - (-72%) |

![throughput](long-throughput-345424fe7b8a-throughput.png)
