# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-00-naive | stage-01-kv-cache |
|---|---|---|
| 128 | 15.2 | 15.9 (+5%) |
| 512 | 19.6 | 15.4 (-22%) |
| 1024 | 28.0 | 14.8 (-47%) |
| 2048 | 51.7 | 15.5 (-70%) |
| 4096 | 114.9 | 15.2 (-87%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-00-naive 95016 GFLOP/s and 736 GB/s, stage-01-kv-cache 90689 GFLOP/s and 725 GB/s. Ridge point: 127 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-00-naive | 1 | 128 | 125.89 | 1.19 | 105.6 | memory | 1.6 | 16.3 | 10 | 6.1 |
| stage-00-naive | 1 | 512 | 493.40 | 1.19 | 413.9 | compute | 5.2 | 19.8 | 26 | 12.3 |
| stage-00-naive | 1 | 1024 | 1036.04 | 1.19 | 869.2 | compute | 10.9 | 27.8 | 39 | 21.5 |
| stage-00-naive | 1 | 2048 | 2301.69 | 1.19 | 1931.0 | compute | 24.2 | 51.2 | 47 | 46.1 |
| stage-00-naive | 1 | 4096 | 5554.56 | 1.19 | 4660.0 | compute | 58.5 | 114.6 | 51 | 110.5 |
| stage-01-kv-cache | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 15.9 | 11 | 3.6 |
| stage-01-kv-cache | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 18.3 | 9 | 3.7 |
| stage-01-kv-cache | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 17.7 | 10 | 3.9 |
| stage-01-kv-cache | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.0 | 16.9 | 12 | 4.1 |
| stage-01-kv-cache | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.3 | 17.2 | 13 | 4.2 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-00-naive | 2617.1 | 1693.3 | 0.013 | 649.1 | 17.0 |
| stage-01-kv-cache | 2665.8 (+2%) | 1702.6 (+1%) | 0.012 (-7%) | 566.3 (-13%) | 17.8 (+4%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 27.3 | 28.0 | 1787.9 |
| stage-01-kv-cache | 26.5 (-3%) | 14.8 (-47%) | 989.3 (-45%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 15.3 | 15.2 | 990.1 |
| stage-01-kv-cache | 17.4 (+14%) | 15.9 (+5%) | 1066.4 (+8%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 50.1 | 51.7 | 3275.1 |
| stage-01-kv-cache | 48.8 (-3%) | 15.5 (-70%) | 1044.4 (-68%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 108.9 | 114.9 | 7282.0 |
| stage-01-kv-cache | 114.3 (+5%) | 15.2 (-87%) | 1084.0 (-85%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 17.9 | 19.6 | 1274.2 |
| stage-01-kv-cache | 18.1 (+1%) | 15.4 (-22%) | 1033.1 (-19%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 7388.1 | 15.8 | 8436.9 |
| stage-01-kv-cache | 7035.5 (-5%) | 15.3 (-3%) | 8030.3 (-5%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 1029.0 / 5275.9 / 9586.0 | 29.1 / 29.4 / 29.6 | 28.9 / 30.8 / 32.6 | 4738.4 / 8963.9 / 13306.4 | 23.0 | 99 |
| stage-01-kv-cache | 46.0 / 1208.7 / 1927.1 (-96%) | 14.8 / 15.8 / 17.2 (-49%) | 14.5 / 17.3 / 21.0 (-50%) | 2010.9 / 3315.5 / 3793.1 (-58%) | 23.2 (+1%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 65173.2 / 115373.8 / 119786.5 | 30.3 / 30.5 / 30.6 | 30.2 / 32.2 / 34.1 | 69012.0 / 119228.7 / 123636.4 | 32.7 | 69 **saturated** |
| stage-01-kv-cache | 959.7 / 3656.2 / 7764.5 (-99%) | 15.5 / 16.3 / 16.7 (-49%) | 15.3 / 17.9 / 21.6 (-49%) | 2929.6 / 5661.4 / 9753.9 (-96%) | 46.9 (+44%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 2044.0 / 6951.7 / 12960.7 | 16.7 / 17.7 / 18.1 | 16.8 / 18.6 / 22.0 | 4213.6 / 8890.2 / 15759.9 | 45.8 | 98 |
| stage-01-kv-cache | 1320.6 / 4736.3 / 10889.0 (-35%) | 15.2 / 15.9 / 16.3 (-9%) | 14.8 / 17.6 / 21.2 (-12%) | 3268.2 / 6875.7 / 13378.4 (-22%) | 46.0 (+0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 176463.3 / 332826.8 / 366203.1 | 16.8 / 17.6 / 17.8 | 16.8 / 18.6 / 22.0 | 178996.6 / 334451.1 / 369005.4 | 59.5 | 14 **saturated** |
| stage-01-kv-cache | 153339.3 / 290647.2 / 320701.8 (-13%) | 15.0 / 15.4 / 15.7 (-11%) | 14.6 / 17.1 / 20.9 (-13%) | 155531.5 / 292024.2 / 323318.6 (-13%) | 66.6 (+12%) | 15 **saturated** |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.269 | 34.4 | 309.6 | 184430.3 / 331749.2 / 364731.3 | 188175.7 / 335416.7 / 368413.5 |
| stage-01-kv-cache | 0.510 (+90%) | 65.3 (+90%) | 588.0 (+90%) | 97534.5 / 175020.7 / 192059.9 (-47%) | 99374.1 / 176859.7 / 194013.4 (-47%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.464 | 59.3 | 177.7 | 132503.8 / 245169.9 / 272185.8 | 135239.4 / 247584.2 / 274295.5 |
| stage-01-kv-cache | 0.513 (+11%) | 65.6 (+11%) | 196.7 (+11%) | 120426.4 / 221962.7 / 245840.2 (-9%) | 122994.2 / 224163.1 / 247715.2 (-9%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)
