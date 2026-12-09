# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-00-naive |
|---|---|
| 128 | 15.2 |
| 512 | 19.6 |
| 1024 | 28.0 |
| 2048 | 51.7 |
| 4096 | 114.9 |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-00-naive 95016 GFLOP/s and 736 GB/s. Ridge point: 129 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-00-naive | 1 | 128 | 125.89 | 1.19 | 105.6 | memory | 1.6 | 16.3 | 10 | 6.1 |
| stage-00-naive | 1 | 512 | 493.40 | 1.19 | 413.9 | compute | 5.2 | 19.8 | 26 | 12.3 |
| stage-00-naive | 1 | 1024 | 1036.04 | 1.19 | 869.2 | compute | 10.9 | 27.8 | 39 | 21.5 |
| stage-00-naive | 1 | 2048 | 2301.69 | 1.19 | 1931.0 | compute | 24.2 | 51.2 | 47 | 46.1 |
| stage-00-naive | 1 | 4096 | 5554.56 | 1.19 | 4660.0 | compute | 58.5 | 114.6 | 51 | 110.5 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-00-naive | 2617.1 | 1693.3 | 0.013 | 649.1 | 17.0 |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 27.3 | 28.0 | 1787.9 |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 15.3 | 15.2 | 990.1 |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 50.1 | 51.7 | 3275.1 |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 108.9 | 114.9 | 7282.0 |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 17.9 | 19.6 | 1274.2 |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 7388.1 | 15.8 | 8436.9 |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 1029.0 / 5275.9 / 9586.0 | 29.1 / 29.4 / 29.6 | 28.9 / 30.8 / 32.6 | 4738.4 / 8963.9 / 13306.4 | 23.0 | 99 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 65173.2 / 115373.8 / 119786.5 | 30.3 / 30.5 / 30.6 | 30.2 / 32.2 / 34.1 | 69012.0 / 119228.7 / 123636.4 | 32.7 | 69 **saturated** |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 2044.0 / 6951.7 / 12960.7 | 16.7 / 17.7 / 18.1 | 16.8 / 18.6 / 22.0 | 4213.6 / 8890.2 / 15759.9 | 45.8 | 98 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 176463.3 / 332826.8 / 366203.1 | 16.8 / 17.6 / 17.8 | 16.8 / 18.6 / 22.0 | 178996.6 / 334451.1 / 369005.4 | 59.5 | 14 **saturated** |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.269 | 34.4 | 309.6 | 184430.3 / 331749.2 / 364731.3 | 188175.7 / 335416.7 / 368413.5 |

![throughput](long-throughput-731c26efe514-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.464 | 59.3 | 177.7 | 132503.8 / 245169.9 / 272185.8 | 135239.4 / 247584.2 / 274295.5 |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)
