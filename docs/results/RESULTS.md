# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-00-naive | stage-01-kv-cache | stage-02-static-batching | stage-03-continuous |
|---|---|---|---|---|
| 128 | 15.2 | 15.9 (+5%) | 15.0 (-5%) | 14.7 (-2%) |
| 512 | 19.6 | 15.4 (-22%) | 15.3 (-1%) | 15.1 (-1%) |
| 1024 | 28.0 | 14.8 (-47%) | 14.8 (+0%) | 15.2 (+3%) |
| 2048 | 51.7 | 15.5 (-70%) | 15.3 (-1%) | 16.5 (+8%) |
| 4096 | 114.9 | 15.2 (-87%) | 15.9 (+5%) | 16.0 (+0%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-00-naive 95016 GFLOP/s and 736 GB/s, stage-01-kv-cache 90689 GFLOP/s and 725 GB/s, stage-02-static-batching 97480 GFLOP/s and 734 GB/s, stage-03-continuous 86296 GFLOP/s and 672 GB/s. Ridge point: 127 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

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
| stage-02-static-batching | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.6 | 16.4 | 10 | 3.5 |
| stage-02-static-batching | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 20.6 | 8 | 3.8 |
| stage-02-static-batching | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 19.3 | 9 | 3.7 |
| stage-02-static-batching | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 1.9 | 17.4 | 11 | 4.1 |
| stage-02-static-batching | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.3 | 18.1 | 12 | 4.5 |
| stage-03-continuous | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.8 | 15.8 | 11 | 3.6 |
| stage-03-continuous | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.9 | 17.9 | 10 | 3.8 |
| stage-03-continuous | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 2.0 | 17.9 | 11 | 3.9 |
| stage-03-continuous | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 18.8 | 11 | 4.1 |
| stage-03-continuous | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.5 | 18.1 | 14 | 4.4 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-00-naive | 2617.1 | 1693.3 | 0.013 | 649.1 | 17.0 |
| stage-01-kv-cache | 2665.8 (+2%) | 1702.6 (+1%) | 0.012 (-7%) | 566.3 (-13%) | 17.8 (+4%) |
| stage-02-static-batching | 2612.3 (-2%) | 1631.3 (-4%) | 65.7 (+548232%) | 654.6 (+16%) | 16.7 (-6%) |
| stage-03-continuous | 2602.9 (-0%) | 1638.4 (+0%) | 64.3 (-2%) | 575.1 (-12%) | 17.2 (+3%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 27.3 | 28.0 | 1787.9 |
| stage-01-kv-cache | 26.5 (-3%) | 14.8 (-47%) | 989.3 (-45%) |
| stage-02-static-batching | 26.6 (+0%) | 14.8 (+0%) | 984.7 (-0%) |
| stage-03-continuous | 27.0 (+2%) | 15.2 (+3%) | 1009.4 (+3%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 15.3 | 15.2 | 990.1 |
| stage-01-kv-cache | 17.4 (+14%) | 15.9 (+5%) | 1066.4 (+8%) |
| stage-02-static-batching | 15.8 (-9%) | 15.0 (-5%) | 987.3 (-7%) |
| stage-03-continuous | 16.0 (+2%) | 14.7 (-2%) | 966.4 (-2%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 50.1 | 51.7 | 3275.1 |
| stage-01-kv-cache | 48.8 (-3%) | 15.5 (-70%) | 1044.4 (-68%) |
| stage-02-static-batching | 52.3 (+7%) | 15.3 (-1%) | 1047.1 (+0%) |
| stage-03-continuous | 49.7 (-5%) | 16.5 (+8%) | 1109.9 (+6%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 108.9 | 114.9 | 7282.0 |
| stage-01-kv-cache | 114.3 (+5%) | 15.2 (-87%) | 1084.0 (-85%) |
| stage-02-static-batching | 113.3 (-1%) | 15.9 (+5%) | 1135.3 (+5%) |
| stage-03-continuous | 113.1 (-0%) | 16.0 (+0%) | 1149.5 (+1%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 17.9 | 19.6 | 1274.2 |
| stage-01-kv-cache | 18.1 (+1%) | 15.4 (-22%) | 1033.1 (-19%) |
| stage-02-static-batching | 18.7 (+3%) | 15.3 (-1%) | 1006.0 (-3%) |
| stage-03-continuous | 19.5 (+4%) | 15.1 (-1%) | 996.4 (-1%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-00-naive | 7388.1 | 15.8 | 8436.9 |
| stage-01-kv-cache | 7035.5 (-5%) | 15.3 (-3%) | 8030.3 (-5%) |
| stage-02-static-batching | 25.4 (-100%) | 15.7 (+3%) | 1037.2 (-87%) |
| stage-03-continuous | 25.0 (-2%) | 15.7 (-1%) | 1045.7 (+1%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 1029.0 / 5275.9 / 9586.0 | 29.1 / 29.4 / 29.6 | 28.9 / 30.8 / 32.6 | 4738.4 / 8963.9 / 13306.4 | 23.0 | 99 |
| stage-01-kv-cache | 46.0 / 1208.7 / 1927.1 (-96%) | 14.8 / 15.8 / 17.2 (-49%) | 14.5 / 17.3 / 21.0 (-50%) | 2010.9 / 3315.5 / 3793.1 (-58%) | 23.2 (+1%) | 100 |
| stage-02-static-batching | 49.5 / 1065.5 / 1901.6 (+8%) | 15.2 / 16.1 / 16.4 (+2%) | 14.9 / 17.7 / 21.2 (+2%) | 2063.9 / 2966.5 / 3871.9 (+3%) | 23.2 (-0%) | 100 |
| stage-03-continuous | 35.0 / 50.3 / 90.7 (-29%) | 16.1 / 17.8 / 19.1 (+6%) | 15.9 / 19.0 / 22.8 (+7%) | 2090.5 / 2291.5 / 2457.7 (+1%) | 23.2 (-0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 65173.2 / 115373.8 / 119786.5 | 30.3 / 30.5 / 30.6 | 30.2 / 32.2 / 34.1 | 69012.0 / 119228.7 / 123636.4 | 32.7 | 69 **saturated** |
| stage-01-kv-cache | 959.7 / 3656.2 / 7764.5 (-99%) | 15.5 / 16.3 / 16.7 (-49%) | 15.3 / 17.9 / 21.6 (-49%) | 2929.6 / 5661.4 / 9753.9 (-96%) | 46.9 (+44%) | 99 |
| stage-02-static-batching | 370.6 / 1590.6 / 1988.2 (-61%) | 16.2 / 16.7 / 16.8 (+4%) | 15.7 / 18.5 / 21.9 (+3%) | 2417.0 / 3606.0 / 4067.6 (-17%) | 47.2 (+0%) | 99 |
| stage-03-continuous | 37.1 / 50.7 / 93.7 (-90%) | 17.4 / 18.9 / 19.6 (+8%) | 17.2 / 19.9 / 24.8 (+10%) | 2244.9 / 2433.3 / 2531.4 (-7%) | 47.3 (+0%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-02-static-batching | 6841.6 / 12458.1 / 15274.9 | 33.7 / 39.1 / 39.7 | 34.0 / 40.3 / 43.8 | 15187.1 / 23386.8 / 26447.2 | 498.2 | 80 **saturated** |
| stage-03-continuous | 36.2 / 48.9 / 63.7 (-99%) | 31.2 / 35.5 / 37.7 (-7%) | 30.0 / 37.3 / 59.1 (-12%) | 7679.8 / 11475.4 / 12709.8 (-49%) | 558.0 (+12%) | 90 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-02-static-batching | 8943.4 / 16822.3 / 20621.4 | 39.9 / 48.2 / 49.6 | 40.2 / 49.1 / 53.8 | 19512.7 / 28978.3 / 34481.4 | 569.2 | 70 **saturated** |
| stage-03-continuous | 38.1 / 57.2 / 67.5 (-100%) | 37.9 / 46.9 / 49.7 (-5%) | 36.8 / 49.2 / 74.1 (-8%) | 9725.9 / 13930.6 / 16918.9 (-50%) | 694.0 (+22%) | 85 **saturated** |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 2044.0 / 6951.7 / 12960.7 | 16.7 / 17.7 / 18.1 | 16.8 / 18.6 / 22.0 | 4213.6 / 8890.2 / 15759.9 | 45.8 | 98 |
| stage-01-kv-cache | 1320.6 / 4736.3 / 10889.0 (-35%) | 15.2 / 15.9 / 16.3 (-9%) | 14.8 / 17.6 / 21.2 (-12%) | 3268.2 / 6875.7 / 13378.4 (-22%) | 46.0 (+0%) | 99 |
| stage-02-static-batching | 455.5 / 2139.2 / 2841.6 (-66%) | 16.1 / 18.2 / 22.2 (+6%) | 16.0 / 19.6 / 25.1 (+8%) | 2799.1 / 4355.6 / 5397.2 (-14%) | 46.0 (-0%) | 99 |
| stage-03-continuous | 21.6 / 29.9 / 42.9 (-95%) | 16.4 / 17.6 / 18.5 (+2%) | 16.1 / 19.2 / 24.5 (+0%) | 2148.8 / 2944.1 / 3379.6 (-23%) | 46.2 (+0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-00-naive | 176463.3 / 332826.8 / 366203.1 | 16.8 / 17.6 / 17.8 | 16.8 / 18.6 / 22.0 | 178996.6 / 334451.1 / 369005.4 | 59.5 | 14 **saturated** |
| stage-01-kv-cache | 153339.3 / 290647.2 / 320701.8 (-13%) | 15.0 / 15.4 / 15.7 (-11%) | 14.6 / 17.1 / 20.9 (-13%) | 155531.5 / 292024.2 / 323318.6 (-13%) | 66.6 (+12%) | 15 **saturated** |
| stage-02-static-batching | 1830.7 / 3269.4 / 3703.0 (-99%) | 18.7 / 19.5 / 19.8 (+25%) | 18.6 / 20.4 / 23.7 (+28%) | 4192.3 / 5871.3 / 7056.3 (-97%) | 392.6 (+490%) | 90 |
| stage-03-continuous | 26.9 / 33.6 / 37.1 (-99%) | 19.1 / 20.2 / 20.5 (+2%) | 18.1 / 21.1 / 37.8 (-3%) | 2493.1 / 3429.7 / 3773.9 (-41%) | 414.4 (+6%) | 95 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-02-static-batching | 2959.6 / 5405.9 / 6423.2 | 28.3 / 31.2 / 32.5 | 28.2 / 31.9 / 36.2 | 6343.3 / 9412.1 / 11000.1 | 831.6 | 87 **saturated** |
| stage-03-continuous | 28.9 / 39.1 / 47.8 (-99%) | 26.4 / 31.9 / 35.5 (-7%) | 23.9 / 41.3 / 60.6 (-15%) | 3275.9 / 4909.9 / 5836.1 (-48%) | 901.1 (+8%) | 94 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.269 | 34.4 | 309.6 | 184430.3 / 331749.2 / 364731.3 | 188175.7 / 335416.7 / 368413.5 |
| stage-01-kv-cache | 0.510 (+90%) | 65.3 (+90%) | 588.0 (+90%) | 97534.5 / 175020.7 / 192059.9 (-47%) | 99374.1 / 176859.7 / 194013.4 (-47%) |
| stage-02-static-batching | 10.5 (+1951%) | 1339.7 (+1951%) | 12057.6 (+1951%) | 1721.4 / 6549.3 / 6549.3 (-98%) | 5592.2 / 9554.1 / 9554.1 (-94%) |
| stage-03-continuous | 10.6 (+1%) | 1350.6 (+1%) | 12155.7 (+1%) | 1752.0 / 6469.1 / 6469.1 (+2%) | 5613.5 / 9477.0 / 9477.0 (+0%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-01-kv-cache | 0.236 | 60.6 | 182.7 | 419582.0 / 758250.8 / 837111.8 | 424282.5 / 764028.5 / 839947.1 |
| stage-02-static-batching | 2.8 (+1079%) | 714.0 (+1079%) | 2153.6 (+1079%) | 21646.3 / 43564.9 / 64303.5 (-95%) | 35561.0 / 61824.0 / 69807.7 (-92%) |
| stage-03-continuous | 3.8 (+38%) | 985.2 (+38%) | 2971.8 (+38%) | 16315.6 / 34879.3 / 40424.1 (-25%) | 32069.4 / 48554.5 / 51327.2 (-10%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-00-naive | 0.464 | 59.3 | 177.7 | 132503.8 / 245169.9 / 272185.8 | 135239.4 / 247584.2 / 274295.5 |
| stage-01-kv-cache | 0.513 (+11%) | 65.6 (+11%) | 196.7 (+11%) | 120426.4 / 221962.7 / 245840.2 (-9%) | 122994.2 / 224163.1 / 247715.2 (-9%) |
| stage-02-static-batching | 8.6 (+1581%) | 1103.2 (+1581%) | 3307.0 (+1581%) | 4404.6 / 8178.6 / 8178.6 (-96%) | 8940.4 / 13780.3 / 14757.1 (-93%) |
| stage-03-continuous | 10.3 (+20%) | 1319.2 (+20%) | 3954.6 (+20%) | 1735.1 / 6841.1 / 7806.2 (-61%) | 7869.7 / 11122.9 / 12104.1 (-12%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)
