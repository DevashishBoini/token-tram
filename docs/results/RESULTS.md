# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-05-paged | stage-06-prefix |
|---|---|---|
| 128 | 13.4 | 13.2 (-1%) |
| 512 | 13.6 | 13.3 (-2%) |
| 1024 | 13.8 | 14.8 (+7%) |
| 2048 | 14.7 | 13.7 (-7%) |
| 4096 | 13.9 | 14.3 (+3%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-05-paged 92312 GFLOP/s and 692 GB/s, stage-06-prefix 96365 GFLOP/s and 726 GB/s. Ridge point: 133 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-05-paged | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 14.1 | 12 | 3.7 |
| stage-05-paged | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.8 | 16.4 | 11 | 3.9 |
| stage-05-paged | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.9 | 16.6 | 11 | 4.2 |
| stage-05-paged | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 24.5 | 8 | 4.9 |
| stage-05-paged | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.4 | 16.3 | 15 | 6.0 |
| stage-06-prefix | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 13.6 | 12 | 3.5 |
| stage-06-prefix | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 16.6 | 10 | 3.7 |
| stage-06-prefix | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 16.2 | 11 | 4.0 |
| stage-06-prefix | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.0 | 16.0 | 12 | 4.6 |
| stage-06-prefix | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.3 | 16.7 | 14 | 5.8 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-05-paged | 2330.5 | 1382.1 | 58.6 | 770.6 | 16.1 |
| stage-06-prefix | 2422.5 (+4%) | 1489.7 (+8%) | 61.8 (+5%) | 750.5 (-3%) | 17.6 (+9%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 41.5 | 13.8 | 945.2 |
| stage-06-prefix | 39.6 (-5%) | 14.8 (+7%) | 986.3 (+4%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 16.3 | 13.4 | 868.9 |
| stage-06-prefix | 14.8 (-9%) | 13.2 (-1%) | 862.0 (-1%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 92.8 | 14.7 | 1050.4 |
| stage-06-prefix | 88.4 (-5%) | 13.7 (-7%) | 969.0 (-8%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 225.9 | 13.9 | 1107.1 |
| stage-06-prefix | 215.1 (-5%) | 14.3 (+3%) | 1134.9 (+3%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 20.2 | 13.6 | 888.1 |
| stage-06-prefix | 19.7 (-2%) | 13.3 (-2%) | 874.8 (-1%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-05-paged | 36.2 | 13.9 | 928.1 |
| stage-06-prefix | 35.0 (-3%) | 14.0 (+0%) | 943.0 (+2%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 59.3 / 130.8 / 231.0 | 15.1 / 15.7 / 16.0 | 14.3 / 16.7 / 18.4 | 1978.7 / 2072.0 / 2137.2 | 23.2 | 100 |
| stage-06-prefix | 52.9 / 111.3 / 203.1 (-11%) | 14.5 / 15.9 / 18.7 (-4%) | 14.1 / 16.8 / 22.4 (-2%) | 1909.1 / 2103.5 / 2445.4 (-4%) | 23.2 (+0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 53.1 / 99.2 / 161.4 | 15.2 / 15.8 / 16.5 | 14.4 / 16.8 / 19.0 | 1992.1 / 2090.4 / 2181.5 | 47.3 | 99 |
| stage-06-prefix | 50.3 / 66.5 / 132.7 (-5%) | 14.8 / 15.5 / 16.0 (-3%) | 14.0 / 16.5 / 20.2 (-2%) | 1928.7 / 2020.5 / 2086.8 (-3%) | 47.3 (-0%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 161.8 / 172.3 / 303.0 | 18.3 / 22.3 / 25.8 | 14.7 / 16.9 / 168.3 | 2502.2 / 2994.4 / 3434.7 | 154.8 | 97 |
| stage-06-prefix | 158.5 / 177.1 / 297.5 (-2%) | 18.6 / 21.8 / 24.7 (+2%) | 14.9 / 17.4 / 166.8 (+1%) | 2538.0 / 2943.4 / 3299.1 (+1%) | 153.8 (-1%) | 97 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 165.4 / 226.3 / 310.9 | 23.2 / 28.6 / 32.7 | 16.5 / 18.6 / 173.9 | 3136.4 / 3789.5 / 4314.3 | 244.1 | 96 |
| stage-06-prefix | 163.4 / 230.4 / 311.2 (-1%) | 23.0 / 29.0 / 32.8 (-1%) | 16.1 / 18.7 / 180.1 (-2%) | 3113.7 / 3850.1 / 4335.5 (-1%) | 243.7 (-0%) | 96 |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 37.1 / 51.0 / 71.6 | 16.0 / 16.8 / 17.3 | 14.6 / 17.1 / 52.2 | 4052.1 / 5668.9 / 6153.1 | 584.5 | 94 |
| stage-06-prefix | 35.8 / 50.1 / 65.5 (-4%) | 15.9 / 17.3 / 19.1 (-1%) | 14.5 / 17.7 / 50.5 (-1%) | 4100.7 / 5585.8 / 6306.5 (+1%) | 583.2 (-0%) | 94 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 39.6 / 53.0 / 74.4 | 17.1 / 18.2 / 19.1 | 15.9 / 17.8 / 55.3 | 4316.9 / 6133.6 / 6682.2 | 752.5 | 92 |
| stage-06-prefix | 37.9 / 51.0 / 83.0 (-4%) | 16.7 / 18.1 / 19.1 (-3%) | 15.1 / 18.0 / 54.1 (-5%) | 4225.8 / 5845.5 / 6625.4 (-2%) | 755.5 (+0%) | 92 |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## prefix-cold-serve

Mode `serve`, workload `61b639cc6ecb-cold`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 69.7 / 101.7 / 137.1 | 19.2 / 22.6 / 24.5 | 14.6 / 17.6 / 129.0 | 2478.7 / 3615.1 / 4235.9 | 479.4 | 97 | 0.0 |
| stage-06-prefix | 24.9 / 30.5 / 37.0 (-64%) | 15.8 / 17.0 / 18.0 (-18%) | 14.3 / 17.8 / 35.5 (-2%) | 1960.0 / 2865.0 / 3169.9 (-21%) | 479.0 (-0%) | 97 | 88.5 |

![throughput](prefix-cold-serve-61b639cc6ecb-cold-throughput.png)

![latency](prefix-cold-serve-61b639cc6ecb-cold-latency.png)

## prefix-serve

Mode `serve`, workload `61b639cc6ecb-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 68.9 / 101.8 / 126.9 | 19.1 / 22.3 / 24.1 | 14.6 / 17.4 / 127.9 | 2495.6 / 3592.6 / 4165.6 | 481.0 | 97 | 0.0 |
| stage-06-prefix | 24.8 / 32.8 / 39.4 (-64%) | 16.3 / 17.4 / 18.2 (-15%) | 14.9 / 18.6 / 36.7 (+2%) | 2050.1 / 2944.8 / 3192.9 (-18%) | 479.6 (-0%) | 97 | 88.8 |

![throughput](prefix-serve-61b639cc6ecb-warm-throughput.png)

![latency](prefix-serve-61b639cc6ecb-warm-latency.png)

## prefix-serve-over

Mode `serve`, workload `59a520fd890e-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 4300.2 / 12264.1 / 13079.1 | 63.7 / 69.4 / 77.6 | 24.6 / 131.2 / 239.1 | 13500.5 / 17805.3 / 20051.5 | 912.7 | 61 **saturated** | 0.0 |
| stage-06-prefix | 26.5 / 34.0 / 38.5 (-99%) | 19.6 / 21.1 / 22.3 (-69%) | 16.0 / 33.0 / 55.7 (-35%) | 2446.8 / 3509.1 / 3862.9 (-82%) | 1338.4 (+47%) | 90 | 88.8 |

![throughput](prefix-serve-over-59a520fd890e-warm-throughput.png)

![latency](prefix-serve-over-59a520fd890e-warm-latency.png)

## prefix3k-serve

Mode `serve`, workload `375be1149413-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 193.1 / 360.9 / 550.4 | 25.0 / 35.4 / 41.0 | 16.6 / 19.4 / 364.7 | 3371.7 / 5496.9 / 6484.3 | 241.1 | 97 | 0.0 |
| stage-06-prefix | 29.7 / 36.3 / 44.6 (-85%) | 15.6 / 16.9 / 19.0 (-38%) | 14.5 / 17.8 / 37.7 (-13%) | 1979.3 / 2858.0 / 3366.5 (-41%) | 243.0 (+1%) | 98 | 95.9 |

![throughput](prefix3k-serve-375be1149413-warm-throughput.png)

![latency](prefix3k-serve-375be1149413-warm-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 26.7 / 68.9 / 179.1 | 14.7 / 15.7 / 16.1 | 14.1 / 16.8 / 19.4 | 1890.7 / 2727.3 / 2967.5 | 46.2 | 99 |
| stage-06-prefix | 26.3 / 47.8 / 81.3 (-2%) | 14.4 / 15.2 / 15.8 (-2%) | 13.9 / 16.2 / 20.1 (-1%) | 1859.1 / 2606.1 / 2837.8 (-2%) | 46.2 (-0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 23.8 / 31.2 / 37.6 | 15.1 / 15.6 / 16.2 | 13.9 / 16.8 / 33.4 | 1970.1 / 2744.5 / 2897.9 | 418.0 | 96 |
| stage-06-prefix | 25.4 / 34.4 / 41.0 (+7%) | 15.1 / 17.8 / 20.2 (-0%) | 14.2 / 18.6 / 38.6 (+2%) | 2041.4 / 2863.7 / 3315.5 (+4%) | 419.0 (+0%) | 96 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 26.0 / 33.7 / 47.2 | 17.8 / 18.9 / 19.6 | 15.7 / 29.9 / 52.0 | 2179.8 / 3216.4 / 3508.4 | 913.7 | 95 |
| stage-06-prefix | 25.9 / 31.8 / 41.0 (-1%) | 16.9 / 18.0 / 18.9 (-5%) | 14.6 / 29.0 / 47.2 (-7%) | 2122.1 / 2999.7 / 3386.9 (-3%) | 913.8 (+0%) | 95 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 61.8 / 95.9 / 156.7 | 17.1 / 19.2 / 22.0 | 14.3 / 17.2 / 97.2 | 2246.6 / 3631.2 / 4233.5 | 337.2 | 95 |
| stage-06-prefix | 61.6 / 96.6 / 152.7 (-0%) | 17.3 / 19.0 / 21.3 (+1%) | 14.5 / 17.0 / 94.4 (+1%) | 2197.7 / 3657.8 / 4221.6 (-2%) | 337.2 (-0%) | 95 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 66.7 / 105.2 / 173.6 | 21.0 / 24.3 / 30.8 | 15.1 / 18.8 / 137.1 | 2569.7 / 4490.6 / 5352.4 | 593.9 | 91 |
| stage-06-prefix | 66.6 / 121.2 / 244.2 (-0%) | 20.7 / 38.6 / 48.7 (-2%) | 15.2 / 36.8 / 158.7 (+1%) | 2595.0 / 6448.0 / 8472.2 (+1%) | 594.9 (+0%) | 92 |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## squeeze-serve

Mode `serve`, workload `841261646998`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 38.4 / 56.5 / 145.1 | 14.7 / 15.4 / 15.7 | 14.0 / 16.7 / 18.9 | 3820.8 / 4998.7 / 5599.1 | 104.4 | 99 |
| stage-06-prefix | 37.2 / 51.6 / 81.1 (-3%) | 14.4 / 15.5 / 16.5 (-2%) | 13.9 / 16.5 / 20.6 (-1%) | 3717.4 / 5054.8 / 5797.9 (-3%) | 104.3 (-0%) | 99 |

![throughput](squeeze-serve-841261646998-throughput.png)

![latency](squeeze-serve-841261646998-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-05-paged | 10.0 | 1278.6 | 11507.2 | 2105.2 / 7302.3 / 7729.3 | 6070.2 / 10011.0 / 10011.0 |
| stage-06-prefix | 10.3 (+3%) | 1318.6 (+3%) | 11867.1 (+3%) | 2035.9 / 7076.5 / 7495.9 (-3%) | 5877.9 / 9707.5 / 9707.5 (-3%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-05-paged | 3.0 | 385.5 | 9636.7 | 8891.4 / 17559.0 / - | 15791.6 / 21252.0 / - |
| stage-06-prefix | 3.2 (+8%) | 415.7 (+8%) | 10393.3 (+8%) | 8440.6 / 15930.8 / - (-5%) | 14163.7 / 19705.1 / - (-10%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-05-paged | 9.9 | 2538.5 | 7657.2 | 2543.2 / 12322.7 / 13472.0 | 14090.9 / 18672.7 / 20067.6 |
| stage-06-prefix | 10.1 (+2%) | 2582.8 (+2%) | 7790.8 (+2%) | 2461.0 / 12116.1 / 13271.0 (-3%) | 13880.8 / 18432.2 / 19743.9 (-1%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## prefix-throughput

Mode `throughput`, workload `cf76a3411289-warm`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms | prefix hit % |
|---|---|---|---|---|---|---|
| stage-05-paged | 7.4 | 957.8 | 9555.7 | 10254.9 / 20918.0 / 23696.3 | 17968.4 / 25711.8 / 26686.6 | 0.0 |
| stage-06-prefix | 34.7 (+366%) | 4462.7 (+366%) | 44522.1 (+366%) | 820.8 / 1482.7 / 1638.0 (-92%) | 4677.3 / 5626.9 / 5763.1 (-74%) | 88.7 |

![throughput](prefix-throughput-cf76a3411289-warm-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-05-paged | 26.2 | 3350.5 | 10043.6 | 792.8 / 1411.5 / 1570.4 | 3879.8 / 4724.0 / 4877.7 |
| stage-06-prefix | 25.6 (-2%) | 3275.4 (-2%) | 9818.4 (-2%) | 777.8 / 1384.7 / 1545.6 (-2%) | 3897.3 / 4821.3 / 4988.2 (+0%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-05-paged | 7.9 | 970.1 | 9081.9 | 10156.9 / 19199.1 / 21004.2 | 17894.0 / 23517.8 / 24918.0 |
| stage-06-prefix | 9.5 (+20%) | 1161.2 (+20%) | 10870.7 (+20%) | 8404.3 / 15513.5 / 17031.3 (-17%) | 14608.7 / 19434.2 / 20797.8 (-18%) |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
