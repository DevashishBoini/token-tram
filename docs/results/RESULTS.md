# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-06-prefix | stage-07-overlap |
|---|---|---|
| 128 | 13.2 | 12.9 (-3%) |
| 512 | 13.3 | 13.3 (-1%) |
| 1024 | 14.8 | 13.1 (-11%) |
| 2048 | 13.7 | 13.0 (-5%) |
| 4096 | 14.3 | 13.2 (-8%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-06-prefix 96365 GFLOP/s and 726 GB/s, stage-07-overlap 96301 GFLOP/s and 723 GB/s. Ridge point: 133 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-06-prefix | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 13.6 | 12 | 3.5 |
| stage-06-prefix | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 16.6 | 10 | 3.7 |
| stage-06-prefix | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 16.2 | 11 | 4.0 |
| stage-06-prefix | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.0 | 16.0 | 12 | 4.6 |
| stage-06-prefix | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.3 | 16.7 | 14 | 5.8 |
| stage-07-overlap | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 12.9 | 13 | 3.5 |
| stage-07-overlap | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 16.6 | 10 | 3.7 |
| stage-07-overlap | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 18.1 | 10 | 4.0 |
| stage-07-overlap | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.0 | 17.1 | 12 | 4.7 |
| stage-07-overlap | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.3 | 16.1 | 14 | 5.8 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-06-prefix | 2422.5 | 1489.7 | 61.8 | 750.5 | 17.6 |
| stage-07-overlap | 2350.4 (-3%) | 1460.1 (-2%) | 58.3 (-6%) | 1020.8 (+36%) | 29.1 (+66%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 39.6 | 14.8 | 986.3 |
| stage-07-overlap | 45.4 (+15%) | 13.1 (-11%) | 887.7 (-10%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 14.8 | 13.2 | 862.0 |
| stage-07-overlap | 27.3 (+84%) | 12.9 (-3%) | 843.9 (-2%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 88.4 | 13.7 | 969.0 |
| stage-07-overlap | 91.9 (+4%) | 13.0 (-5%) | 911.2 (-6%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 215.1 | 14.3 | 1134.9 |
| stage-07-overlap | 213.2 (-1%) | 13.2 (-8%) | 1083.7 (-5%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 19.7 | 13.3 | 874.8 |
| stage-07-overlap | 29.3 (+49%) | 13.3 (-1%) | 880.6 (+1%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-06-prefix | 35.0 | 14.0 | 943.0 |
| stage-07-overlap | 43.2 (+24%) | 13.2 (-5%) | 881.2 (-7%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 52.9 / 111.3 / 203.1 | 14.5 / 15.9 / 18.7 | 14.1 / 16.8 / 22.4 | 1909.1 / 2103.5 / 2445.4 | 23.2 | 100 |
| stage-07-overlap | 73.9 / 143.7 / 213.9 (+40%) | 13.9 / 18.2 / 19.6 (-4%) | 14.2 / 18.7 / 25.0 (+1%) | 1883.5 / 2397.5 / 2573.9 (-1%) | 23.2 (+0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 50.3 / 66.5 / 132.7 | 14.8 / 15.5 / 16.0 | 14.0 / 16.5 / 20.2 | 1928.7 / 2020.5 / 2086.8 | 47.3 | 99 |
| stage-07-overlap | 58.7 / 77.8 / 169.3 (+17%) | 14.3 / 16.1 / 17.1 (-3%) | 13.8 / 16.8 / 21.8 (-2%) | 1871.7 / 2121.8 / 2257.6 (-3%) | 47.3 (-0%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 158.5 / 177.1 / 297.5 | 18.6 / 21.8 / 24.7 | 14.9 / 17.4 / 166.8 | 2538.0 / 2943.4 / 3299.1 | 153.8 | 97 |
| stage-07-overlap | 168.7 / 191.0 / 304.0 (+6%) | 18.0 / 21.9 / 24.8 (-3%) | 14.2 / 17.3 / 160.6 (-4%) | 2465.1 / 2974.7 / 3330.6 (-3%) | 155.1 (+1%) | 98 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 163.4 / 230.4 / 311.2 | 23.0 / 29.0 / 32.8 | 16.1 / 18.7 / 180.1 | 3113.7 / 3850.1 / 4335.5 | 243.7 | 96 |
| stage-07-overlap | 168.3 / 221.9 / 304.7 (+3%) | 20.4 / 26.4 / 29.3 (-11%) | 14.7 / 17.4 / 164.1 (-9%) | 2757.9 / 3565.2 / 3884.8 (-11%) | 244.0 (+0%) | 96 |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 35.8 / 50.1 / 65.5 | 15.9 / 17.3 / 19.1 | 14.5 / 17.7 / 50.5 | 4100.7 / 5585.8 / 6306.5 | 583.2 | 94 |
| stage-07-overlap | 49.0 / 62.0 / 95.5 (+37%) | 15.4 / 15.8 / 16.1 (-3%) | 14.0 / 17.2 / 44.9 (-3%) | 3965.0 / 5432.0 / 5824.3 (-3%) | 582.5 (-0%) | 94 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 37.9 / 51.0 / 83.0 | 16.7 / 18.1 / 19.1 | 15.1 / 18.0 / 54.1 | 4225.8 / 5845.5 / 6625.4 | 755.5 | 92 |
| stage-07-overlap | 47.4 / 61.8 / 79.1 (+25%) | 15.6 / 16.7 / 17.5 (-6%) | 14.1 / 17.6 / 47.6 (-7%) | 4007.0 / 5580.8 / 6156.4 (-5%) | 755.8 (+0%) | 92 |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## prefix-cold-serve

Mode `serve`, workload `61b639cc6ecb-cold`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-06-prefix | 24.9 / 30.5 / 37.0 | 15.8 / 17.0 / 18.0 | 14.3 / 17.8 / 35.5 | 1960.0 / 2865.0 / 3169.9 | 479.0 | 97 | 88.5 |
| stage-07-overlap | 39.7 / 51.7 / 65.5 (+59%) | 15.7 / 18.1 / 22.6 (-1%) | 14.6 / 20.0 / 38.2 (+3%) | 2034.1 / 2921.1 / 3642.7 (+4%) | 478.2 (-0%) | 97 | 88.5 (+0%) |

![throughput](prefix-cold-serve-61b639cc6ecb-cold-throughput.png)

![latency](prefix-cold-serve-61b639cc6ecb-cold-latency.png)

## prefix-serve

Mode `serve`, workload `61b639cc6ecb-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-06-prefix | 24.8 / 32.8 / 39.4 | 16.3 / 17.4 / 18.2 | 14.9 / 18.6 / 36.7 | 2050.1 / 2944.8 / 3192.9 | 479.6 | 97 | 88.8 |
| stage-07-overlap | 38.6 / 54.8 / 67.3 (+55%) | 15.0 / 20.7 / 21.9 (-8%) | 14.1 / 21.2 / 40.8 (-5%) | 1992.1 / 3121.4 / 3724.5 (-3%) | 482.4 (+1%) | 97 | 88.8 (+0%) |

![throughput](prefix-serve-61b639cc6ecb-warm-throughput.png)

![latency](prefix-serve-61b639cc6ecb-warm-latency.png)

## prefix-serve-over

Mode `serve`, workload `59a520fd890e-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-06-prefix | 26.5 / 34.0 / 38.5 | 19.6 / 21.1 / 22.3 | 16.0 / 33.0 / 55.7 | 2446.8 / 3509.1 / 3862.9 | 1338.4 | 90 | 88.8 |
| stage-07-overlap | 37.4 / 46.0 / 67.4 (+41%) | 17.0 / 18.1 / 19.0 (-13%) | 14.1 / 27.4 / 43.2 (-12%) | 2141.8 / 3070.8 / 3386.6 (-12%) | 1362.1 (+2%) | 92 | 88.8 (+0%) |

![throughput](prefix-serve-over-59a520fd890e-warm-throughput.png)

![latency](prefix-serve-over-59a520fd890e-warm-latency.png)

## prefix3k-serve

Mode `serve`, workload `375be1149413-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-06-prefix | 29.7 / 36.3 / 44.6 | 15.6 / 16.9 / 19.0 | 14.5 / 17.8 / 37.7 | 1979.3 / 2858.0 / 3366.5 | 243.0 | 98 | 95.9 |
| stage-07-overlap | 42.8 / 55.6 / 61.0 (+44%) | 15.5 / 17.7 / 18.3 (-1%) | 15.6 / 18.1 / 35.5 (+7%) | 2058.6 / 3015.8 / 3327.5 (+4%) | 242.2 (-0%) | 98 | 95.9 (+0%) |

![throughput](prefix3k-serve-375be1149413-warm-throughput.png)

![latency](prefix3k-serve-375be1149413-warm-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 26.3 / 47.8 / 81.3 | 14.4 / 15.2 / 15.8 | 13.9 / 16.2 / 20.1 | 1859.1 / 2606.1 / 2837.8 | 46.2 | 99 |
| stage-07-overlap | 39.4 / 57.1 / 137.8 (+50%) | 13.5 / 14.6 / 15.0 (-6%) | 13.1 / 15.7 / 18.4 (-6%) | 1822.6 / 2475.5 / 2720.7 (-2%) | 46.2 (+0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 25.4 / 34.4 / 41.0 | 15.1 / 17.8 / 20.2 | 14.2 / 18.6 / 38.6 | 2041.4 / 2863.7 / 3315.5 | 419.0 | 96 |
| stage-07-overlap | 37.3 / 45.5 / 54.7 (+47%) | 14.9 / 15.6 / 16.4 (-1%) | 13.8 / 17.0 / 30.6 (-2%) | 2014.1 / 2672.8 / 2979.5 (-1%) | 417.9 (-0%) | 96 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 25.9 / 31.8 / 41.0 | 16.9 / 18.0 / 18.9 | 14.6 / 29.0 / 47.2 | 2122.1 / 2999.7 / 3386.9 | 913.8 | 95 |
| stage-07-overlap | 37.8 / 45.4 / 52.2 (+46%) | 16.1 / 17.1 / 18.0 (-5%) | 14.2 / 25.6 / 41.9 (-3%) | 2021.1 / 2875.2 / 3139.5 (-5%) | 917.2 (+0%) | 96 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 61.6 / 96.6 / 152.7 | 17.3 / 19.0 / 21.3 | 14.5 / 17.0 / 94.4 | 2197.7 / 3657.8 / 4221.6 | 337.2 | 95 |
| stage-07-overlap | 68.8 / 104.8 / 161.7 (+12%) | 16.5 / 19.8 / 21.7 (-4%) | 14.1 / 18.1 / 84.6 (-3%) | 2192.2 / 3634.4 / 4255.2 (-0%) | 337.6 (+0%) | 95 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 66.6 / 121.2 / 244.2 | 20.7 / 38.6 / 48.7 | 15.2 / 36.8 / 158.7 | 2595.0 / 6448.0 / 8472.2 | 594.9 | 92 |
| stage-07-overlap | 75.2 / 121.3 / 181.6 (+13%) | 19.2 / 26.1 / 31.3 (-7%) | 14.6 / 21.4 / 122.4 (-4%) | 2402.8 / 4453.2 / 5687.9 (-7%) | 595.6 (+0%) | 92 |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## squeeze-serve

Mode `serve`, workload `841261646998`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 37.2 / 51.6 / 81.1 | 14.4 / 15.5 / 16.5 | 13.9 / 16.5 / 20.6 | 3717.4 / 5054.8 / 5797.9 | 104.3 | 99 |
| stage-07-overlap | 47.4 / 62.5 / 102.2 (+27%) | 13.9 / 14.6 / 15.1 (-4%) | 13.4 / 15.7 / 18.1 (-3%) | 3584.4 / 4793.5 / 5385.4 (-4%) | 104.4 (+0%) | 99 |

![throughput](squeeze-serve-841261646998-throughput.png)

![latency](squeeze-serve-841261646998-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-06-prefix | 10.3 | 1318.6 | 11867.1 | 2035.9 / 7076.5 / 7495.9 | 5877.9 / 9707.5 / 9707.5 |
| stage-07-overlap | 10.6 (+3%) | 1359.0 (+3%) | 12230.9 (+3%) | 1994.0 / 6867.1 / 7276.8 (-2%) | 5686.7 / 9418.7 / 9418.7 (-3%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-06-prefix | 3.2 | 415.7 | 10393.3 | 8440.6 / 15930.8 / - | 14163.7 / 19705.1 / - |
| stage-07-overlap | 3.4 (+5%) | 436.3 (+5%) | 10906.8 (+5%) | 7880.5 / 15189.6 / - (-7%) | 13448.4 / 18777.2 / - (-5%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-06-prefix | 10.1 | 2582.8 | 7790.8 | 2461.0 / 12116.1 / 13271.0 | 13880.8 / 18432.2 / 19743.9 |
| stage-07-overlap | 10.3 (+2%) | 2646.3 (+2%) | 7982.4 (+2%) | 2465.9 / 11922.5 / 13030.0 (+0%) | 13589.1 / 17952.0 / 19283.3 (-2%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## prefix-throughput

Mode `throughput`, workload `cf76a3411289-warm`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms | prefix hit % |
|---|---|---|---|---|---|---|
| stage-06-prefix | 34.7 | 4462.7 | 44522.1 | 820.8 / 1482.7 / 1638.0 | 4677.3 / 5626.9 / 5763.1 | 88.7 |
| stage-07-overlap | 35.6 (+2%) | 4572.4 (+2%) | 45616.8 (+2%) | 833.6 / 1470.0 / 1617.2 (+2%) | 4586.3 / 5501.0 / 5624.8 (-2%) | 88.7 (+0%) |

![throughput](prefix-throughput-cf76a3411289-warm-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-06-prefix | 25.6 | 3275.4 | 9818.4 | 777.8 / 1384.7 / 1545.6 | 3897.3 / 4821.3 / 4988.2 |
| stage-07-overlap | 28.0 (+9%) | 3585.9 (+9%) | 10749.2 (+9%) | 753.3 / 1331.5 / 1478.8 (-3%) | 3608.6 / 4409.7 / 4559.8 (-7%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-06-prefix | 9.5 | 1161.2 | 10870.7 | 8404.3 / 15513.5 / 17031.3 | 14608.7 / 19434.2 / 20797.8 |
| stage-07-overlap | 9.9 (+4%) | 1206.8 (+4%) | 11297.8 (+4%) | 8003.4 / 14727.7 / 16267.9 (-5%) | 13852.3 / 18627.5 / 19995.9 (-5%) |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
