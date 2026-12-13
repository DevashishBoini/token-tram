# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-07-overlap | stage-08-fused-kernels |
|---|---|---|
| 128 | 11.0 | 4.0 (-63%) |
| 512 | 11.5 | 4.7 (-59%) |
| 1024 | 13.4 | 3.7 (-72%) |
| 2048 | 11.2 | 3.8 (-66%) |
| 4096 | 11.2 | 5.1 (-54%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-07-overlap 94780 GFLOP/s and 754 GB/s, stage-08-fused-kernels 94355 GFLOP/s and 746 GB/s. Ridge point: 126 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-07-overlap | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.6 | 14.7 | 11 | 3.5 |
| stage-07-overlap | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 17.8 | 9 | 3.9 |
| stage-07-overlap | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.7 | 17.8 | 10 | 4.2 |
| stage-07-overlap | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 1.9 | 16.9 | 11 | 4.8 |
| stage-07-overlap | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.2 | 18.4 | 12 | 6.0 |
| stage-08-fused-kernels | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.6 | 3.8 | 43 | 2.1 |
| stage-08-fused-kernels | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 4.6 | 36 | 2.4 |
| stage-08-fused-kernels | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 4.5 | 39 | 2.6 |
| stage-08-fused-kernels | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 1.9 | 4.3 | 45 | 3.2 |
| stage-08-fused-kernels | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.2 | 5.2 | 43 | 4.5 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-07-overlap | 1917.8 | 1137.1 | 50.4 | 876.7 | 23.8 |
| stage-08-fused-kernels | 3422.6 (+78%) | 1555.9 (+37%) | 903.6 (+1694%) | 56.2 (-94%) | 8.1 (-66%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 38.2 | 13.4 | 856.7 |
| stage-08-fused-kernels | 18.5 (-52%) | 3.7 (-72%) | 248.5 (-71%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 24.0 | 11.0 | 753.6 |
| stage-08-fused-kernels | 8.6 (-64%) | 4.0 (-63%) | 263.7 (-65%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 79.1 | 11.2 | 787.2 |
| stage-08-fused-kernels | 41.5 (-48%) | 3.8 (-66%) | 289.2 (-63%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 188.3 | 11.2 | 901.4 |
| stage-08-fused-kernels | 102.0 (-46%) | 5.1 (-54%) | 424.6 (-53%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 28.4 | 11.5 | 795.2 |
| stage-08-fused-kernels | 9.4 (-67%) | 4.7 (-59%) | 310.8 (-61%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-07-overlap | 37.6 | 11.6 | 785.1 |
| stage-08-fused-kernels | 23.0 (-39%) | 4.0 (-65%) | 278.4 (-65%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 43.9 / 157.1 / 222.8 | 12.0 / 12.9 / 13.4 | 11.5 / 13.9 / 15.0 | 1598.0 / 1737.4 / 1804.2 | 23.2 | 100 |
| stage-08-fused-kernels | 25.0 / 119.3 / 211.6 (-43%) | 4.2 / 4.6 / 4.8 (-65%) | 3.9 / 5.4 / 6.6 (-66%) | 569.3 / 632.9 / 728.0 (-64%) | 23.3 (+0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 43.9 / 50.8 / 72.3 | 12.2 / 13.4 / 14.0 | 11.6 / 14.0 / 15.2 | 1597.6 / 1744.6 / 1827.1 | 47.4 | 99 |
| stage-08-fused-kernels | 18.5 / 24.9 / 102.4 (-58%) | 3.8 / 4.2 / 4.3 (-69%) | 3.6 / 4.5 / 5.8 (-69%) | 504.8 / 551.8 / 638.4 (-68%) | 47.5 (+0%) | 100 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 133.8 / 141.3 / 244.8 | 13.8 / 16.0 / 19.0 | 11.4 / 13.7 / 127.1 | 1927.9 / 2167.4 / 2552.6 | 155.7 | 98 |
| stage-08-fused-kernels | 79.7 / 89.1 / 143.5 (-40%) | 4.5 / 5.0 / 5.4 (-67%) | 4.4 / 4.7 / 13.6 (-62%) | 650.0 / 726.1 / 773.4 (-66%) | 157.6 (+1%) | 99 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 137.1 / 177.1 / 254.8 | 16.2 / 19.4 / 22.7 | 12.1 / 14.0 / 132.1 | 2194.6 / 2627.8 / 3019.9 | 246.3 | 97 |
| stage-08-fused-kernels | 87.4 / 111.5 / 161.6 (-36%) | 5.1 / 6.1 / 7.0 (-68%) | 4.6 / 5.8 / 15.0 (-62%) | 737.2 / 881.7 / 998.6 (-66%) | 250.1 (+2%) | 98 |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 40.0 / 52.0 / 62.8 | 12.9 / 13.3 / 14.0 | 11.7 / 14.0 / 36.1 | 3314.9 / 4569.5 / 4957.6 | 591.6 | 95 |
| stage-08-fused-kernels | 14.6 / 19.3 / 36.7 (-63%) | 3.9 / 4.2 / 5.9 (-70%) | 3.7 / 4.6 / 7.4 (-68%) | 1037.6 / 1389.4 / 1644.1 (-69%) | 611.2 (+3%) | 99 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 39.2 / 50.2 / 62.3 | 12.8 / 13.8 / 14.2 | 11.6 / 14.0 / 36.6 | 3290.7 / 4566.8 / 5031.7 | 768.7 | 94 |
| stage-08-fused-kernels | 14.3 / 19.7 / 26.9 (-63%) | 4.0 / 4.3 / 4.5 (-68%) | 3.9 / 4.6 / 5.9 (-67%) | 1062.9 / 1430.9 / 1588.8 (-68%) | 804.2 (+5%) | 98 |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## prefix-cold-serve

Mode `serve`, workload `61b639cc6ecb-cold`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-07-overlap | 32.0 / 37.9 / 43.4 | 12.8 / 13.8 / 14.4 | 11.6 / 14.3 / 27.9 | 1640.1 / 2332.5 / 2539.2 | 484.5 | 98 | 88.5 |
| stage-08-fused-kernels | 10.7 / 13.7 / 21.9 (-67%) | 4.0 / 4.7 / 5.5 (-68%) | 3.9 / 4.9 / 6.6 (-66%) | 523.4 / 740.4 / 866.4 (-68%) | 491.8 (+2%) | 99 | 88.5 (+0%) |

![throughput](prefix-cold-serve-61b639cc6ecb-cold-throughput.png)

![latency](prefix-cold-serve-61b639cc6ecb-cold-latency.png)

## prefix-serve

Mode `serve`, workload `61b639cc6ecb-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-07-overlap | 32.6 / 38.5 / 43.0 | 12.9 / 13.9 / 14.8 | 11.7 / 14.2 / 27.4 | 1637.7 / 2345.2 / 2605.4 | 484.4 | 98 | 88.8 |
| stage-08-fused-kernels | 10.5 / 13.0 / 15.3 (-68%) | 3.8 / 4.1 / 4.3 (-70%) | 3.7 / 4.4 / 5.3 (-68%) | 488.5 / 693.3 / 762.3 (-70%) | 491.6 (+1%) | 99 | 88.8 (+0%) |

![throughput](prefix-serve-61b639cc6ecb-warm-throughput.png)

![latency](prefix-serve-61b639cc6ecb-warm-latency.png)

## prefix-serve-over

Mode `serve`, workload `59a520fd890e-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-07-overlap | 33.4 / 40.0 / 44.1 | 14.6 / 16.5 / 17.3 | 12.6 / 24.0 / 37.8 | 1865.3 / 2694.0 / 3147.7 | 1370.8 | 92 | 88.8 |
| stage-08-fused-kernels | 11.2 / 13.8 / 16.7 (-66%) | 4.1 / 4.5 / 4.9 (-72%) | 4.0 / 4.9 / 6.5 (-68%) | 529.6 / 757.1 / 841.1 (-72%) | 1454.9 (+6%) | 98 | 88.8 (+0%) |

![throughput](prefix-serve-over-59a520fd890e-warm-throughput.png)

![latency](prefix-serve-over-59a520fd890e-warm-latency.png)

## prefix3k-serve

Mode `serve`, workload `375be1149413-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-07-overlap | 31.9 / 39.3 / 43.3 | 12.5 / 13.6 / 14.3 | 11.7 / 14.2 / 24.2 | 1614.7 / 2342.2 / 2547.8 | 243.9 | 98 | 95.9 |
| stage-08-fused-kernels | 13.7 / 17.1 / 19.3 (-57%) | 4.5 / 4.7 / 5.2 (-64%) | 4.5 / 4.8 / 6.9 (-61%) | 590.9 / 828.4 / 895.5 (-63%) | 246.7 (+1%) | 99 | 95.9 (+0%) |

![throughput](prefix3k-serve-375be1149413-warm-throughput.png)

![latency](prefix3k-serve-375be1149413-warm-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 28.5 / 42.3 / 161.7 | 11.9 / 12.6 / 13.5 | 11.6 / 13.7 / 15.6 | 1591.3 / 2195.1 / 2403.4 | 46.3 | 100 |
| stage-08-fused-kernels | 13.6 / 29.1 / 71.9 (-52%) | 4.3 / 7.1 / 12.6 (-64%) | 4.2 / 6.3 / 17.0 (-64%) | 611.9 / 849.0 / 1727.0 (-62%) | 46.4 (+0%) | 100 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 32.2 / 38.7 / 44.3 | 12.9 / 13.5 / 13.9 | 12.0 / 14.3 / 26.8 | 1725.7 / 2348.4 / 2516.7 | 420.8 | 97 |
| stage-08-fused-kernels | 10.2 / 13.7 / 18.9 (-68%) | 3.8 / 4.1 / 4.5 (-71%) | 3.7 / 4.4 / 5.5 (-69%) | 497.2 / 683.0 / 747.3 (-71%) | 430.4 (+2%) | 99 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 32.7 / 39.6 / 45.0 | 13.7 / 15.0 / 16.0 | 12.2 / 16.2 / 30.2 | 1741.4 / 2448.9 / 2794.5 | 923.2 | 96 |
| stage-08-fused-kernels | 10.6 / 12.9 / 14.3 (-67%) | 3.9 / 4.2 / 4.4 (-72%) | 3.8 / 4.5 / 5.5 (-69%) | 494.4 / 700.8 / 769.4 (-72%) | 949.7 (+3%) | 99 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 57.8 / 82.9 / 126.4 | 13.3 / 15.0 / 17.3 | 11.5 / 14.0 / 57.9 | 1725.7 / 2912.9 / 3400.7 | 340.4 | 96 |
| stage-08-fused-kernels | 23.7 / 38.6 / 46.7 (-59%) | 3.8 / 4.2 / 4.5 (-71%) | 3.7 / 4.4 / 8.9 (-68%) | 489.8 / 844.4 / 963.5 (-72%) | 349.6 (+3%) | 99 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 60.0 / 86.8 / 145.9 | 14.9 / 17.3 / 19.7 | 11.7 / 14.6 / 75.5 | 1900.4 / 3211.1 / 3733.6 | 601.8 | 93 |
| stage-08-fused-kernels | 24.8 / 40.3 / 53.5 (-59%) | 4.0 / 4.5 / 5.1 (-73%) | 3.8 / 4.6 / 10.1 (-68%) | 534.1 / 908.4 / 1033.7 (-72%) | 634.6 (+5%) | 98 |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## squeeze-serve

Mode `serve`, workload `841261646998`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 37.7 / 47.9 / 55.6 | 11.7 / 12.5 / 13.0 | 11.2 / 13.6 / 14.9 | 3141.6 / 4093.9 / 4423.3 | 104.8 | 99 |
| stage-08-fused-kernels | 12.8 / 17.3 / 48.1 (-66%) | 3.8 / 4.0 / 4.1 (-68%) | 3.6 / 4.3 / 5.4 (-68%) | 982.6 / 1310.3 / 1438.0 (-69%) | 105.6 (+1%) | 100 |

![throughput](squeeze-serve-841261646998-throughput.png)

![latency](squeeze-serve-841261646998-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-07-overlap | 12.3 | 1579.8 | 14217.9 | 1719.0 / 5950.9 / 6305.7 | 4935.0 / 8102.4 / 8102.4 |
| stage-08-fused-kernels | 24.4 (+98%) | 3125.3 (+98%) | 28127.6 (+98%) | 1344.4 / 2789.7 / 3120.8 (-22%) | 3349.7 / 4014.0 / 4091.7 (-32%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-07-overlap | 4.1 | 519.3 | 12982.1 | 6771.2 / 12801.3 / - | 11344.4 / 15775.6 / - |
| stage-08-fused-kernels | 7.5 (+84%) | 954.5 (+84%) | 23861.4 (+84%) | 3515.2 / 6780.7 / - (-48%) | 6150.4 / 8390.9 / - (-46%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-07-overlap | 12.5 | 3199.8 | 9652.0 | 2056.3 / 9775.8 / 10684.4 | 11175.7 / 14855.5 / 15941.2 |
| stage-08-fused-kernels | 23.9 (+92%) | 6136.3 (+92%) | 18509.7 (+92%) | 1358.8 / 5020.3 / 5507.0 (-34%) | 5881.7 / 7954.0 / 8335.2 (-47%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## prefix-throughput

Mode `throughput`, workload `cf76a3411289-warm`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms | prefix hit % |
|---|---|---|---|---|---|---|
| stage-07-overlap | 42.1 | 5415.5 | 54027.3 | 709.7 / 1275.6 / 1405.4 | 3831.3 / 4618.5 / 4749.2 | 88.7 |
| stage-08-fused-kernels | 62.6 (+49%) | 8046.9 (+49%) | 80279.5 (+49%) | 404.0 / 981.6 / 1169.0 (-43%) | 2487.3 / 3045.0 / 3142.6 (-35%) | 88.7 (+0%) |

![throughput](prefix-throughput-cf76a3411289-warm-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-07-overlap | 32.2 | 4111.6 | 12325.1 | 664.0 / 1171.3 / 1299.6 | 3159.3 / 3861.2 / 3977.5 |
| stage-08-fused-kernels | 66.8 (+108%) | 8536.0 (+108%) | 25587.8 (+108%) | 299.0 / 645.2 / 745.5 (-55%) | 1467.4 / 1768.5 / 1886.9 (-54%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-07-overlap | 11.8 | 1440.2 | 13483.4 | 6644.7 / 12387.4 / 13660.0 | 11641.2 / 15596.0 / 16769.0 |
| stage-08-fused-kernels | 20.7 (+76%) | 2539.2 (+76%) | 23771.6 (+76%) | 3340.9 / 7071.8 / 7943.6 (-50%) | 5877.4 / 8954.7 / 9528.9 (-50%) |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
