# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-04-chunked | stage-05-paged |
|---|---|---|
| 128 | 16.4 | 13.4 (-19%) |
| 512 | 16.3 | 13.6 (-16%) |
| 1024 | 15.9 | 13.8 (-13%) |
| 2048 | 16.0 | 14.7 (-8%) |
| 4096 | 15.9 | 13.9 (-13%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-04-chunked 87258 GFLOP/s and 694 GB/s, stage-05-paged 92312 GFLOP/s and 692 GB/s. Ridge point: 130 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-04-chunked | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 16.2 | 11 | 3.7 |
| stage-04-chunked | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.8 | 18.6 | 10 | 3.9 |
| stage-04-chunked | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.9 | 20.0 | 9 | 4.0 |
| stage-04-chunked | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 17.9 | 12 | 4.3 |
| stage-04-chunked | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.4 | 18.3 | 13 | 4.6 |
| stage-05-paged | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 14.1 | 12 | 3.7 |
| stage-05-paged | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.8 | 16.4 | 11 | 3.9 |
| stage-05-paged | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.9 | 16.6 | 11 | 4.2 |
| stage-05-paged | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 24.5 | 8 | 4.9 |
| stage-05-paged | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.4 | 16.3 | 15 | 6.0 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-04-chunked | 2681.5 | 1698.6 | 68.1 | 588.5 | 17.7 |
| stage-05-paged | 2330.5 (-13%) | 1382.1 (-19%) | 58.6 (-14%) | 770.6 (+31%) | 16.1 (-9%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 47.0 | 15.9 | 1062.1 |
| stage-05-paged | 41.5 (-12%) | 13.8 (-13%) | 945.2 (-11%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 17.6 | 16.4 | 1069.3 |
| stage-05-paged | 16.3 (-8%) | 13.4 (-19%) | 868.9 (-19%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 106.9 | 16.0 | 1132.9 |
| stage-05-paged | 92.8 (-13%) | 14.7 (-8%) | 1050.4 (-7%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 256.3 | 15.9 | 1272.1 |
| stage-05-paged | 225.9 (-12%) | 13.9 (-13%) | 1107.1 (-13%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 20.8 | 16.3 | 1069.2 |
| stage-05-paged | 20.2 (-3%) | 13.6 (-16%) | 888.1 (-17%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-04-chunked | 40.4 | 16.7 | 1111.9 |
| stage-05-paged | 36.2 (-10%) | 13.9 (-16%) | 928.1 (-17%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 60.6 / 113.0 / 220.2 | 17.0 / 19.5 / 20.0 | 16.9 / 20.3 / 24.0 | 2230.9 / 2532.5 / 2652.9 | 23.2 | 100 |
| stage-05-paged | 59.3 / 130.8 / 231.0 (-2%) | 15.1 / 15.7 / 16.0 (-11%) | 14.3 / 16.7 / 18.4 (-15%) | 1978.7 / 2072.0 / 2137.2 (-11%) | 23.2 (+0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 57.8 / 87.4 / 161.2 | 18.3 / 20.1 / 20.5 | 18.1 / 20.8 / 26.4 | 2394.1 / 2624.8 / 2654.4 | 47.3 | 99 |
| stage-05-paged | 53.1 / 99.2 / 161.4 (-8%) | 15.2 / 15.8 / 16.5 (-17%) | 14.4 / 16.8 / 19.0 (-20%) | 1992.1 / 2090.4 / 2181.5 (-17%) | 47.3 (+0%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 195.9 / 225.6 / 358.3 | 44.7 / 55.4 / 60.2 | 33.7 / 46.1 / 225.6 | 5874.8 / 7226.4 / 7834.1 | 151.8 | 96 |
| stage-05-paged | 161.8 / 172.3 / 303.0 (-17%) | 18.3 / 22.3 / 25.8 (-59%) | 14.7 / 16.9 / 168.3 (-56%) | 2502.2 / 2994.4 / 3434.7 (-57%) | 154.8 (+2%) | 97 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 3036.4 / 6583.7 / 7069.1 | 68.2 / 69.6 / 69.8 | 48.6 / 52.3 / 403.2 | 10772.9 / 15189.9 / 15885.3 | 214.2 | 84 **saturated** |
| stage-05-paged | 165.4 / 226.3 / 310.9 (-95%) | 23.2 / 28.6 / 32.7 (-66%) | 16.5 / 18.6 / 173.9 (-66%) | 3136.4 / 3789.5 / 4314.3 (-71%) | 244.1 (+14%) | 96 |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 46.8 / 63.8 / 101.1 | 33.0 / 38.3 / 40.8 | 31.0 / 38.9 / 76.7 | 8090.6 / 12189.1 / 13716.4 | 555.4 | 90 **saturated** |
| stage-05-paged | 37.1 / 51.0 / 71.6 (-21%) | 16.0 / 16.8 / 17.3 (-52%) | 14.6 / 17.1 / 52.2 (-53%) | 4052.1 / 5668.9 / 6153.1 (-50%) | 584.5 (+5%) | 94 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 52.8 / 81.4 / 114.0 | 40.5 / 50.4 / 53.6 | 38.1 / 51.8 / 95.6 | 10485.4 / 14701.5 / 17892.5 | 689.7 | 84 **saturated** |
| stage-05-paged | 39.6 / 53.0 / 74.4 (-25%) | 17.1 / 18.2 / 19.1 (-58%) | 15.9 / 17.8 / 55.3 (-58%) | 4316.9 / 6133.6 / 6682.2 (-59%) | 752.5 (+9%) | 92 |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## prefix-cold-serve

Mode `serve`, workload `61b639cc6ecb-cold`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 69.7 / 101.7 / 137.1 | 19.2 / 22.6 / 24.5 | 14.6 / 17.6 / 129.0 | 2478.7 / 3615.1 / 4235.9 | 479.4 | 97 | 0.0 |

![throughput](prefix-cold-serve-61b639cc6ecb-cold-throughput.png)

![latency](prefix-cold-serve-61b639cc6ecb-cold-latency.png)

## prefix-serve

Mode `serve`, workload `61b639cc6ecb-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 68.9 / 101.8 / 126.9 | 19.1 / 22.3 / 24.1 | 14.6 / 17.4 / 127.9 | 2495.6 / 3592.6 / 4165.6 | 481.0 | 97 | 0.0 |

![throughput](prefix-serve-61b639cc6ecb-warm-throughput.png)

![latency](prefix-serve-61b639cc6ecb-warm-latency.png)

## prefix-serve-over

Mode `serve`, workload `59a520fd890e-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 4300.2 / 12264.1 / 13079.1 | 63.7 / 69.4 / 77.6 | 24.6 / 131.2 / 239.1 | 13500.5 / 17805.3 / 20051.5 | 912.7 | 61 **saturated** | 0.0 |

![throughput](prefix-serve-over-59a520fd890e-warm-throughput.png)

![latency](prefix-serve-over-59a520fd890e-warm-latency.png)

## prefix3k-serve

Mode `serve`, workload `375be1149413-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| stage-05-paged | 193.1 / 360.9 / 550.4 | 25.0 / 35.4 / 41.0 | 16.6 / 19.4 / 364.7 | 3371.7 / 5496.9 / 6484.3 | 241.1 | 97 | 0.0 |

![throughput](prefix3k-serve-375be1149413-warm-throughput.png)

![latency](prefix3k-serve-375be1149413-warm-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 28.7 / 57.2 / 157.1 | 17.6 / 18.8 / 19.4 | 17.2 / 20.2 / 25.3 | 2285.7 / 3188.4 / 3543.3 | 46.2 | 99 |
| stage-05-paged | 26.7 / 68.9 / 179.1 (-7%) | 14.7 / 15.7 / 16.1 (-17%) | 14.1 / 16.8 / 19.4 (-18%) | 1890.7 / 2727.3 / 2967.5 (-17%) | 46.2 (+0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 28.0 / 36.7 / 47.2 | 21.2 / 23.2 / 23.5 | 19.9 / 23.5 / 41.6 | 2717.5 / 3852.6 / 4237.4 | 412.6 | 95 |
| stage-05-paged | 23.8 / 31.2 / 37.6 (-15%) | 15.1 / 15.6 / 16.2 (-29%) | 13.9 / 16.8 / 33.4 (-30%) | 1970.1 / 2744.5 / 2897.9 (-28%) | 418.0 (+1%) | 96 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 32.5 / 44.9 / 66.0 | 30.7 / 36.7 / 40.6 | 27.6 / 46.7 / 69.5 | 3799.8 / 5771.5 / 6807.5 | 896.9 | 94 |
| stage-05-paged | 26.0 / 33.7 / 47.2 (-20%) | 17.8 / 18.9 / 19.6 (-42%) | 15.7 / 29.9 / 52.0 (-43%) | 2179.8 / 3216.4 / 3508.4 (-43%) | 913.7 (+2%) | 95 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 64.6 / 96.7 / 157.9 | 28.6 / 35.2 / 39.1 | 24.9 / 32.9 / 111.6 | 3404.9 / 6268.3 / 7836.7 | 330.8 | 93 |
| stage-05-paged | 61.8 / 95.9 / 156.7 (-4%) | 17.1 / 19.2 / 22.0 (-40%) | 14.3 / 17.2 / 97.2 (-43%) | 2246.6 / 3631.2 / 4233.5 (-34%) | 337.2 (+2%) | 95 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 371.1 / 4680.4 / 5919.3 | 56.2 / 59.1 / 66.6 | 46.0 / 84.1 / 174.9 | 8064.6 / 12856.8 / 14881.9 | 492.4 | 76 **saturated** |
| stage-05-paged | 66.7 / 105.2 / 173.6 (-82%) | 21.0 / 24.3 / 30.8 (-63%) | 15.1 / 18.8 / 137.1 (-67%) | 2569.7 / 4490.6 / 5352.4 (-68%) | 593.9 (+21%) | 91 |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## squeeze-serve

Mode `serve`, workload `841261646998`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-05-paged | 38.4 / 56.5 / 145.1 | 14.7 / 15.4 / 15.7 | 14.0 / 16.7 / 18.9 | 3820.8 / 4998.7 / 5599.1 | 104.4 | 99 |

![throughput](squeeze-serve-841261646998-throughput.png)

![latency](squeeze-serve-841261646998-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 8.3 | 1059.2 | 9533.1 | 2327.6 / 8334.4 / 8748.3 | 7139.9 / 12084.3 / 12084.3 |
| stage-05-paged | 10.0 (+21%) | 1278.6 (+21%) | 11507.2 (+21%) | 2105.2 / 7302.3 / 7729.3 (-10%) | 6070.2 / 10011.0 / 10011.0 (-15%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 2.6 | 330.7 | 8266.7 | 10816.2 / 20325.2 / - | 15503.5 / 24774.1 / - |
| stage-05-paged | 3.0 (+17%) | 385.5 (+17%) | 9636.7 (+17%) | 8891.4 / 17559.0 / - (-18%) | 15791.6 / 21252.0 / - (+2%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 3.5 | 910.5 | 2746.6 | 17912.6 / 37742.6 / 43602.5 | 34695.9 / 52602.6 / 55534.3 |
| stage-05-paged | 9.9 (+179%) | 2538.5 (+179%) | 7657.2 (+179%) | 2543.2 / 12322.7 / 13472.0 (-86%) | 14090.9 / 18672.7 / 20067.6 (-59%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## prefix-throughput

Mode `throughput`, workload `cf76a3411289-warm`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms | prefix hit % |
|---|---|---|---|---|---|---|
| stage-05-paged | 7.4 | 957.8 | 9555.7 | 10254.9 / 20918.0 / 23696.3 | 17968.4 / 25711.8 / 26686.6 | 0.0 |

![throughput](prefix-throughput-cf76a3411289-warm-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 9.1 | 1157.5 | 3469.8 | 2487.1 / 8069.2 / 9088.6 | 9160.8 / 12708.5 / 13818.0 |
| stage-05-paged | 26.2 (+189%) | 3350.5 (+189%) | 10043.6 (+189%) | 792.8 / 1411.5 / 1570.4 (-68%) | 3879.8 / 4724.0 / 4877.7 (-58%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 4.3 | 520.6 | 4873.9 | 19438.9 / 36936.7 / 40681.9 | 25104.9 / 42590.6 / 46512.5 |
| stage-05-paged | 7.9 (+86%) | 970.1 (+86%) | 9081.9 (+86%) | 10156.9 / 19199.1 / 21004.2 (-48%) | 17894.0 / 23517.8 / 24918.0 (-29%) |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
