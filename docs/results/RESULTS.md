# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | stage-03-continuous | stage-04-chunked | stage-04-chunked-alternate |
|---|---|---|---|
| 128 | 14.7 | 16.4 (+12%) | 16.0 (-3%) |
| 512 | 15.1 | 16.3 (+7%) | 16.8 (+3%) |
| 1024 | 15.2 | 15.9 (+4%) | 16.9 (+6%) |
| 2048 | 16.5 | 16.0 (-3%) | 17.2 (+8%) |
| 4096 | 16.0 | 15.9 (-1%) | 17.2 (+8%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: stage-03-continuous 86296 GFLOP/s and 672 GB/s, stage-04-chunked 87258 GFLOP/s and 694 GB/s, stage-04-chunked-alternate 82457 GFLOP/s and 649 GB/s. Ridge point: 128 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-03-continuous | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.8 | 15.8 | 11 | 3.6 |
| stage-03-continuous | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.9 | 17.9 | 10 | 3.8 |
| stage-03-continuous | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 2.0 | 17.9 | 11 | 3.9 |
| stage-03-continuous | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 18.8 | 11 | 4.1 |
| stage-03-continuous | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.5 | 18.1 | 14 | 4.4 |
| stage-04-chunked | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.7 | 16.2 | 11 | 3.7 |
| stage-04-chunked | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.8 | 18.6 | 10 | 3.9 |
| stage-04-chunked | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.9 | 20.0 | 9 | 4.0 |
| stage-04-chunked | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.1 | 17.9 | 12 | 4.3 |
| stage-04-chunked | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.4 | 18.3 | 13 | 4.6 |
| stage-04-chunked-alternate | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.9 | 16.5 | 11 | 3.9 |
| stage-04-chunked-alternate | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.9 | 17.7 | 11 | 3.8 |
| stage-04-chunked-alternate | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 2.0 | 18.4 | 11 | 4.0 |
| stage-04-chunked-alternate | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 2.2 | 17.6 | 12 | 4.3 |
| stage-04-chunked-alternate | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.6 | 17.5 | 15 | 4.6 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| stage-03-continuous | 2602.9 | 1638.4 | 64.3 | 575.1 | 17.2 |
| stage-04-chunked | 2681.5 (+3%) | 1698.6 (+4%) | 68.1 (+6%) | 588.5 (+2%) | 17.7 (+3%) |
| stage-04-chunked-alternate | 2696.3 (+1%) | 1680.0 (-1%) | 67.3 (-1%) | 574.3 (-2%) | 17.5 (-1%) |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 27.0 | 15.2 | 1009.4 |
| stage-04-chunked | 47.0 (+74%) | 15.9 (+4%) | 1062.1 (+5%) |
| stage-04-chunked-alternate | 46.6 (-1%) | 16.9 (+6%) | 1122.2 (+6%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 16.0 | 14.7 | 966.4 |
| stage-04-chunked | 17.6 (+10%) | 16.4 (+12%) | 1069.3 (+11%) |
| stage-04-chunked-alternate | 19.0 (+7%) | 16.0 (-3%) | 1036.2 (-3%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 49.7 | 16.5 | 1109.9 |
| stage-04-chunked | 106.9 (+115%) | 16.0 (-3%) | 1132.9 (+2%) |
| stage-04-chunked-alternate | 108.4 (+1%) | 17.2 (+8%) | 1199.7 (+6%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 113.1 | 16.0 | 1149.5 |
| stage-04-chunked | 256.3 (+127%) | 15.9 (-1%) | 1272.1 (+11%) |
| stage-04-chunked-alternate | 266.1 (+4%) | 17.2 (+8%) | 1357.9 (+7%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 19.5 | 15.1 | 996.4 |
| stage-04-chunked | 20.8 (+7%) | 16.3 (+7%) | 1069.2 (+7%) |
| stage-04-chunked-alternate | 20.2 (-3%) | 16.8 (+3%) | 1086.4 (+2%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| stage-03-continuous | 25.0 | 15.7 | 1045.7 |
| stage-04-chunked | 40.4 (+61%) | 16.7 (+6%) | 1111.9 (+6%) |
| stage-04-chunked-alternate | 57.1 (+41%) | 18.8 (+13%) | 1260.5 (+13%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 35.0 / 50.3 / 90.7 | 16.1 / 17.8 / 19.1 | 15.9 / 19.0 / 22.8 | 2090.5 / 2291.5 / 2457.7 | 23.2 | 100 |
| stage-04-chunked | 60.6 / 113.0 / 220.2 (+73%) | 17.0 / 19.5 / 20.0 (+5%) | 16.9 / 20.3 / 24.0 (+6%) | 2230.9 / 2532.5 / 2652.9 (+7%) | 23.2 (-0%) | 100 |
| stage-04-chunked-alternate | 72.1 / 107.8 / 167.7 (+19%) | 17.3 / 19.6 / 20.7 (+2%) | 17.0 / 20.5 / 26.7 (+1%) | 2276.1 / 2565.8 / 2713.2 (+2%) | 23.2 (-0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 37.1 / 50.7 / 93.7 | 17.4 / 18.9 / 19.6 | 17.2 / 19.9 / 24.8 | 2244.9 / 2433.3 / 2531.4 | 47.3 | 99 |
| stage-04-chunked | 57.8 / 87.4 / 161.2 (+56%) | 18.3 / 20.1 / 20.5 (+5%) | 18.1 / 20.8 / 26.4 (+5%) | 2394.1 / 2624.8 / 2654.4 (+7%) | 47.3 (-0%) | 99 |
| stage-04-chunked-alternate | 75.3 / 90.2 / 186.6 (+30%) | 18.4 / 20.2 / 21.1 (+0%) | 18.1 / 21.0 / 39.7 (+0%) | 2405.1 / 2630.1 / 2761.6 (+0%) | 47.2 (-0%) | 99 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 99.8 / 115.5 / 188.7 | 37.4 / 44.2 / 47.0 | 32.9 / 42.1 / 129.7 | 4848.9 / 5768.8 / 6078.7 | 152.3 | 96 |
| stage-04-chunked | 195.9 / 225.6 / 358.3 (+96%) | 44.7 / 55.4 / 60.2 (+19%) | 33.7 / 46.1 / 225.6 (+3%) | 5874.8 / 7226.4 / 7834.1 (+21%) | 151.8 (-0%) | 96 |
| stage-04-chunked-alternate | 389.4 / 762.0 / 1051.6 (+99%) | 47.3 / 55.9 / 60.2 (+6%) | 40.9 / 71.8 / 80.4 (+21%) | 6458.6 / 7773.3 / 8105.7 (+10%) | 151.5 (-0%) | 95 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 172.3 / 1749.2 / 2869.5 | 56.9 / 59.7 / 59.8 | 48.2 / 53.7 / 142.3 | 7536.5 / 9268.2 / 10357.8 | 234.6 | 92 |
| stage-04-chunked | 3036.4 / 6583.7 / 7069.1 (+1662%) | 68.2 / 69.6 / 69.8 (+20%) | 48.6 / 52.3 / 403.2 (+1%) | 10772.9 / 15189.9 / 15885.3 (+43%) | 214.2 (-9%) | 84 **saturated** |
| stage-04-chunked-alternate | 4309.1 / 8353.1 / 9001.4 (+42%) | 70.1 / 70.4 / 70.4 (+3%) | 73.3 / 85.4 / 89.1 (+51%) | 12188.6 / 17250.9 / 17919.7 (+13%) | 206.4 (-4%) | 81 **saturated** |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 36.2 / 48.9 / 63.7 | 31.2 / 35.5 / 37.7 | 30.0 / 37.3 / 59.1 | 7679.8 / 11475.4 / 12709.8 | 558.0 | 90 |
| stage-04-chunked | 46.8 / 63.8 / 101.1 (+29%) | 33.0 / 38.3 / 40.8 (+6%) | 31.0 / 38.9 / 76.7 (+4%) | 8090.6 / 12189.1 / 13716.4 (+5%) | 555.4 (-0%) | 90 **saturated** |
| stage-04-chunked-alternate | 70.0 / 105.4 / 175.4 (+50%) | 33.2 / 39.0 / 41.2 (+1%) | 31.2 / 43.2 / 60.3 (+1%) | 8185.9 / 12228.2 / 13855.6 (+1%) | 555.2 (-0%) | 90 **saturated** |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 38.1 / 57.2 / 67.5 | 37.9 / 46.9 / 49.7 | 36.8 / 49.2 / 74.1 | 9725.9 / 13930.6 / 16918.9 | 694.0 | 85 **saturated** |
| stage-04-chunked | 52.8 / 81.4 / 114.0 (+38%) | 40.5 / 50.4 / 53.6 (+7%) | 38.1 / 51.8 / 95.6 (+3%) | 10485.4 / 14701.5 / 17892.5 (+8%) | 689.7 (-1%) | 84 **saturated** |
| stage-04-chunked-alternate | 79.2 / 143.2 / 231.8 (+50%) | 41.2 / 51.9 / 55.3 (+2%) | 39.4 / 59.2 / 80.0 (+3%) | 10758.2 / 15160.7 / 18473.1 (+3%) | 686.7 (-0%) | 84 **saturated** |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 21.6 / 29.9 / 42.9 | 16.4 / 17.6 / 18.5 | 16.1 / 19.2 / 24.5 | 2148.8 / 2944.1 / 3379.6 | 46.2 | 99 |
| stage-04-chunked | 28.7 / 57.2 / 157.1 (+33%) | 17.6 / 18.8 / 19.4 (+7%) | 17.2 / 20.2 / 25.3 (+7%) | 2285.7 / 3188.4 / 3543.3 (+6%) | 46.2 (-0%) | 99 |
| stage-04-chunked-alternate | 28.8 / 57.8 / 124.9 (+0%) | 17.9 / 19.1 / 19.7 (+1%) | 17.4 / 20.4 / 26.2 (+2%) | 2267.4 / 3241.7 / 3563.8 (-1%) | 46.2 (-0%) | 99 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 26.9 / 33.6 / 37.1 | 19.1 / 20.2 / 20.5 | 18.1 / 21.1 / 37.8 | 2493.1 / 3429.7 / 3773.9 | 414.4 | 95 |
| stage-04-chunked | 28.0 / 36.7 / 47.2 (+4%) | 21.2 / 23.2 / 23.5 (+11%) | 19.9 / 23.5 / 41.6 (+10%) | 2717.5 / 3852.6 / 4237.4 (+9%) | 412.6 (-0%) | 95 |
| stage-04-chunked-alternate | 31.3 / 39.7 / 67.5 (+12%) | 21.6 / 23.4 / 24.3 (+2%) | 20.3 / 24.5 / 42.4 (+2%) | 2759.5 / 3875.1 / 4284.1 (+2%) | 411.5 (-0%) | 95 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-03-continuous | 28.9 / 39.1 / 47.8 | 26.4 / 31.9 / 35.5 | 23.9 / 41.3 / 60.6 | 3275.9 / 4909.9 / 5836.1 | 901.1 | 94 |
| stage-04-chunked | 32.5 / 44.9 / 66.0 (+12%) | 30.7 / 36.7 / 40.6 (+16%) | 27.6 / 46.7 / 69.5 (+16%) | 3799.8 / 5771.5 / 6807.5 (+16%) | 896.9 (-0%) | 94 |
| stage-04-chunked-alternate | 35.3 / 59.2 / 96.9 (+9%) | 31.5 / 37.7 / 41.9 (+3%) | 28.4 / 47.5 / 58.0 (+3%) | 3868.6 / 5875.9 / 6973.0 (+2%) | 897.1 (+0%) | 94 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 64.6 / 96.7 / 157.9 | 28.6 / 35.2 / 39.1 | 24.9 / 32.9 / 111.6 | 3404.9 / 6268.3 / 7836.7 | 330.8 | 93 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| stage-04-chunked | 371.1 / 4680.4 / 5919.3 | 56.2 / 59.1 / 66.6 | 46.0 / 84.1 / 174.9 | 8064.6 / 12856.8 / 14881.9 | 492.4 | 76 **saturated** |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-03-continuous | 10.6 | 1350.6 | 12155.7 | 1752.0 / 6469.1 / 6469.1 | 5613.5 / 9477.0 / 9477.0 |
| stage-04-chunked | 8.3 (-22%) | 1059.2 (-22%) | 9533.1 (-22%) | 2327.6 / 8334.4 / 8748.3 (+33%) | 7139.9 / 12084.3 / 12084.3 (+27%) |
| stage-04-chunked-alternate | 5.1 (-38%) | 658.4 (-38%) | 5925.3 (-38%) | 5950.5 / 12585.6 / 14123.1 (+156%) | 15922.8 / 19023.7 / 19408.2 (+123%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-03-continuous | 3.2 | 413.7 | 10342.3 | 8987.2 / 16443.5 / - | 12373.7 / 19802.1 / - |
| stage-04-chunked | 2.6 (-20%) | 330.7 (-20%) | 8266.7 (-20%) | 10816.2 / 20325.2 / - (+20%) | 15503.5 / 24774.1 / - (+25%) |
| stage-04-chunked-alternate | 1.6 (-37%) | 209.4 (-37%) | 5235.0 (-37%) | 16587.7 / 31165.4 / - (+53%) | 25487.2 / 38111.2 / - (+64%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-03-continuous | 3.8 | 985.2 | 2971.8 | 16315.6 / 34879.3 / 40424.1 | 32069.4 / 48554.5 / 51327.2 |
| stage-04-chunked | 3.5 (-8%) | 910.5 (-8%) | 2746.6 (-8%) | 17912.6 / 37742.6 / 43602.5 (+10%) | 34695.9 / 52602.6 / 55534.3 (+8%) |
| stage-04-chunked-alternate | 3.5 (-2%) | 893.5 (-2%) | 2695.3 (-2%) | 18509.4 / 39297.2 / 44661.8 (+3%) | 35620.1 / 53649.8 / 56685.6 (+3%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-03-continuous | 10.3 | 1319.2 | 3954.6 | 1735.1 / 6841.1 / 7806.2 | 7869.7 / 11122.9 / 12104.1 |
| stage-04-chunked | 9.1 (-12%) | 1157.5 (-12%) | 3469.8 (-12%) | 2487.1 / 8069.2 / 9088.6 (+43%) | 9160.8 / 12708.5 / 13818.0 (+16%) |
| stage-04-chunked-alternate | 8.9 (-2%) | 1136.7 (-2%) | 3407.4 (-2%) | 2764.5 / 8296.4 / 9342.2 (+11%) | 9471.4 / 12969.1 / 14110.8 (+3%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| stage-04-chunked | 4.3 | 520.6 | 4873.9 | 19438.9 / 36936.7 / 40681.9 | 25104.9 / 42590.6 / 46512.5 |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
