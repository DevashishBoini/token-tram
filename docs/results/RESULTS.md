# Benchmark results

Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change (of p50) against the row above.

## Decode step by sequence length

| prompt tokens | 0-token-tram-direct | 1-token-tram-http | 2-vllm-http | 3-sglang-http |
|---|---|---|---|---|
| 128 | 4.0 | 3.9 (-4%) | 8.9 (+131%) | 9.6 (+7%) |
| 512 | 4.7 | 3.7 (-20%) | 8.8 (+134%) | 9.5 (+9%) |
| 1024 | 3.7 | 3.9 (+6%) | 9.0 (+132%) | 9.6 (+7%) |
| 2048 | 3.8 | 3.6 (-6%) | 9.1 (+150%) | 9.6 (+6%) |
| 4096 | 5.1 | 4.6 (-10%) | 9.3 (+103%) | 9.5 (+1%) |

![decode step by length](decode-step-by-length.png)

## roofline

Measured ceilings: 0-token-tram-direct 94355 GFLOP/s and 746 GB/s. Ridge point: 126 FLOP/byte. A step with lower arithmetic intensity (AI) is limited by memory, one with higher by compute.

| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms | % of ceiling | GPU busy ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-token-tram-direct | 1 | 128 | 1.22 | 1.21 | 1.0 | memory | 1.6 | 3.8 | 43 | 2.1 |
| 0-token-tram-direct | 1 | 512 | 1.31 | 1.25 | 1.0 | memory | 1.7 | 4.6 | 36 | 2.4 |
| 0-token-tram-direct | 1 | 1024 | 1.43 | 1.31 | 1.1 | memory | 1.8 | 4.5 | 39 | 2.6 |
| 0-token-tram-direct | 1 | 2048 | 1.66 | 1.43 | 1.2 | memory | 1.9 | 4.3 | 45 | 3.2 |
| 0-token-tram-direct | 1 | 4096 | 2.13 | 1.66 | 1.3 | memory | 2.2 | 5.2 | 43 | 4.5 |

![roofline](roofline-c3f71be127df.png)

## coldstart

Mode `coldstart`, workload `128-16-0`.

| run | to ready | weights | engine init | 1st TTFT | 2nd TTFT |
|---|---|---|---|---|---|
| 0-token-tram-direct | 3422.6 | 1555.9 | 903.6 | 56.2 | 8.1 |

## ctx-1024

Mode `latency`, workload `caa25a2150de`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 18.5 | 3.7 | 248.5 |
| 1-token-tram-http | 17.8 (-4%) | 3.9 (+6%) | 270.7 (+9%) |
| 2-vllm-http | 34.0 (+91%) | 9.0 (+132%) | 620.6 (+129%) |
| 3-sglang-http | 38.2 (+12%) | 9.6 (+7%) | 649.3 (+5%) |

## ctx-128

Mode `latency`, workload `48d97e45278d`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 8.6 | 4.0 | 263.7 |
| 1-token-tram-http | 9.5 (+11%) | 3.9 (-4%) | 256.7 (-3%) |
| 2-vllm-http | 21.9 (+130%) | 8.9 (+131%) | 585.0 (+128%) |
| 3-sglang-http | 26.4 (+20%) | 9.6 (+7%) | 620.3 (+6%) |

## ctx-2048

Mode `latency`, workload `a43f70f75dfc`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 41.5 | 3.8 | 289.2 |
| 1-token-tram-http | 38.5 (-7%) | 3.6 (-6%) | 267.9 (-7%) |
| 2-vllm-http | 47.8 (+24%) | 9.1 (+150%) | 628.3 (+134%) |
| 3-sglang-http | 62.3 (+30%) | 9.6 (+6%) | 665.7 (+6%) |

## ctx-4096

Mode `latency`, workload `dfcac57c2920`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 102.0 | 5.1 | 424.6 |
| 1-token-tram-http | 97.6 (-4%) | 4.6 (-10%) | 388.1 (-9%) |
| 2-vllm-http | 102.5 (+5%) | 9.3 (+103%) | 722.4 (+86%) |
| 3-sglang-http | 125.2 (+22%) | 9.5 (+1%) | 719.0 (-0%) |

## ctx-512

Mode `latency`, workload `d2215701253f`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 9.4 | 4.7 | 310.8 |
| 1-token-tram-http | 9.2 (-2%) | 3.7 (-20%) | 254.9 (-18%) |
| 2-vllm-http | 20.7 (+124%) | 8.8 (+134%) | 589.1 (+131%) |
| 3-sglang-http | 27.0 (+30%) | 9.5 (+9%) | 625.5 (+6%) |

## latency

Mode `latency`, workload `fc3abae25cb4`.

| run | prefill p50 | decode step p50 | batch p50 |
|---|---|---|---|
| 0-token-tram-direct | 23.0 | 4.0 | 278.4 |
| 1-token-tram-http | 26.5 (+15%) | 4.2 (+4%) | 302.0 (+8%) |
| 2-vllm-http | 50.3 (+90%) | 10.6 (+151%) | 723.2 (+139%) |
| 3-sglang-http | 54.5 (+8%) | 9.9 (-6%) | 680.6 (-6%) |

## long-serve

Mode `serve`, workload `f4ef47164a71`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 25.0 / 119.3 / 211.6 | 4.2 / 4.6 / 4.8 | 3.9 / 5.4 / 6.6 | 569.3 / 632.9 / 728.0 | 23.3 | 100 |
| 1-token-tram-http | 23.8 / 181.3 / 248.2 (-5%) | 4.4 / 4.7 / 5.0 (+6%) | 4.2 / 5.5 / 8.8 (+6%) | 602.4 / 747.7 / 835.1 (+6%) | 23.3 (-0%) | 100 |
| 2-vllm-http | 38.7 / 165.8 / 227.9 (+63%) | 10.3 / 11.1 / 11.5 (+132%) | 10.0 / 12.4 / 16.9 (+141%) | 1363.9 / 1503.5 / 1613.7 (+126%) | 23.2 (-0%) | 100 |
| 3-sglang-http | 40.1 / 53.7 / 164.6 (+4%) | 10.0 / 11.1 / 11.5 (-3%) | 9.7 / 12.1 / 16.6 (-3%) | 1308.2 / 1453.5 / 1557.2 (-4%) | 23.2 (+0%) | 100 |

![throughput](long-serve-f4ef47164a71-throughput.png)

![latency](long-serve-f4ef47164a71-latency.png)

## long-serve-over

Mode `serve`, workload `b7f325319ad6`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 18.5 / 24.9 / 102.4 | 3.8 / 4.2 / 4.3 | 3.6 / 4.5 / 5.8 | 504.8 / 551.8 / 638.4 | 47.5 | 100 |
| 1-token-tram-http | 23.4 / 33.6 / 150.7 (+27%) | 4.4 / 4.7 / 5.0 (+15%) | 4.1 / 5.6 / 9.3 (+12%) | 582.7 / 629.5 / 710.3 (+15%) | 47.5 (-0%) | 100 |
| 2-vllm-http | 37.8 / 56.5 / 155.8 (+61%) | 10.4 / 11.0 / 11.8 (+138%) | 10.2 / 12.5 / 16.4 (+149%) | 1367.6 / 1459.8 / 1563.1 (+135%) | 47.4 (-0%) | 100 |
| 3-sglang-http | 42.4 / 52.5 / 59.7 (+12%) | 10.7 / 12.1 / 15.7 (+2%) | 10.4 / 13.7 / 21.7 (+2%) | 1393.6 / 1589.1 / 2046.8 (+2%) | 47.4 (+0%) | 100 |

![throughput](long-serve-over-b7f325319ad6-throughput.png)

![latency](long-serve-over-b7f325319ad6-latency.png)

## longctx-serve

Mode `serve`, workload `6d8f054aedcb`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 79.7 / 89.1 / 143.5 | 4.5 / 5.0 / 5.4 | 4.4 / 4.7 / 13.6 | 650.0 / 726.1 / 773.4 | 157.6 | 99 |
| 1-token-tram-http | 95.9 / 107.0 / 165.3 (+20%) | 5.3 / 6.0 / 6.5 (+17%) | 4.8 / 6.3 / 15.6 (+10%) | 769.8 / 844.6 / 931.6 (+18%) | 157.4 (-0%) | 99 |
| 2-vllm-http | 108.5 / 115.8 / 186.5 (+13%) | 10.9 / 11.4 / 11.9 (+105%) | 10.4 / 13.1 / 17.1 (+115%) | 1489.5 / 1562.0 / 1621.7 (+93%) | 155.7 (-1%) | 98 |
| 3-sglang-http | 100.3 / 125.6 / 200.7 (-8%) | 12.2 / 14.2 / 15.1 (+12%) | 10.8 / 13.8 / 82.0 (+4%) | 1649.3 / 1907.7 / 2029.2 (+11%) | 155.8 (+0%) | 98 |

![throughput](longctx-serve-6d8f054aedcb-throughput.png)

![latency](longctx-serve-6d8f054aedcb-latency.png)

## longctx-serve-over

Mode `serve`, workload `93a0fa2570d3`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 87.4 / 111.5 / 161.6 | 5.1 / 6.1 / 7.0 | 4.6 / 5.8 / 15.0 | 737.2 / 881.7 / 998.6 | 250.1 | 98 |
| 1-token-tram-http | 99.5 / 107.7 / 181.0 (+14%) | 5.6 / 6.5 / 7.3 (+9%) | 5.0 / 7.1 / 16.5 (+9%) | 807.3 / 934.5 / 1025.7 (+10%) | 250.5 (+0%) | 99 |
| 2-vllm-http | 109.9 / 122.1 / 191.1 (+10%) | 11.1 / 11.6 / 11.9 (+99%) | 10.5 / 13.8 / 17.5 (+111%) | 1515.3 / 1594.6 / 1641.7 (+88%) | 247.2 (-1%) | 97 |
| 3-sglang-http | 90.8 / 97.6 / 155.5 (-17%) | 11.5 / 12.9 / 13.8 (+4%) | 9.7 / 11.2 / 80.6 (-7%) | 1556.2 / 1728.5 / 1849.6 (+3%) | 247.6 (+0%) | 97 |

![throughput](longctx-serve-over-93a0fa2570d3-throughput.png)

![latency](longctx-serve-over-93a0fa2570d3-latency.png)

## mixed-serve

Mode `serve`, workload `2d373f8daee5`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 14.6 / 19.3 / 36.7 | 3.9 / 4.2 / 5.9 | 3.7 / 4.6 / 7.4 | 1037.6 / 1389.4 / 1644.1 | 611.2 | 99 |
| 1-token-tram-http | 20.0 / 26.7 / 32.7 (+37%) | 4.6 / 4.9 / 5.1 (+17%) | 4.4 / 6.1 / 9.4 (+17%) | 1185.5 / 1644.4 / 1824.9 (+14%) | 610.7 (-0%) | 99 |
| 2-vllm-http | 38.4 / 49.4 / 62.4 (+91%) | 10.8 / 11.2 / 11.5 (+136%) | 10.4 / 12.8 / 16.9 (+140%) | 2787.3 / 3846.5 / 4149.0 (+135%) | 596.0 (-2%) | 96 |
| 3-sglang-http | 38.3 / 50.7 / 66.8 (-0%) | 11.1 / 12.1 / 13.6 (+3%) | 10.3 / 13.7 / 30.9 (-1%) | 2885.1 / 3991.4 / 4363.9 (+4%) | 596.4 (+0%) | 96 |

![throughput](mixed-serve-2d373f8daee5-throughput.png)

![latency](mixed-serve-2d373f8daee5-latency.png)

## mixed-serve-over

Mode `serve`, workload `131068172f31`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 14.3 / 19.7 / 26.9 | 4.0 / 4.3 / 4.5 | 3.9 / 4.6 / 5.9 | 1062.9 / 1430.9 / 1588.8 | 804.2 | 98 |
| 1-token-tram-http | 19.8 / 25.4 / 29.0 (+38%) | 4.6 / 4.9 / 5.0 (+14%) | 4.4 / 6.0 / 8.9 (+15%) | 1198.7 / 1617.7 / 1825.6 (+13%) | 801.3 (-0%) | 98 |
| 2-vllm-http | 38.1 / 47.3 / 54.0 (+93%) | 10.7 / 10.8 / 11.0 (+131%) | 10.3 / 12.5 / 17.8 (+133%) | 2757.7 / 3780.5 / 4077.9 (+130%) | 775.7 (-3%) | 95 |
| 3-sglang-http | 38.2 / 49.1 / 61.9 (+0%) | 10.8 / 11.8 / 12.3 (+1%) | 10.0 / 12.6 / 31.8 (-3%) | 2805.5 / 3793.8 / 4381.6 (+2%) | 776.0 (+0%) | 95 |

![throughput](mixed-serve-over-131068172f31-throughput.png)

![latency](mixed-serve-over-131068172f31-latency.png)

## prefix-cold-serve

Mode `serve`, workload `61b639cc6ecb-cold`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| 0-token-tram-direct | 10.7 / 13.7 / 21.9 | 4.0 / 4.7 / 5.5 | 3.9 / 4.9 / 6.6 | 523.4 / 740.4 / 866.4 | 491.8 | 99 | 88.5 |
| 1-token-tram-http | 15.1 / 19.4 / 24.5 (+41%) | 4.4 / 4.7 / 5.0 (+8%) | 4.1 / 5.7 / 8.9 (+5%) | 560.1 / 804.6 / 881.4 (+7%) | 491.2 (-0%) | 99 | 88.5 (+0%) |
| 2-vllm-http | 34.4 / 40.9 / 49.9 (+128%) | 11.0 / 11.8 / 12.3 (+151%) | 10.7 / 13.3 / 18.2 (+161%) | 1416.3 / 2009.6 / 2223.7 (+153%) | 486.6 (-1%) | 98 | 88.5 (+0%) |
| 3-sglang-http | 31.7 / 38.8 / 44.2 (-8%) | 10.7 / 11.4 / 12.5 (-3%) | 10.0 / 12.6 / 23.9 (-7%) | 1360.6 / 1970.8 / 2156.9 (-4%) | 486.2 (-0%) | 98 | 88.5 (+0%) |

![throughput](prefix-cold-serve-61b639cc6ecb-cold-throughput.png)

![latency](prefix-cold-serve-61b639cc6ecb-cold-latency.png)

## prefix-serve

Mode `serve`, workload `61b639cc6ecb-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| 0-token-tram-direct | 10.5 / 13.0 / 15.3 | 3.8 / 4.1 / 4.3 | 3.7 / 4.4 / 5.3 | 488.5 / 693.3 / 762.3 | 491.6 | 99 | 88.8 |
| 1-token-tram-http | 14.8 / 18.9 / 24.3 (+41%) | 4.5 / 4.8 / 4.9 (+18%) | 4.2 / 5.7 / 8.8 (+15%) | 578.3 / 815.6 / 889.2 (+18%) | 491.5 (-0%) | 99 | 88.8 (+0%) |
| 2-vllm-http | 32.1 / 38.6 / 44.9 (+117%) | 10.5 / 11.1 / 11.4 (+134%) | 10.2 / 12.5 / 16.1 (+141%) | 1339.3 / 1922.2 / 2080.8 (+132%) | 486.4 (-1%) | 98 | 88.8 (+0%) |
| 3-sglang-http | 31.2 / 36.7 / 45.4 (-3%) | 10.7 / 11.3 / 11.9 (+1%) | 10.0 / 12.6 / 22.3 (-2%) | 1361.3 / 1956.6 / 2135.4 (+2%) | 486.8 (+0%) | 98 | 88.8 (+0%) |

![throughput](prefix-serve-61b639cc6ecb-warm-throughput.png)

![latency](prefix-serve-61b639cc6ecb-warm-latency.png)

## prefix-serve-over

Mode `serve`, workload `59a520fd890e-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| 0-token-tram-direct | 11.2 / 13.8 / 16.7 | 4.1 / 4.5 / 4.9 | 4.0 / 4.9 / 6.5 | 529.6 / 757.1 / 841.1 | 1454.9 | 98 | 88.8 |
| 1-token-tram-http | 15.5 / 19.9 / 25.9 (+39%) | 4.6 / 4.9 / 5.0 (+11%) | 4.4 / 5.9 / 8.8 (+10%) | 582.4 / 845.2 / 928.2 (+10%) | 1447.5 (-1%) | 97 | 88.8 (+0%) |
| 2-vllm-http | 34.1 / 40.9 / 46.1 (+120%) | 11.1 / 11.6 / 11.9 (+142%) | 10.9 / 13.3 / 18.0 (+149%) | 1414.3 / 2031.5 / 2176.8 (+143%) | 1382.1 (-5%) | 93 | 88.8 (+0%) |
| 3-sglang-http | 34.9 / 43.1 / 47.6 (+2%) | 13.2 / 14.6 / 15.0 (+19%) | 11.5 / 21.7 / 33.2 (+5%) | 1652.0 / 2427.5 / 2724.4 (+17%) | 1387.6 (+0%) | 93 | 88.8 (+0%) |

![throughput](prefix-serve-over-59a520fd890e-warm-throughput.png)

![latency](prefix-serve-over-59a520fd890e-warm-latency.png)

## prefix3k-serve

Mode `serve`, workload `375be1149413-warm`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % | prefix hit % |
|---|---|---|---|---|---|---|---|
| 0-token-tram-direct | 13.7 / 17.1 / 19.3 | 4.5 / 4.7 / 5.2 | 4.5 / 4.8 / 6.9 | 590.9 / 828.4 / 895.5 | 246.7 | 99 | 95.9 |
| 1-token-tram-http | 17.7 / 22.1 / 27.3 (+29%) | 5.0 / 5.2 / 5.2 (+11%) | 4.9 / 5.6 / 9.7 (+8%) | 656.5 / 917.2 / 990.8 (+11%) | 246.6 (-0%) | 99 | 95.9 (+0%) |
| 2-vllm-http | 33.3 / 40.8 / 46.8 (+88%) | 10.8 / 11.5 / 11.8 (+114%) | 10.6 / 12.9 / 17.4 (+116%) | 1391.1 / 2000.1 / 2175.3 (+112%) | 244.8 (-1%) | 99 | 95.9 (+0%) |
| 3-sglang-http | 31.4 / 37.5 / 44.0 (-6%) | 10.6 / 11.3 / 11.9 (-2%) | 10.1 / 12.3 / 21.1 (-5%) | 1359.2 / 1973.7 / 2128.2 (-2%) | 245.3 (+0%) | 99 | 95.9 (+0%) |

![throughput](prefix3k-serve-375be1149413-warm-throughput.png)

![latency](prefix3k-serve-375be1149413-warm-latency.png)

## shared-serve-light

Mode `serve`, workload `34596513553d`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 13.6 / 29.1 / 71.9 | 4.3 / 7.1 / 12.6 | 4.2 / 6.3 / 17.0 | 611.9 / 849.0 / 1727.0 | 46.4 | 100 |
| 1-token-tram-http | 12.6 / 18.4 / 107.4 (-7%) | 4.4 / 4.7 / 5.1 (+3%) | 4.1 / 5.7 / 8.4 (-1%) | 582.0 / 807.4 / 889.3 (-5%) | 46.4 (-0%) | 100 |
| 2-vllm-http | 26.7 / 36.9 / 187.6 (+111%) | 10.3 / 11.2 / 11.5 (+134%) | 10.0 / 12.4 / 16.8 (+142%) | 1344.5 / 1906.8 / 2114.0 (+131%) | 46.3 (-0%) | 100 |
| 3-sglang-http | 29.6 / 34.8 / 45.0 (+11%) | 10.1 / 11.0 / 12.6 (-2%) | 9.8 / 12.2 / 17.8 (-2%) | 1376.9 / 1873.5 / 2093.7 (+2%) | 46.3 (+0%) | 100 |

![throughput](shared-serve-light-34596513553d-throughput.png)

![latency](shared-serve-light-34596513553d-latency.png)

## shared-serve-main

Mode `serve`, workload `d5bd47fbfa76`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 10.2 / 13.7 / 18.9 | 3.8 / 4.1 / 4.5 | 3.7 / 4.4 / 5.5 | 497.2 / 683.0 / 747.3 | 430.4 | 99 |
| 1-token-tram-http | 14.6 / 19.6 / 31.0 (+43%) | 4.3 / 4.6 / 4.8 (+14%) | 4.0 / 5.8 / 9.0 (+10%) | 576.0 / 778.6 / 859.6 (+16%) | 429.5 (-0%) | 99 |
| 2-vllm-http | 31.5 / 40.0 / 50.4 (+115%) | 10.6 / 11.3 / 12.0 (+144%) | 10.2 / 12.7 / 17.5 (+153%) | 1401.4 / 1917.8 / 2107.9 (+143%) | 422.5 (-2%) | 97 |
| 3-sglang-http | 31.2 / 37.2 / 58.8 (-1%) | 10.7 / 12.1 / 13.8 (+1%) | 10.2 / 13.2 / 22.6 (-1%) | 1429.6 / 1985.0 / 2226.1 (+2%) | 423.2 (+0%) | 97 |

![throughput](shared-serve-main-d5bd47fbfa76-throughput.png)

![latency](shared-serve-main-d5bd47fbfa76-latency.png)

## shared-serve-stress

Mode `serve`, workload `f09765e21b7a`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 10.6 / 12.9 / 14.3 | 3.9 / 4.2 / 4.4 | 3.8 / 4.5 / 5.5 | 494.4 / 700.8 / 769.4 | 949.7 | 99 |
| 1-token-tram-http | 15.3 / 19.4 / 26.5 (+44%) | 4.6 / 4.9 / 5.4 (+20%) | 4.4 / 6.1 / 9.2 (+18%) | 597.1 / 828.1 / 926.7 (+21%) | 947.4 (-0%) | 99 |
| 2-vllm-http | 33.4 / 40.4 / 52.7 (+117%) | 10.9 / 11.6 / 12.1 (+135%) | 10.6 / 13.3 / 18.4 (+140%) | 1398.8 / 1973.1 / 2193.1 (+134%) | 926.8 (-2%) | 97 |
| 3-sglang-http | 34.2 / 42.3 / 54.2 (+2%) | 12.3 / 13.3 / 14.1 (+13%) | 11.2 / 16.2 / 31.3 (+6%) | 1551.1 / 2204.1 / 2529.1 (+11%) | 926.8 (+0%) | 97 |

![throughput](shared-serve-stress-f09765e21b7a-throughput.png)

![latency](shared-serve-stress-f09765e21b7a-latency.png)

## skew-serve

Mode `serve`, workload `ddeee928c121`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 23.7 / 38.6 / 46.7 | 3.8 / 4.2 / 4.5 | 3.7 / 4.4 / 8.9 | 489.8 / 844.4 / 963.5 | 349.6 | 99 |
| 1-token-tram-http | 29.6 / 48.1 / 57.8 (+25%) | 4.6 / 5.0 / 5.2 (+20%) | 4.3 / 6.1 / 11.6 (+16%) | 598.6 / 1011.1 / 1157.7 (+22%) | 348.6 (-0%) | 98 |
| 2-vllm-http | 50.1 / 64.5 / 74.3 (+69%) | 10.6 / 11.2 / 11.8 (+131%) | 10.2 / 12.6 / 17.2 (+141%) | 1356.7 / 2276.4 / 2581.9 (+127%) | 342.1 (-2%) | 97 |
| 3-sglang-http | 52.7 / 70.8 / 84.2 (+5%) | 11.7 / 13.0 / 15.5 (+10%) | 10.4 / 13.5 / 50.5 (+1%) | 1505.4 / 2493.5 / 2957.1 (+11%) | 342.2 (+0%) | 97 |

![throughput](skew-serve-ddeee928c121-throughput.png)

![latency](skew-serve-ddeee928c121-latency.png)

## skew-serve-over

Mode `serve`, workload `eaa6fac1fc94`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 24.8 / 40.3 / 53.5 | 4.0 / 4.5 / 5.1 | 3.8 / 4.6 / 10.1 | 534.1 / 908.4 / 1033.7 | 634.6 | 98 |
| 1-token-tram-http | 33.4 / 52.5 / 66.1 (+35%) | 4.8 / 5.3 / 5.9 (+19%) | 4.4 / 6.5 / 12.1 (+16%) | 618.7 / 1066.1 / 1243.8 (+16%) | 631.7 (-0%) | 97 |
| 2-vllm-http | 50.9 / 69.9 / 97.3 (+52%) | 11.1 / 11.9 / 12.3 (+131%) | 10.8 / 13.4 / 17.3 (+145%) | 1391.5 / 2423.2 / 2710.8 (+125%) | 606.8 (-4%) | 93 |
| 3-sglang-http | 57.2 / 81.3 / 114.6 (+12%) | 13.8 / 17.4 / 19.5 (+24%) | 11.7 / 17.0 / 66.9 (+9%) | 1746.2 / 3096.9 / 3791.1 (+25%) | 606.2 (-0%) | 93 |

![throughput](skew-serve-over-eaa6fac1fc94-throughput.png)

![latency](skew-serve-over-eaa6fac1fc94-latency.png)

## squeeze-serve

Mode `serve`, workload `841261646998`.

| run | TTFT ms | TPOT ms | ITL ms | E2E ms | out tok/s | rate kept % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 12.8 / 17.3 / 48.1 | 3.8 / 4.0 / 4.1 | 3.6 / 4.3 / 5.4 | 982.6 / 1310.3 / 1438.0 | 105.6 | 100 |
| 1-token-tram-http | 17.5 / 23.0 / 117.1 (+37%) | 4.3 / 4.6 / 4.7 (+15%) | 4.0 / 5.6 / 9.2 (+12%) | 1132.1 / 1505.9 / 1663.8 (+15%) | 105.5 (-0%) | 100 |
| 2-vllm-http | 31.3 / 41.3 / 64.2 (+79%) | 9.2 / 10.4 / 11.1 (+111%) | 8.9 / 11.1 / 15.0 (+121%) | 2434.4 / 3203.2 / 3579.2 (+115%) | 105.1 (-0%) | 99 |
| 3-sglang-http | 36.3 / 46.1 / 58.2 (+16%) | 10.0 / 10.8 / 11.4 (+10%) | 9.7 / 12.0 / 16.8 (+9%) | 2592.8 / 3553.8 / 3874.3 (+7%) | 105.0 (-0%) | 99 |

![throughput](squeeze-serve-841261646998-throughput.png)

![latency](squeeze-serve-841261646998-latency.png)

## long-throughput

Mode `throughput`, workload `731c26efe514`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| 0-token-tram-direct | 24.4 | 3125.3 | 28127.6 | 1344.4 / 2789.7 / 3120.8 | 3349.7 / 4014.0 / 4091.7 |
| 1-token-tram-http | 21.2 (-13%) | 2716.9 (-13%) | 24452.1 (-13%) | 1501.6 / 3236.9 / 3622.4 (+12%) | 3867.9 / 4604.9 / 4704.7 (+15%) |
| 2-vllm-http | 19.8 (-7%) | 2532.8 (-7%) | 22795.2 (-7%) | 1507.8 / 3161.1 / 3520.2 (+0%) | 3774.7 / 4823.3 / 5042.6 (-2%) |
| 3-sglang-http | 18.9 (-4%) | 2418.9 (-4%) | 21770.1 (-4%) | 1143.2 / 3763.7 / 3954.0 (-24%) | 3209.5 / 5290.2 / 5291.5 (-15%) |

![throughput](long-throughput-731c26efe514-throughput.png)

## longctx-throughput

Mode `throughput`, workload `2e7e7c7ff792`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| 0-token-tram-direct | 7.5 | 954.5 | 23861.4 | 3515.2 / 6780.7 / - | 6150.4 / 8390.9 / - |
| 1-token-tram-http | 6.7 (-10%) | 857.0 (-10%) | 21426.0 (-10%) | 3937.3 / 7554.7 / - (+12%) | 6849.7 / 9346.1 / - (+11%) |
| 2-vllm-http | 7.1 (+7%) | 914.7 (+7%) | 22868.3 (+7%) | 3597.2 / 6743.5 / - (-9%) | 6138.0 / 8534.3 / - (-10%) |
| 3-sglang-http | 6.6 (-7%) | 847.5 (-7%) | 21187.7 (-7%) | 4186.1 / 7776.9 / - (+16%) | 6891.1 / 9664.1 / - (+12%) |

![throughput](longctx-throughput-2e7e7c7ff792-throughput.png)

## mixed-throughput

Mode `throughput`, workload `96b7e7cc871c`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| 0-token-tram-direct | 23.9 | 6136.3 | 18509.7 | 1358.8 / 5020.3 / 5507.0 | 5881.7 / 7954.0 / 8335.2 |
| 1-token-tram-http | 21.6 (-10%) | 5546.7 (-10%) | 16731.2 (-10%) | 1576.7 / 5602.3 / 6136.8 (+16%) | 6527.9 / 8801.8 / 9225.1 (+11%) |
| 2-vllm-http | 18.8 (-13%) | 4833.7 (-13%) | 14580.5 (-13%) | 1645.2 / 5737.2 / 6258.8 (+4%) | 6735.1 / 9565.6 / 10537.8 (+3%) |
| 3-sglang-http | 17.3 (-8%) | 4447.3 (-8%) | 13414.8 (-8%) | 3042.6 / 6635.7 / 7252.8 (+85%) | 7171.8 / 10464.5 / 11476.8 (+6%) |

![throughput](mixed-throughput-96b7e7cc871c-throughput.png)

## prefix-throughput

Mode `throughput`, workload `cf76a3411289-warm`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms | prefix hit % |
|---|---|---|---|---|---|---|
| 0-token-tram-direct | 62.6 | 8046.9 | 80279.5 | 404.0 / 981.6 / 1169.0 | 2487.3 / 3045.0 / 3142.6 | 88.7 |
| 1-token-tram-http | 63.2 (+1%) | 8127.6 (+1%) | 81084.8 (+1%) | 448.2 / 988.7 / 1158.5 (+11%) | 2494.5 / 3013.1 / 3112.2 (+0%) | 88.7 (+0%) |
| 2-vllm-http | 52.8 (-16%) | 6796.1 (-16%) | 67800.7 (-16%) | 563.7 / 1081.7 / 1244.9 (+26%) | 2639.7 / 3400.1 / 3654.4 (+6%) | 88.7 (+0%) |
| 3-sglang-http | 54.0 (+2%) | 6942.1 (+2%) | 69257.8 (+2%) | 466.8 / 784.0 / 858.7 (-17%) | 2934.4 / 3605.3 / 3704.6 (+11%) | 88.7 (+0%) |

![throughput](prefix-throughput-cf76a3411289-warm-throughput.png)

## shared-throughput

Mode `throughput`, workload `b0ea9823f4c0`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| 0-token-tram-direct | 66.8 | 8536.0 | 25587.8 | 299.0 / 645.2 / 745.5 | 1467.4 / 1768.5 / 1886.9 |
| 1-token-tram-http | 57.7 (-14%) | 7372.4 (-14%) | 22099.7 (-14%) | 375.8 / 763.3 / 883.6 (+26%) | 1687.7 / 2020.6 / 2171.2 (+15%) |
| 2-vllm-http | 40.9 (-29%) | 5235.9 (-29%) | 15695.3 (-29%) | 501.3 / 890.3 / 1002.8 (+33%) | 2090.2 / 2708.0 / 3044.3 (+24%) |
| 3-sglang-http | 40.5 (-1%) | 5181.5 (-1%) | 15532.0 (-1%) | 472.6 / 766.0 / 870.7 (-6%) | 2409.6 / 3053.4 / 3155.9 (+15%) |

![throughput](shared-throughput-b0ea9823f4c0-throughput.png)

## skew-throughput

Mode `throughput`, workload `9d4ff6dfb28b`.

| run | req/s | out tok/s | total tok/s | TTFT ms | E2E ms |
|---|---|---|---|---|---|
| 0-token-tram-direct | 20.7 | 2539.2 | 23771.6 | 3340.9 / 7071.8 / 7943.6 | 5877.4 / 8954.7 / 9528.9 |
| 1-token-tram-http | 21.1 (+2%) | 2583.0 (+2%) | 24181.4 (+2%) | 3722.8 / 7044.8 / 7842.0 (+11%) | 5958.0 / 8776.1 / 9348.9 (+1%) |
| 2-vllm-http | 19.3 (-8%) | 2368.1 (-8%) | 22169.4 (-8%) | 3669.3 / 6845.3 / 7595.5 (-1%) | 5809.3 / 8752.1 / 10026.7 (-2%) |
| 3-sglang-http | 12.1 (-37%) | 1487.0 (-37%) | 13920.8 (-37%) | 6321.5 / 11512.5 / 12850.5 (+72%) | 10289.0 / 14564.1 / 15926.0 (+77%) |

![throughput](skew-throughput-9d4ff6dfb28b-throughput.png)
