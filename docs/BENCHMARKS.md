# NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 — Strix Halo (`gfx1151`) Benchmarks

> Part of the **[`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty)** multi-platform NemoChonk Nano 95B-A7B installer and runtime suite.

Measured end-to-end over HTTP with Gufo's `model-bench.py` harness on AMD Ryzen AI Max+ 395 (`Radeon 8060S`, `gfx1151`, 40 CUs, LPDDR5X unified memory) running stock `gufo 0.44.0` (`6162ae2`) with the `nemochonk_exl3` extension module.

## Single User — Autoregressive (`pp2048 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:single-ar-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1465.72 | N/A | N/A | 34.04 | N/A | N/A |
| 4,096 | 1384.35 | N/A | N/A | 33.94 | N/A | N/A |
| 16,384 | 1354.41 | N/A | N/A | 33.75 | N/A | N/A |
| 32,768 | 1324.15 | N/A | N/A | 33.47 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:single-ar-exl3-302 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.02 bpw AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1462.96 | N/A | N/A | 33.14 | N/A | N/A |
| 4,096 | 1382.78 | N/A | N/A | 33.05 | N/A | N/A |
| 16,384 | 1351.33 | N/A | N/A | 32.99 | N/A | N/A |
| 32,768 | 1323.15 | N/A | N/A | 32.64 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:single-ar-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1481.12 | N/A | N/A | 37.63 | N/A | N/A |
| 4,096 | 1399.60 | N/A | N/A | 37.46 | N/A | N/A |
| 16,384 | 1367.77 | N/A | N/A | 37.32 | N/A | N/A |
| 32,768 | 1336.16 | N/A | N/A | 36.94 | N/A | N/A |
<!-- /bench -->

## Single User — `s125` MTP Speculative Decoding (`pp2048 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:single-drafter-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1416.78 | 46.46 | N/A | N/A |
| 4,096 | 1350.09 | 45.69 | N/A | N/A |
| 16,384 | 1318.00 | 44.00 | N/A | N/A |
| 32,768 | 1284.32 | 43.56 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:single-drafter-exl3-302 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.02 bpw MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1408.97 | 44.94 | N/A | N/A |
| 4,096 | 1332.86 | 47.44 | N/A | N/A |
| 16,384 | 1325.17 | 48.19 | N/A | N/A |
| 32,768 | 1277.27 | 40.99 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:single-drafter-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1431.28 | 49.58 | N/A | N/A |
| 4,096 | 1354.12 | 51.00 | N/A | N/A |
| 16,384 | 1324.88 | 48.24 | N/A | N/A |
| 32,768 | 1297.68 | 49.32 | N/A | N/A |
<!-- /bench -->

## Multiple Users — Autoregressive (`C=1..8`, `pp1024 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:multi-ar-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 34.58 | N/A | N/A |
| 2 | 69.18 | N/A | N/A |
| 4 | 138.33 | N/A | N/A |
| 8 | 276.55 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:multi-ar-exl3-302 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.02 bpw AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 33.80 | N/A | N/A |
| 2 | 67.61 | N/A | N/A |
| 4 | 135.24 | N/A | N/A |
| 8 | 270.36 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:multi-ar-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 38.29 | N/A | N/A |
| 2 | 76.59 | N/A | N/A |
| 4 | 153.16 | N/A | N/A |
| 8 | 306.09 | N/A | N/A |
<!-- /bench -->

## Multiple Users — `s125` MTP Speculative Decoding (`C=1..8`, `pp1024 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:multi-drafter-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 47.43 | N/A | N/A |
| 2 | 94.92 | N/A | N/A |
| 4 | 189.89 | N/A | N/A |
| 8 | 380.04 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:multi-drafter-exl3-302 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.02 bpw MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 53.21 | N/A | N/A |
| 2 | 106.27 | N/A | N/A |
| 4 | 212.70 | N/A | N/A |
| 8 | 425.23 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:multi-drafter-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 50.65 | N/A | N/A |
| 2 | 101.42 | N/A | N/A |
| 4 | 202.62 | N/A | N/A |
| 8 | 405.35 | N/A | N/A |
<!-- /bench -->

## Cold-Cache Loading Time

<!-- bench:loading -->
| NemoChonk Nano 95B-A7B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| GSQ-RCO-EXL3 3.16 bpw | 24.44 | N/A | N/A |
| GSQ-RCO-EXL3 3.02 bpw | 29.48 | N/A | N/A |
| GSQ-RCO-EXL3 2.18 bpw | 25.41 | N/A | N/A |
<!-- /bench -->

## Unified Memory Occupation

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:memory-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 47.49 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:memory-exl3-302 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.02 bpw AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 46.22 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:memory-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 36.87 | N/A | N/A |
<!-- /bench -->
