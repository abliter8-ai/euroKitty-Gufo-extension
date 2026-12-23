# NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 — Strix Halo (`gfx1151`) Benchmarks

> Part of the **[`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty)** multi-platform NemoChonk Nano 95B-A7B installer and runtime suite.

Measured end-to-end over HTTP with Gufo's `model-bench.py` harness on AMD Ryzen AI Max+ 395 (`Radeon 8060S`, `gfx1151`, 40 CUs, LPDDR5X unified memory) running stock `gufo 0.44.0` (`6162ae2`) with the `nemochonk_exl3` extension module.

## Single User — Autoregressive (`pp2048 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:single-ar-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1404.21 | N/A | N/A | 33.74 | N/A | N/A |
| 4,096 | 1319.01 | N/A | N/A | 33.24 | N/A | N/A |
| 16,384 | 1292.88 | N/A | N/A | 33.15 | N/A | N/A |
| 32,768 | 1266.94 | N/A | N/A | 32.61 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:single-ar-exl3-302 -->
TODO
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:single-ar-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1420.96 | N/A | N/A | 37.34 | N/A | N/A |
| 4,096 | 1359.85 | N/A | N/A | 37.24 | N/A | N/A |
| 16,384 | 1309.32 | N/A | N/A | 36.65 | N/A | N/A |
| 32,768 | 1290.05 | N/A | N/A | 36.70 | N/A | N/A |
<!-- /bench -->

## Single User — `s125` MTP Speculative Decoding (`pp2048 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:single-drafter-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1396.61 | 46.82 | N/A | N/A |
| 4,096 | 1312.63 | 46.35 | N/A | N/A |
| 16,384 | 1269.45 | 42.32 | N/A | N/A |
| 32,768 | 1272.70 | 43.21 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:single-drafter-exl3-302 -->
TODO
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:single-drafter-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1415.95 | 47.00 | N/A | N/A |
| 4,096 | 1338.34 | 49.01 | N/A | N/A |
| 16,384 | 1225.97 | 47.70 | N/A | N/A |
| 32,768 | 1277.94 | 49.01 | N/A | N/A |
<!-- /bench -->

## Multiple Users — Autoregressive (`C=1..8`, `pp1024 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:multi-ar-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 33.97 | N/A | N/A |
| 2 | 67.86 | N/A | N/A |
| 4 | 136.11 | N/A | N/A |
| 8 | 273.32 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:multi-ar-exl3-302 -->
TODO
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:multi-ar-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 38.11 | N/A | N/A |
| 2 | 76.23 | N/A | N/A |
| 4 | 152.46 | N/A | N/A |
| 8 | 300.08 | N/A | N/A |
<!-- /bench -->

## Multiple Users — `s125` MTP Speculative Decoding (`C=1..8`, `pp1024 + tg128`)

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:multi-drafter-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 47.91 | N/A | N/A |
| 2 | 96.67 | N/A | N/A |
| 4 | 194.41 | N/A | N/A |
| 8 | 385.30 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:multi-drafter-exl3-302 -->
TODO
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:multi-drafter-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 57.53 | N/A | N/A |
| 2 | 115.05 | N/A | N/A |
| 4 | 226.20 | N/A | N/A |
| 8 | 458.37 | N/A | N/A |
<!-- /bench -->

## Cold-Cache Loading Time

<!-- bench:loading -->
| NemoChonk Nano 95B-A7B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| GSQ-RCO-EXL3 3.16 bpw | 31.82 | N/A | N/A |
| GSQ-RCO-EXL3 2.18 bpw | 28.29 | N/A | N/A |
<!-- /bench -->

## Unified Memory Occupation

### GSQ-RCO-EXL3 3.16 bpw

<!-- bench:memory-exl3-316 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 3.16 bpw AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 49.20 | N/A | N/A |
<!-- /bench -->

### GSQ-RCO-EXL3 3.02 bpw

<!-- bench:memory-exl3-302 -->
TODO
<!-- /bench -->

### GSQ-RCO-EXL3 2.18 bpw

<!-- bench:memory-exl3-218 -->
| NemoChonk Nano 95B-A7B GSQ-RCO-EXL3 2.18 bpw AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 38.20 | N/A | N/A |
<!-- /bench -->
