# Quantization Quality & Memory Sizing (`GSQ-RCO-EXL3`)

This document summarises the measured divergence, perplexity, tool-calling reliability, and AMD Ryzen AI unified memory sizing of the three `abliter8-ai` mixed-width `GSQ-RCO-EXL3` (`mul1` trellis) checkpoints packaged in `models.lock.json` for `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

## 1. Method: GSQ-RCO Sensitivity + Cross-Domain Routing -> Mixed-Width EXL3 (`mul1`)

Unlike uniform EXL3 builds (which assign a single bitwidth across all `512` routed experts in an MoE block) or stacked-tensor GGUFs (which assign one quant type across an entire `512`-expert layer slab), our `GSQ-RCO-EXL3` recipes allocate precision across **each of the `14,336` individual `(w1, w2)` routed expert pairs** plus `240` dense/shared trunk projections:

1. **Cross-domain routing blend (`50/50`):** Blends `39.8M` multi-turn agent/tool expert selections with `55.1M` self-sampled 19-language, STEM, coding, and reasoning expert selections (`196,608` unquantized `hf-base` tokens) so mid-network semantic specialists are never starved.
2. **Dense & shared trunk (`5.0–7.0 bpw` on `3.16`/`3.02 bpw`, `3.0–6.0 bpw` on `2.18 bpw`):** Keeps `model.embed_tokens.weight` in lossless `BF16`, `lm_head.weight` at `6.0 bpw` (`8.0 bpw` on `3.02 bpw`), and all `32` Gated Delta-Product (`GDP`) control/norm weights and `8` Sparse MQA (`DSA`) top-2,048 indexer projections in lossless `BF16`/`FP32`.
3. **Embedded `s125` BF16 MTP drafter + `6.0 bpw` Pixtral vision:** Every checkpoint ships both the calibrated `s125` `BF16` MTP trunk overlay (`model.safetensors.index.json`, default) and the pure-EXL3 MTP index (`model.safetensors.index.quant_mtp.json`, selectable via `--mtp-overlay quant`), plus the `30`-layer `6.0 bpw` EXL3 Pixtral vision encoder (`0.37 GiB`, uploaded lazily on first image request).

| Locked Model ID | Overall `bpw` | `lm_head` `bpw` | Stored Expert `bpw` | Active Read-Weighted Expert `bpw` | Routed Expert Allocation (`14,336` pairs) | Active Expert Reads at Higher Precision |
|---|---:|---:|---:|---:|---|---|
| `nemochonk-exl3-3.16bpw` | `3.1558` | `6.0` | `3.0600` | **`3.4677`** | `4.0`: 20% · `3.5`: 18% · `3.0`: 16% · `2.5`: 46% · **`<2.5`: 0%** | **`67.20%` of active reads at `3.5–4.0 bpw`**, hard `2.5 bpw` floor |
| `nemochonk-exl3-3.02bpw` | `3.0207` | `8.0` | `2.9200` | **`3.4262`** | `4.0`: 20% · `3.5`: 18% · `3.0`: 16% · `2.5`: 18% · `2.0`: 28% | **`67.20%` of active reads at `3.5–4.0 bpw`** |
| `nemochonk-exl3-2.18bpw` | `2.1833` | `6.0` | `2.0900` | **`2.2587`** | `3.0`: 4% · `2.5`: 10% · `2.0`: 86% · **`<2.0`: 0%** | **`36.44%` of active reads at `2.5–3.0 bpw`**, hard `2.0 bpw` floor |

## 2. Exact Logit KLD & Perplexity vs Unquantized `hf-base` (`qbench.py`)

Evaluated against unquantized `hf-base` (`MXFP4/BF16` reference) across two disjoint evaluation sets:
- **Held-Out In-Domain & Tool Calls:** Disjoint multi-turn conversations (`EN`/`ZH`/`FR`) with `30%` structured Mistral V15 tool calls.
- **Out-of-Domain (`WikiText-2`):** `Salesforce/wikitext` (`wikitext-2-raw-v1`, `20 x 2,048 = 40,960` tokens).

### 2.1 Paired `3.16 bpw` / `3.02 bpw` vs Uniform `turboderp sc_3.12bpw`

| Suite & Checkpoint | Layer / Head `bpw` | Text Weight GiB | Perplexity | Median KLD | Mean KLD | P90 KLD | P99 KLD | `[0.95, 1.00)` High-Conf Mean KLD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **In-Domain** · `hf-base` (`MXFP4/BF16`) | `16.0` / `16.0` | `175.81` | `1.5674` | — | — | — | — | — |
| **In-Domain** · `BF16` rounding floor | `16.0` / `16.0` | `175.81` | `1.5678` | `0.00019` | `0.00141` | `0.00335` | `0.01729` | `0.000083` |
| **In-Domain** · **`nemochonk-exl3-3.16bpw`** | **`3.189` / `6.0`** | **`35.31`** | `1.6023` | **`0.00421` (`-20.6%`)** | **`0.02445`** | **`0.06360` (`-4.4%`)** | `0.26261` | `0.002192` |
| **In-Domain** · `turboderp sc_3.12bpw` | `3.154` / `4.0` | `34.74` | **`1.6008`** | `0.00531` | `0.02433` | `0.06652` | **`0.22776`** | **`0.001719`** |
| **In-Domain** · `nemochonk-exl3-3.02bpw` | `3.055` / `8.0` | `34.03` | `1.6142` | `0.00519` | `0.03205` | `0.08072` | `0.37623` | `0.002896` |
| **WikiText-2** · `hf-base` (`MXFP4/BF16`) | `16.0` / `16.0` | `175.81` | `6.5658` | — | — | — | — | — |
| **WikiText-2** · `BF16` rounding floor | `16.0` / `16.0` | `175.81` | `6.5680` | `0.00026` | `0.00090` | `0.00187` | `0.01043` | `0.000068` |
| **WikiText-2** · **`nemochonk-exl3-3.16bpw`** | **`3.189` / `6.0`** | **`35.31`** | **`6.7038`** | **`0.01042` (`-22.1%`)** | `0.02747` | `0.05771` | `0.30302` | **`0.002595` (`-3.9%`)** |
| **WikiText-2** · `turboderp sc_3.12bpw` | `3.154` / `4.0` | `34.74` | `6.7057` | `0.01338` | **`0.02529`** | **`0.05556`** | **`0.20564`** | `0.002700` |
| **WikiText-2** · `nemochonk-exl3-3.02bpw` | `3.055` / `8.0` | `34.03` | `6.7416` | `0.01272` | `0.03710` | `0.07699` | `0.43987` | `0.005485` |

### 2.2 Paired `2.18 bpw` (32 GB Ryzen AI Target) vs Uniform `turboderp sc_2.12bpw`

| Checkpoint | Layer / Head `bpw` | Text Weight GiB | In-Domain PPL | In-Domain Median KLD | In-Domain Mean / P90 KLD | WikiText-2 PPL | WikiText-2 Median KLD | WikiText-2 Mean / P90 KLD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nemochonk-exl3-2.18bpw`** | **`2.218` / `6.0`** | **`24.72`** | **`1.6940`** | **`0.01827` (`-28.3%`)** | **`0.09030` (`-18.2%`) / `0.24183`** | **`7.1561`** | **`0.04047` (`-33.1%`)** | **`0.09320` (`-19.9%`) / `0.20564`** |
| `turboderp sc_2.12bpw` | `2.155` / `3.0` | `23.76` | `1.7287` | `0.02548` | `0.11041` / `0.29824` | `7.3433` | `0.06047` | `0.11637` / `0.25824` |

### 2.3 Comparison Against Mixed-Quant GGUF & Functional / Coding Benchmarks

- **Per-expert EXL3 vs layer-wide GGUF (`40,960`-token WikiText-2 Mean KLD):** `nemochonk-exl3-3.16bpw` (`0.02747` Mean KLD) achieves **`-37.8%` lower divergence** than equal-size `Xylolabs GSQ-RCO-IQ2_M` GGUF (`3.11 bpw`, `0.04420`) and **`-9.3%` lower divergence** than larger `3.41 bpw` `GSQ-RCO-IQ3_XXS` GGUF (`0.03029`), because EXL3 assigns bitrates per individual routed expert rather than across `512`-expert stacked GGUF tensors.
- **Tool Calling (`15` multi-turn scenarios at `temperature = 1.0, min_p = 0.005`) & Unit-Tested Python Coding (`pass@1`):**
  - `nemochonk-exl3-3.16bpw` + `s125` MTP: **`15 / 15` (`100%`)** functional tool-calling · **`8 / 10` (`80%`)** Python coding (`turboderp sc_3.12bpw`: `15 / 15`, `7 / 10`).
  - `nemochonk-exl3-2.18bpw` + `s125` MTP: **`15 / 15` (`100%`)** functional tool-calling · **`7 / 10` (`70%`)** Python coding (`turboderp sc_2.12bpw`: `15 / 15`, `6 / 10`).

## 3. AMD Ryzen AI Memory Sizing & Honest Trade-Offs

| Host Unified Memory | Recommended Model | Flags & Cache Mode | Resident GPU Footprint | Trade-Off & Guidance |
|---|---|---|---|---|
| **32 GB** Ryzen AI (32 GB Strix Halo / Strix Point) | `nemochonk-exl3-2.18bpw` | `--context 8192 --sessions 1` (`--dense-prefill-cache auto` disables Q8 prefill cache automatically) | **`~26.5 GiB`** (`0` swap, verified inside hard `30 GiB` cgroup) | Fits a `95B` (`7B` active) MoE model 100% in RAM without SSD expert streaming. Keep `--sessions 1` and `--context 8192..16384`; loading an image uploads the `0.37 GiB` Pixtral encoder on first use. |
| **64 GB** Ryzen AI (Strix Halo) | `nemochonk-exl3-3.16bpw` *(quality)* or `2.18bpw` *(long context)* | Default (`--speculative mtp`, adaptive Q8 dense prefill cache `on`) | **`~49.2 GiB`** (`3.16 bpw` at `32K` ctx + Q8 cache) or **`~39.7 GiB`** (`--dense-prefill-cache off`) | Delivers top-tier `3.16 bpw` quality, Pixtral vision, and `s125` MTP 100% in unified memory (stock `UD-Q4_K_XL` GGUF requires `~54 GiB` weights before KV cache). Pass `--dense-prefill-cache off` if you want `~9.5 GiB` extra headroom for `64K–128K` context. |
| **96–128 GB** Ryzen AI Max+ 395 (`gfx1151`) | `nemochonk-exl3-3.16bpw` | Default (`--speculative mtp`, `--context 32768..262144`) | **`~49.2 GiB`** (`32K` ctx, `1` session, Q8 prefill cache + `4 GiB` continuation cache) | Leaves `70+ GiB` free for `256K` context windows, `C=4..8` multi-user sessions, or co-resident models while reading `~35%` fewer weight bytes per decoded token than `Q4_K_XL`. |

### Known Trade-Offs
- **Extreme `1%` rare-token tail (`P99` KLD):** Even with `3.16 bpw`'s hard `2.5 bpw` cold-expert floor, tokens that route overwhelmingly into the coldest `46%` (`2.5 bpw`) specialists exhibit higher `P99` KLD than uniform `3.0 bpw` experts (`0.2626` vs `0.2278` in-domain; `0.3030` vs `0.2056` WikiText-2), in exchange for `-20.6%` to `-22.1%` lower median KLD on common/warm paths and `+11%` to `+16%` higher speculative code/thinking throughput.
- **Cold load repacking:** At load time, `Pack` repacks safetensors `mul1` tiles into `gfx1151` wave32 `Exl3FrontTile` layout through a `256 MiB` pinned staging buffer and releases host page cache (`POSIX_MADV_DONTNEED`), so cold NVMe loads take `28.29–31.82 s` (`~3.61 s` warm).
- **Hardware coverage:** Compiled and tested on `gfx1151` (Strix Halo, Radeon 8060S). `gfx1150` (Strix Point) is included in `--offload-arch=gfx1150;gfx1151` and shares RDNA 3.5 wave32 WMMA ISA, but has not been benchmarked directly on physical `gfx1150` silicon.
