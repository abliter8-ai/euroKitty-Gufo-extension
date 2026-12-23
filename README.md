<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# euroKitty-Gufo-extension (`nemochonk_exl3`)

**Native mixed-width `GSQ-RCO-EXL3` (`1.5–8.0 bpw`) inference, `s125` MTP speculative decoding, Pixtral vision, and rank-3 PEFT LoRA support for NemoChonk Nano 95B-A7B on AMD Ryzen AI (`gfx1151` &amp; `gfx1150`) inside stock Gufo.**

<sub>Out-of-tree Gufo extension (`api_version >= 0.3.120, < 0.3.123`) · part of the <a href="https://github.com/abliter8-ai/euroKitty"><b>euroKitty</b></a> multi-platform NemoChonk Nano 95B-A7B suite · coexists cleanly alongside built-in `gguf:nemochonk` with zero binary patches.</sub>

<br/>

[![euroKitty](https://img.shields.io/badge/euroKitty-main_repo-FF093A?style=for-the-badge&labelColor=0D0D0D)](https://github.com/abliter8-ai/euroKitty)
![ROCm HIP](https://img.shields.io/badge/ROCm_HIP-gfx1151_·_gfx1150-FF093A?style=for-the-badge&logo=amd&logoColor=white)
![Gufo SDK](https://img.shields.io/badge/Gufo_SDK-0.3.120--0.3.122-FF093A?style=for-the-badge&labelColor=0D0D0D)
![MTP Decode](https://img.shields.io/badge/MTP_decode-47--53_tok%2Fs-FF093A?style=for-the-badge&labelColor=0D0D0D)
![32GB Gate](https://img.shields.io/badge/32_GB_UMA-26.5_GiB_resident-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Vision](https://img.shields.io/badge/Pixtral_vision-6_bpw_built--in-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Licence](https://img.shields.io/badge/Licence-MIT_·_Apache--2.0-FF093A?style=for-the-badge)

</div>

---

<div align="center">
<a href="#overview">Overview</a> ·
<a href="#what-it-does">What it does</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#where-it-works">Where it works</a> ·
<a href="#how-to-start">How to start</a> ·
<a href="#why-it-works">Why it works</a> ·
<a href="#contributing">Contributing</a> ·
<a href="#licence">Licence</a> ·
<a href="#acknowledgements">Acknowledgements</a>
</div>

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

`nemochonk_exl3` is an installable C++23 / HIP extension for [Gufo](https://github.com/gufo-org/gufo) that executes mixed-width ExLlamaV3 (`mul1` trellis) safetensors checkpoints of `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly on AMD RDNA 3.5 unified memory (`gfx1151` Strix Halo and `gfx1150` Strix Point). It removes the `~54 GiB` GGUF memory floor of stock `UD-Q4_K_XL` deployments — letting **32–64 GB** Ryzen AI mini-PCs and laptops (including unconfigured `28.7 GiB` stock Linux GTT pools) run the `95B` (`7B` active) hybrid architecture 100% RAM-resident at `2.18 bpw`, and **64–128 GB** Strix Halo systems run `3.16 bpw` with embedded `s125` `BF16` Multi-Token Prediction (`MTP`) and `6 bpw` Pixtral vision without SSD expert streaming.

Because Gufo's built-in `nemochonk_nano` module registers only `gguf:nemochonk`, `nemochonk_exl3` claims `safetensors:nemochonk` and `safetensors:NemoChonkForConditionalGeneration` with zero provider-key overlap. Install it into stock `gufo 0.44.0+` with one command.

> [!TIP]
> **Part of [`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty):** Want automatic GPU/UMA detection, one-command setup across AMD (`Gufo`, `faf`, `Crucible`) and NVIDIA (`Basalt`, `Strata`, `TensorFold`, `Hyperflare`, `llama.cpp`), or instant `omp` / Open WebUI wiring? Use the main **[euroKitty installer &amp; configurator](https://github.com/abliter8-ai/euroKitty)**. For measured Gufo HTTP throughput, load times, and KLD / perplexity comparisons, see **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** and **[docs/QUALITY.md](docs/QUALITY.md)**.

<a name="what-it-does"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

<table>
<tr>
<td align="center" width="72"><img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="40" alt=""/></td>
<td width="220"><b>Half-bit &amp; mixed-expert HIP</b><br/><sub><code>k2 ∈ {3..16}</code> · <code>0</code> VGPR spills</sub></td>
<td>Wave32 RDNA 3.5 <code>mul1</code> trellis kernels supporting <code>1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0 bpw</code> linears and per-expert mixed-bitrate 2-projection <code>clamped_relu2</code> Latent MoE (<code>14,336</code> individual expert pairs) with zero <code>hipBLAS</code> runtime dependency.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/reasoning.png" width="40" alt=""/></td>
<td><b>Zero-sidecar <code>s125</code> MTP</b><br/><sub><code>--speculative mtp</code></sub></td>
<td>Runs the calibrated <code>s125</code> <code>BF16</code> MTP overlay embedded directly inside each checkpoint (or pure-EXL3 MTP via <code>--mtp-overlay quant</code>), sharing <code>embed_tokens</code> and compressed <code>lm_head</code> with bit-exact greedy parity against autoregressive decode.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/image-gen-vision.png" width="40" alt=""/></td>
<td><b>Built-in <code>6 bpw</code> Pixtral vision</b><br/><sub>Zero <code>--mmproj</code> required</sub></td>
<td>Automatically binds the checkpoint's embedded 30-layer <code>6 bpw</code> EXL3 Pixtral vision encoder (lazy GPU upload on first image request, <code>0.37 GiB</code>), with optional <code>--mmproj</code> GGUF fallback for third-party EXL3 checkpoints.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/memory.png" width="40" alt=""/></td>
<td><b>32 / 64 / 128 GB UMA tiers</b><br/><sub>Adaptive Q8 prefill &amp; continuation cache</sub></td>
<td>Cgroup-aware memory sizing automatically enables <code>Q8_0</code> WMMA dense prefill caching and <code>component-cache-v1</code> RAM continuation snapshots on <code>64–128 GB</code> hosts while shedding optional caches to fit cleanly inside a zero-swap <code>30 GiB</code> container on <code>32 GB</code> systems.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/wrench.png" width="40" alt=""/></td>
<td><b>Rank-3 PEFT LoRA &amp; V15 tools</b><br/><sub><code>--lora</code> · Tekken V15 dialect</sub></td>
<td>Supports Mistral V15 chat templates, <code>[THINK]...[/THINK]</code> reasoning budgets, buffered and SSE streaming tool calls, and hot-attachable <code>2.3 MB</code> rank-3 PEFT abliteration LoRAs (<code>72</code> linear sites across GDP, MQA, shared MLP, and routed up-projections).</td>
</tr>
</table>

<a name="how-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/howitworks-function.png" alt="How it works" height="58">

At load time, `Pack` memory-maps the safetensors directory, validates `quantization_config` (`quant_method: "exl3"`, `codebook: "mul1"`), packs small weight tensors into `256`-byte-aligned `64 MiB` device slabs (eliminating `~2 GiB` of ROCr/KFD BO fragmentation on `28.7 GiB` APU GTT pools), repacks trellis tiles into coalesced wave32 `Exl3FrontTile` slabs via a `64 MiB` pinned staging buffer, and drops host page cache (`POSIX_MADV_DONTNEED`) so unified memory is never double-counted.

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FF093A','primaryTextColor':'#ffffff','primaryBorderColor':'#7a0620','lineColor':'#FF093A','secondaryColor':'#1b1b1b','secondaryTextColor':'#ffffff','tertiaryColor':'#1b1b1b','tertiaryTextColor':'#ffffff','clusterBkg':'#0d0d0d','clusterBorder':'#FF093A','fontFamily':'monospace'}}}%%
flowchart LR
    A(["OpenAI HTTP / CLI"]) --> B["Tekken V15 + 2D Pixtral Grid"]
    B --> C["6 bpw EXL3 Pixtral Encoder"]
    B & C --> D["40-Block Hybrid Trunk (32 GDP + 8 Sparse DSA MQA)"]
    D --> E["Mixed-Width EXL3 Latent MoE (k2 = 4..8)"]
    E --> F["Embedded s125 BF16 MTP Verifier"]
    F --> G(["Streamed Tokens & Tool Calls"])
```

Each decode or verification pass runs NemoChonk's 3-stream Wide Residual hyper-connections, 32 Gated Delta-Product (`GDP`) recurrent blocks, 8 Sparse MQA blocks with top-2,048 Lightning Indexer (`DSA`) key selection, and 28 Latent MoE blocks (`768 -> 4096 -> 768`, top-10 of 512 routed experts per token) where each expert dispatches its own `{word_offset, k2, front}` descriptor through signed 128-point DPP/permlane Walsh-Hadamard transforms (`Wht128Signed`).

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

| Platform & Hardware | Unified Memory | Recommended Model | Status |
|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18" alt=""> Linux · AMD Ryzen AI Max+ 395 (`Radeon 8060S`, `gfx1151`) | `96–128 GB` | `nemochonk-exl3-3.16bpw` | ![tested](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18" alt=""> Linux · AMD Strix Halo (`gfx1151`, 64 GB UMA) | `64 GB` | `nemochonk-exl3-3.16bpw` or `2.18bpw` | ![tested](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18" alt=""> Linux · 32 GB container cap on `gfx1151` (`MemoryMax=30G`, `SwapMax=0`) | `32 GB` | `nemochonk-exl3-2.18bpw` (`--context 8192`) | ![tested](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18" alt=""> Linux · AMD Ryzen AI 9 HX 370 Strix Point mini-PC (`Radeon 890M`, `gfx1150`) | `32–64 GB` (`28.7 GiB` stock GTT) | `nemochonk-exl3-2.18bpw` (`--context 4096..8192`) | ![tested](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/linux.svg" width="18" alt=""> Linux · CPU-only Gufo host (`gufo_nemochonk_exl3` probe &amp; manifest) | Any | Metadata probe &amp; CLI catalog only | ![tested](https://img.shields.io/badge/tested-FF093A?style=flat-square) |

### Locked Model Catalog (`models.lock.json`)

| Locked Model ID | Hugging Face Checkpoint | Avg `bpw` | Disk Size | Resident UMA (`32K` ctx + Q8 cache) | Target Tier |
|---|---|---:|---:|---:|---|
| `nemochonk-exl3-3.16bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) | `3.16` | `42.3 GB` | `47.5 GiB` (`39.7 GiB` Q8 cache off) | **64–128 GB** quality flagship (`>=2.5 bpw` expert floor) |
| `nemochonk-exl3-3.02bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) | `3.02` | `40.9 GB` | `46.2 GiB` (`~38.4 GiB` Q8 cache off) | **64–128 GB** compact `8 bpw` head variant |
| `nemochonk-exl3-2.18bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) | `2.18` | `30.5 GB` | `36.9 GiB` (**`26.5 GiB`** in `32 GB` mode) | **32 GB** RAM-resident &amp; **64 GB** deep-context tier |

<a name="how-to-start"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

### Prerequisites
- Linux x86_64 with AMD ROCm / `/dev/kfd` + `/dev/dri` access (`gfx1151` Strix Halo and `gfx1150` Strix Point both tested on physical silicon).
- Stock [Gufo](https://github.com/gufo-org/gufo) `0.44.0` or newer with extension SDK (`ghcr.io/gufo-org/toolboxes/gufo-runtime:0.44.0` includes the SDK and ROCm toolchain out of the box; `api_version >= 0.3.120, < 0.3.123`).

### 1. Install the extension

Install directly into stock Gufo below, or let **[`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty)** (`eurokitty detect && eurokitty install`) configure Gufo, weights, LoRA adapters, and client connections automatically:

```sh
gufo extension install https://github.com/abliter8-ai/euroKitty-Gufo-extension --yes
gufo diagnose --section extensions
```

### 2. Pull a locked checkpoint and serve

**64–128 GB Strix Halo (`3.16 bpw` flagship + embedded `s125` MTP + built-in Pixtral vision):**

```sh
gufo model install nemochonk-exl3-3.16bpw
gufo serve llm -m nemochonk-exl3-3.16bpw \
  --speculative mtp \
  --context 32768 \
  --host 127.0.0.1 \
  --port 8080
```

**32 GB Ryzen AI / Strix Point mini-PC (`2.18 bpw` 100% RAM-resident, fits stock `28.7 GiB` GTT):**

```sh
gufo model install nemochonk-exl3-2.18bpw
gufo serve llm -m nemochonk-exl3-2.18bpw \
  --speculative mtp \
  --context 8192 \
  --sessions 1 \
  --cache-ram-bytes off \
  --dense-prefill-cache off \
  --host 127.0.0.1 \
  --port 8080
```

### 3. Optional: attach a `2.3 MB` rank-3 PEFT abliteration LoRA

Download the matching rank-3 adapter from [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA) (or `2.18bpw-Abliteration-LoRA` / `3.02bpw-Abliteration-LoRA`) and pass `--lora`:

```sh
gufo serve llm -m nemochonk-exl3-3.16bpw \
  --speculative mtp \
  --lora ~/models/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA \
  --host 127.0.0.1 \
  --port 8080
```

<details>
<summary><b>Provider options, Nix flake &amp; CMake source builds</b></summary>
<br/>

| Provider Option | Values | Default | Behaviour |
|---|---|---|---|
| `--dense-prefill-cache` | `auto` · `on` · `off` | `auto` | Expands `240` dense trunk projections to `Q8_0` WMMA tiles on first prefill when post-load UMA headroom is at least `10 GiB`; disables automatically on tight `32 GB` budgets. |
| `--mtp-overlay` | `auto` · `quant` | `auto` | `auto` loads `model.safetensors.index.json` (`s125` `BF16` MTP trunk + `3 bpw` MTP experts); `quant` loads `model.safetensors.index.quant_mtp.json`. |
| `--mmproj` | `<path/to/mmproj.gguf>` | *(built-in)* | Optional GGUF vision projector override for third-party EXL3 checkpoints that strip `vision_tower.*`. Not needed for `abliter8-ai` checkpoints. |

**Build via Nix flake alongside Gufo:**

```sh
nix build --impure --expr '
  let
    gufo = builtins.getFlake "github:gufo-org/gufo";
    ext  = builtins.getFlake (toString ./.);
  in
    gufo.packages.x86_64-linux.default.override { extensions = [ ext ]; }
'
```

**Build in-tree with Gufo CMake & run unit tests:**

```sh
cmake -S /path/to/gufo -B build \
  -DGUFO_EXTENSION_DIRS="$(pwd)" \
  -DBUILD_TESTING=ON
cmake --build build -j8
ctest --test-dir build -R nemochonk_exl3 --output-on-failure
```

</details>

<a name="why-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/whyitworks.png" alt="Why it works" height="58">

### Per-expert `GSQ-RCO-EXL3` precision vs uniform EXL3 &amp; GGUF
In a `512`-expert Latent MoE (`top-10` active per token), expert activation follows a steep heavy-tailed distribution. Allocating `3.5–4.0 bpw` to the hottest `38%` of routed experts (which serve **`67.2%` of active expert reads**) while holding cool specialists at a `2.5 bpw` floor (`3.16 bpw` recipe) raises read-weighted expert precision to **`3.47 bpw`** at a `3.06 bpw` storage cost:

- **`-20.6%` lower in-domain median KLD** and **`-22.1%` lower WikiText-2 median KLD** (`40,960` tokens) than uniform `turboderp sc_3.12bpw` at virtually identical footprint (`35.31 GiB` vs `34.74 GiB` text weights), plus **`15 / 15` (`100%`)** Mistral V15 tool-calling and **`8 / 10`** unit-tested Python coding (`pass@1`).
- **`-37.8%` lower WikiText-2 mean KLD** than equal-size `3.11 bpw` `GSQ-RCO-IQ2_M` GGUF (`0.02747` vs `0.04420`), because EXL3 varies bitwidth across `14,336` individual `(w1, w2)` expert matrices rather than `56` layer-wide stacked expert slabs.
- On the `32 GB` tier, **`nemochonk-exl3-2.18bpw`** cuts median KLD by **`-28.3%` in-domain** and **`-33.1%` on WikiText-2** relative to uniform `sc_2.12bpw`.

### Measured `gfx1151` &amp; `gfx1150` performance highlights (`gufo 0.44.0`)
- **Strix Halo (`gfx1151`, Radeon 8060S 40 CUs, `256 GB/s` LPDDR5X-8000) — single-user `s125` MTP (`pp2048 + tg128`, `0..32K` depth):** **`48.2–51.0 tok/s`** on `2.18 bpw` (**`50.7 tok/s`** at `pp1024`; `36.9–37.6 tok/s` AR; `1,298–1,481 tok/s` prefill), **`41.0–48.2 tok/s`** on `3.02 bpw` (**`53.2 tok/s`** at `pp1024`; `32.6–33.1 tok/s` AR; `1,277–1,463 tok/s` prefill), and **`43.6–46.5 tok/s`** on `3.16 bpw` (**`47.4 tok/s`** at `pp1024`; `33.5–34.0 tok/s` AR; `1,284–1,466 tok/s` prefill).
- **Strix Halo (`gfx1151`) — multi-user `C=8` HTTP `model-bench.py` (`pp1024 + tg128`, `100%` greedy parity):** **`405.35 tok/s` MTP** (`306.09 tok/s` AR) `model-bench` active-rate sum on `2.18 bpw`, **`425.23 tok/s` MTP** (`270.36 tok/s` AR) on `3.02 bpw`, and **`380.04 tok/s` MTP** (`276.55 tok/s` AR) on `3.16 bpw` (full `C=1..8` tables in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**).
- **Strix Point mini-PC (`gfx1150`, Ryzen AI 9 HX 370 / Radeon 890M 16 CUs, `76.8 GB/s` dual-channel DDR5-4800 SO-DIMMs, stock `28.74 GiB` GTT pool under shared host VM load):** **`2.18 bpw`** + `s125` MTP + built-in `6 bpw` Pixtral vision fits inside **`28.26 GiB` GTT** (`27.34 GiB` plain AR) with zero BIOS or GRUB `amdgpu.gttsize` edits, `100%` bit-exact `AR == s125 MTP` SHA-256 greedy parity, **`204.4–213.6 tok/s` prompt prefill** (`1.3K–3.5K` tokens), **`6.28 tok/s` sustained `s125` MTP Python code decode** (`94.3%` draft acceptance, **`11.8 tok/s` cool burst**, `5.45 tok/s` V15 tool calling, `4.58–5.13 tok/s` long-context summary, vs `2.93–3.42 tok/s` sustained / `6.78 tok/s` cool-burst AR).

### Honest limitations
- **Extreme `1%` rare-token tail (`P99` KLD):** Tokens routing heavily into the coldest `46%` (`2.5 bpw`) specialists show higher `P99` KLD than uniform `3.0 bpw` experts (`0.2626` vs `0.2278` in-domain; `0.3030` vs `0.2056` WikiText-2). Full breakdown in **[docs/QUALITY.md](docs/QUALITY.md)**.
- **Cold load repacking:** Repacking safetensors tiles into `Exl3FrontTile` device order takes `25.41 s` cold on `2.18 bpw`, `29.48 s` on `3.02 bpw`, and `24.44 s` on `3.16 bpw` on Strix Halo (`72.8–77.9 s` on DDR5-4800 Strix Point).
- **ROCm RDNA 3.5 scope:** Kernels use wave32 RDNA 3.5 DPP/permlane and `wmma_f32_16x16x16_{f16,bf16}_w32` / `wmma_i32_16x16x16_iu8_w32` intrinsics (`gfx1151` and `gfx1150` both verified on physical silicon). CDNA (`gfx90a`/`gfx942`, wave64) and RDNA 2 (`gfx1030`, no WMMA) are intentionally not targeted.

<a name="contributing"></a>
## <img src="https://get.abliter8.ai/doc-assets/contributing.png" alt="Contributing" height="58">

Issues and pull requests are welcome, particularly soldered LPDDR5X-7500/8000 `gfx1150` benchmark comparisons and additional EXL3 model lock entries. Before opening a pull request:

1. Keep all Gufo includes strictly inside `include/gufo/ext/SURFACE` (zero private `src/` headers).
2. Verify all five CTest targets pass (`nemochonk_exl3_{format,pack,probe,text,ops}_test`) and `-Rpass-analysis=kernel-resource-usage` reports **`0` VGPR spills** across every HIP translation unit.
3. Regenerate `models.lock.json` via Gufo's `tools/models/lock.py` if `extension.json` model sources change.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

Original code in this repository is released under the **MIT Licence** ([LICENSE](LICENSE)). Adapted `mul1` trellis lane-window and front-tile HIP structures retain their upstream **Apache-2.0** and **MIT** notices (`SPDX-License-Identifier: MIT AND Apache-2.0`); see **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**, **[licenses/crucible.txt](licenses/crucible.txt)**, and **[licenses/exllamav3.txt](licenses/exllamav3.txt)**. Model weights downloaded via `gufo model install` remain governed by the **[Mistral 5 Ecosystem Open-Weight Licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)** (`LICENSE.md` inside each checkpoint; `"license": "other"` in `extension.json`).

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **[Gufo](https://github.com/gufo-org/gufo)** (`gufo-org`, MIT) — Public `<gufo/ext/...>` extension SDK, `component-cache-v1` continuation engine, Tekken / Pixtral frontend foundations, and `qwen38_flash_next_exl3` front-tile reference.
- **[Crucible](https://github.com/jaedync/crucible-strix-halo)** (`jaedync`, Apache-2.0) — RDNA 3.5 wave32 `mul1` lane-window decode and `Exl3FrontTile` memory layout.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (`turboderp-org`, MIT) — EXL3 `mul1` trellis quantization format and LDLQ encoder.
- **[Mistral AI](https://huggingface.co/mistralai)** — Base `NemoChonk-Nano-95B-A7B-Preview` hybrid GDP + Sparse DSA + Latent MoE architecture.

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>Main suite · <a href="https://github.com/abliter8-ai/euroKitty">github.com/abliter8-ai/euroKitty</a> &nbsp;·&nbsp; Gufo extension · <a href="https://github.com/abliter8-ai/euroKitty-Gufo-extension">github.com/abliter8-ai/euroKitty-Gufo-extension</a></sub>
</div>
