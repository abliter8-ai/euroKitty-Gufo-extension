**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![A Gufo extension that runs NemoChonk Nano 95B on AMD Ryzen AI machines from 32 GB of memory. Gufo is the only engine this repository targets.](./docs/abliter8/hero.png)

# euroKitty Gufo extension

Run **NemoChonk Nano 95B** on an AMD Ryzen AI machine with 32 to 128 GB of unified memory. This extension for the Gufo engine reads mixed-width EXL3 files directly on the GPU, so the model stays in memory on machines that are too small for the GGUF. It includes speculative decoding with the model draft head, image input and LoRA adapters.

It needs Linux, an AMD RDNA 3.5 GPU (`gfx1151` or `gfx1150`) and **Gufo 0.44.0**. Gufo 0.45.0 has a newer extension API, outside the range this extension accepts. On a 32 GB machine it runs the 2.18 bpw file with an 8K context and one session, at lower quality than the larger files. A cold load takes 24 to 29 s on Strix Halo. The speed figures are single runs at temperature 0.

[Source](https://github.com/abliter8-ai/euroKitty-Gufo-extension/tree/724250abc7134827b9bacc7c163972b1b2cb4b88) · [Benchmarks](./docs/BENCHMARKS.md) · [Quality and memory sizing](./docs/QUALITY.md) · [euroKitty installer](https://github.com/abliter8-ai/euroKitty)

## What this is

`nemochonk_exl3` is an installable C++23 / HIP extension for [Gufo](https://github.com/gufo-org/gufo). It runs mixed-width ExLlamaV3 (EXL3, `mul1` trellis) safetensors checkpoints of `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly on AMD RDNA 3.5 unified memory: `gfx1151` (Strix Halo) and `gfx1150` (Strix Point).

The project gives about 54 GiB as the memory floor of the stock `UD-Q4_K_XL` GGUF. With this extension, **32–64 GB** Ryzen AI mini PCs and laptops run the 95B model (7B active) fully in RAM at 2.18 bpw, including machines with the stock 28.7 GiB Linux GTT pool. **64–128 GB** Strix Halo systems run 3.16 bpw with the embedded `s125` BF16 multi-token prediction (MTP) draft head and the 6 bpw Pixtral vision encoder, without streaming experts from the SSD.

Gufo's built-in `nemochonk_nano` module registers only `gguf:nemochonk`. This extension claims `safetensors:nemochonk` and `safetensors:NemoChonkForConditionalGeneration`, so the two do not overlap and Gufo needs no binary patch.

This repository is the Gufo part of **[abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty)**. Use euroKitty if you want automatic GPU and memory detection, one-command setup across the AMD and NVIDIA engines, or client wiring.

## Which Gufo version does it need?

**Gufo 0.44.0.** The manifest accepts extension API versions `>= 0.3.120, < 0.3.123` ([`extension.json`](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/extension.json#L5)). Gufo adds one API revision for each change record in its source:

| Gufo release | Published | Extension API | Accepted by this extension |
| --- | --- | --- | --- |
| v0.43.0 | 2026-12-17 | 0.3.111 | No. Too old |
| v0.44.0 | 2026-12-20 | 0.3.122 | Yes. The benchmarks used this release |
| v0.45.0 | 2026-12-24 | 0.3.138 | No. Too new |

Gufo's [extension guide](https://github.com/gufo-org/gufo/blob/3b440f2445c2901626220821dc0f0ebb7b6a52c1/docs/extension-api.md#versions) states that an upper bound in `api_version` refuses later hosts. These versions were read from Gufo's source on 2026-12-26. The install was not run on Gufo 0.45.0 for this review. Until the range in `extension.json` is raised and the extension is built and tested again, use Gufo 0.44.0, for example the `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.44.0` image. Gufo's diagnose command in the install step prints the API version of your host.

## What it does

| Feature | Detail | What you get |
| --- | --- | --- |
| **Half-bit and mixed-expert HIP** | `k2 ∈ {3..16}` · `0` VGPR spills | Wave32 RDNA 3.5 `mul1` trellis kernels supporting `1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0 bpw` linears and per-expert mixed-bitrate 2-projection `clamped_relu2` Latent MoE (`14,336` individual expert pairs) with zero `hipBLAS` runtime dependency. |
| **Zero-sidecar `s125` MTP** | `--speculative mtp` | Runs the calibrated `s125` `BF16` MTP overlay embedded directly inside each checkpoint (or pure-EXL3 MTP via `--mtp-overlay quant`), sharing `embed_tokens` and compressed `lm_head` with bit-exact greedy parity against autoregressive decode. |
| **Built-in `6 bpw` Pixtral vision** | Zero `--mmproj` required | Automatically binds the checkpoint's embedded 30-layer `6 bpw` EXL3 Pixtral vision encoder (lazy GPU upload on first image request, `0.37 GiB`), with optional `--mmproj` GGUF fallback for third-party EXL3 checkpoints. |
| **32 / 64 / 128 GB UMA tiers** | Adaptive Q8 prefill and continuation cache | Cgroup-aware memory sizing automatically enables `Q8_0` WMMA dense prefill caching and `component-cache-v1` RAM continuation snapshots on `64–128 GB` hosts while shedding optional caches to fit cleanly inside a zero-swap `30 GiB` container on `32 GB` systems. |
| **Rank-3 PEFT LoRA and V15 tools** | `--lora` · Tekken V15 dialect | Supports Mistral V15 chat templates, `[THINK]...[/THINK]` reasoning budgets, buffered and SSE streaming tool calls, and hot-attachable `2.3 MB` rank-3 PEFT abliteration LoRAs (`72` linear sites across GDP, MQA, shared MLP, and routed up-projections). |

## How it works

At load time, `Pack` memory-maps the safetensors directory, validates `quantization_config` (`quant_method: "exl3"`, `codebook: "mul1"`), packs small weight tensors into `256`-byte-aligned `64 MiB` device slabs (eliminating `~2 GiB` of ROCr/KFD BO fragmentation on `28.7 GiB` APU GTT pools), repacks trellis tiles into coalesced wave32 `Exl3FrontTile` slabs via a `64 MiB` pinned staging buffer, and drops host page cache (`POSIX_MADV_DONTNEED`) so unified memory is never double-counted.

```mermaid
flowchart LR
    A(["OpenAI HTTP / CLI"]) --> B["Tekken V15 + 2D Pixtral Grid"]
    B --> C["6 bpw EXL3 Pixtral Encoder"]
    B & C --> D["40-Block Hybrid Trunk (32 GDP + 8 Sparse DSA MQA)"]
    D --> E["Mixed-Width EXL3 Latent MoE (k2 = 4..8)"]
    E --> F["Embedded s125 BF16 MTP Verifier"]
    F --> G(["Streamed Tokens & Tool Calls"])
```

Each decode or verification pass runs NemoChonk's 3-stream Wide Residual hyper-connections, 32 Gated Delta-Product (`GDP`) recurrent blocks, 8 Sparse MQA blocks with top-2,048 Lightning Indexer (`DSA`) key selection, and 28 Latent MoE blocks (`768 -> 4096 -> 768`, top-10 of 512 routed experts per token) where each expert dispatches its own `{word_offset, k2, front}` descriptor through signed 128-point DPP/permlane Walsh-Hadamard transforms (`Wht128Signed`).

## Will it run on my machine?

"Tested" is the project's own status.

| Platform and hardware | Unified memory | Recommended file | Status |
| --- | --- | --- | --- |
| Linux · AMD Ryzen AI Max+ 395 (`Radeon 8060S`, `gfx1151`) | `96–128 GB` | `nemochonk-exl3-3.16bpw` | Tested |
| Linux · AMD Strix Halo (`gfx1151`, 64 GB UMA) | `64 GB` | `nemochonk-exl3-3.16bpw` or `2.18bpw` | Tested |
| Linux · 32 GB container cap on `gfx1151` (`MemoryMax=30G`, `SwapMax=0`) | `32 GB` | `nemochonk-exl3-2.18bpw` (`--context 8192`) | Tested |
| Linux · AMD Ryzen AI 9 HX 370 Strix Point mini-PC (`Radeon 890M`, `gfx1150`) | `32–64 GB` (`28.7 GiB` stock GTT) | `nemochonk-exl3-2.18bpw` (`--context 4096..8192`) | Tested |
| Linux · CPU-only Gufo host (`gufo_nemochonk_exl3` probe and manifest) | Any | Metadata probe and CLI catalog only | Tested |

CDNA GPUs (`gfx90a`, `gfx942`) and RDNA 2 (`gfx1030`) are not targeted.

### Which file should I use?

| Locked Model ID | Hugging Face Checkpoint | Avg `bpw` | Disk Size | Resident UMA (`32K` ctx + Q8 cache) | Target Tier |
|---|---|---:|---:|---:|---|
| `nemochonk-exl3-3.16bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) | `3.16` | `42.3 GB` | `47.5 GiB` (`39.7 GiB` Q8 cache off) | **64–128 GB** quality flagship (`>=2.5 bpw` expert floor) |
| `nemochonk-exl3-3.02bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) | `3.02` | `40.9 GB` | `46.2 GiB` (`~38.4 GiB` Q8 cache off) | **64–128 GB** compact `8 bpw` head variant |
| `nemochonk-exl3-2.18bpw` | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) | `2.18` | `30.5 GB` | `36.9 GiB` (**`26.5 GiB`** in `32 GB` mode) | **32 GB** RAM-resident and **64 GB** deep-context tier |

## Install

You need:

- Linux x86-64 with AMD ROCm and access to `/dev/kfd` and `/dev/dri`.
- Gufo 0.44.0 with the extension SDK. The project states that the `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.44.0` image includes the SDK and the ROCm toolchain.

Install directly into stock Gufo below, or let **[`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty)** (`eurokitty detect && eurokitty install`) configure Gufo, weights, LoRA adapters, and client connections automatically:

You need Gufo 0.44.0 on Linux with an AMD `gfx1151` or `gfx1150` GPU. The extension is native code that Gufo builds on your machine. The second command lists the installed extensions and the extension API version of the host.

```sh
gufo extension install https://github.com/abliter8-ai/euroKitty-Gufo-extension@724250abc7134827b9bacc7c163972b1b2cb4b88 --yes
gufo diagnose --section extensions
```

Gufo builds the module and stores it. The project expects `nemochonk_exl3` in the extensions section. If the host API is 0.3.123 or later, Gufo refuses the extension. [Check the source](https://github.com/gufo-org/gufo/blob/6162ae2b8e6a1368fa421eddf60ecca300c2869d/docs/extensions.md)

This install was not run for this review. The address names the commit of release `v0.1.3`, the version the benchmarks used. Gufo's [extension guide](https://github.com/gufo-org/gufo/blob/3b440f2445c2901626220821dc0f0ebb7b6a52c1/docs/extensions.md) states that a Git address must name a commit or tag. The previous README gave the address without one.

## Serve a locked model

These commands are the project's own, copied unchanged. They were not run for this review. The options are in Gufo's documentation for v0.44.0.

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

### Attach an abliteration LoRA

Download the matching rank-3 adapter from [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA) (or `2.18bpw-Abliteration-LoRA` / `3.02bpw-Abliteration-LoRA`) and pass `--lora`:

```sh
gufo serve llm -m nemochonk-exl3-3.16bpw \
  --speculative mtp \
  --lora ~/models/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA \
  --host 127.0.0.1 \
  --port 8080
```

### Provider options

| Provider Option | Values | Default | Behaviour |
|---|---|---|---|
| `--dense-prefill-cache` | `auto` · `on` · `off` | `auto` | Expands `240` dense trunk projections to `Q8_0` WMMA tiles on first prefill when post-load UMA headroom is at least `10 GiB`; disables automatically on tight `32 GB` budgets. |
| `--mtp-overlay` | `auto` · `quant` | `auto` | `auto` loads `model.safetensors.index.json` (`s125` `BF16` MTP trunk + `3 bpw` MTP experts); `quant` loads `model.safetensors.index.quant_mtp.json`. |
| `--mmproj` | `<path/to/mmproj.gguf>` | *(built-in)* | Optional GGUF vision projector override for third-party EXL3 checkpoints that strip `vision_tower.*`. Not needed for `abliter8-ai` checkpoints. |

## How fast does it write?

One request at a time on an AMD Ryzen AI Max+ 395 (Radeon 8060S, 128 GB) with stock Gufo 0.44.0 and extension 0.1.3. The Gufo model-bench harness ran over HTTP with a 2,048-token synthetic prompt, 128 output tokens, temperature 0 and an empty conversation. Each bar is one timed run after one discarded warm-up. MTP is the draft head that ships inside each file.

![One request at a time at depth 0. With the draft head the three files wrote 49.58, 44.94 and 46.46 tokens per second. Without it they wrote 37.63, 33.14 and 34.04.](./docs/abliter8/decode.png)

| File | With MTP (tokens per second) | Without (tokens per second) | Peak memory | On disk |
| --- | --- | --- | --- | --- |
| 2.18 bpw | 49.58 | 37.63 | 36.87 GiB | 30.5 GB |
| 3.02 bpw | 44.94 | 33.14 | 46.22 GiB | 40.9 GB |
| 3.16 bpw | 46.46 | 34.04 | 47.49 GiB | 42.3 GB |

The draft head adds 32 to 36 % to single-request decode. The smallest file is the fastest. Each bar is one run, so do not read small differences between the files as real. [Single-user tables](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/docs/BENCHMARKS.md#L7-L75)

The table gives the range across four conversation depths (0, 4,096, 16,384 and 32,768 tokens) for one request at a time.

| File | With MTP (tok/s) | Without MTP (tok/s) | Prompt reading (tok/s) | Cold load | Peak memory at 32K context |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.18 bpw | 48.2–51.0 | 36.9–37.6 | 1,298–1,481 | 25.41 s | 36.87 GiB |
| 3.02 bpw | 41.0–48.2 | 32.6–33.1 | 1,277–1,463 | 29.48 s | 46.22 GiB |
| 3.16 bpw | 43.6–46.5 | 33.5–34.0 | 1,284–1,466 | 24.44 s | 47.49 GiB |

Every figure is one timed run after one discarded warm-up, at temperature 0, on an AMD Ryzen AI Max+ 395 with stock Gufo 0.44.0 and extension 0.1.3. The prompts are synthetic paragraphs. [All tables](./docs/BENCHMARKS.md) · [Run data](./docs/benchmarks.json)

### What happens with several requests at once?

Total decode rate across all requests, in tokens per second, with MTP. The rate without MTP is in brackets.

| Requests at once | 2.18 bpw | 3.02 bpw | 3.16 bpw |
| ---: | ---: | ---: | ---: |
| 1 | 50.65 (38.29) | 53.21 (33.80) | 47.43 (34.58) |
| 2 | 101.42 (76.59) | 106.27 (67.61) | 94.92 (69.18) |
| 4 | 202.62 (153.16) | 212.70 (135.24) | 189.89 (138.33) |
| 8 | 405.35 (306.09) | 425.23 (270.36) | 380.04 (276.55) |

Read this table with its conditions. Each figure is one run at temperature 0 with a cached 1,024-token prompt and 128 output tokens. The benchmark gave every request text of the same kind (`corpus_layout: homogeneous` in [the run settings](./docs/artifacts/bench.json)). The repository holds no run with mixed prompts, so do not take these totals as the rate for mixed traffic.

### Strix Point

The Strix Point figures are the project's report in prose. The run data file holds the Strix Halo runs only.

- **Strix Point mini-PC (`gfx1150`, Ryzen AI 9 HX 370 / Radeon 890M 16 CUs, `76.8 GB/s` dual-channel DDR5-4800 SO-DIMMs, stock `28.74 GiB` GTT pool under shared host VM load):** **`2.18 bpw`** + `s125` MTP + built-in `6 bpw` Pixtral vision fits inside **`28.26 GiB` GTT** (`27.34 GiB` plain AR) with zero BIOS or GRUB `amdgpu.gttsize` edits, `100%` bit-exact `AR == s125 MTP` SHA-256 greedy parity, **`204.4–213.6 tok/s` prompt prefill** (`1.3K–3.5K` tokens), **`6.28 tok/s` sustained `s125` MTP Python code decode** (`94.3%` draft acceptance, **`11.8 tok/s` cool burst**, `5.45 tok/s` V15 tool calling, `4.58–5.13 tok/s` long-context summary, vs `2.93–3.42 tok/s` sustained / `6.78 tok/s` cool-burst AR).

## How much quality does it keep?

In a `512`-expert Latent MoE (`top-10` active per token), expert activation follows a steep heavy-tailed distribution. Allocating `3.5–4.0 bpw` to the hottest `38%` of routed experts (which serve **`67.2%` of active expert reads**) while holding cool specialists at a `2.5 bpw` floor (`3.16 bpw` recipe) raises read-weighted expert precision to **`3.47 bpw`** at a `3.06 bpw` storage cost:

- **`-20.6%` lower in-domain median KLD** and **`-22.1%` lower WikiText-2 median KLD** (`40,960` tokens) than uniform `turboderp sc_3.12bpw` at virtually identical footprint (`35.31 GiB` vs `34.74 GiB` text weights), plus **`15 / 15` (`100%`)** Mistral V15 tool-calling and **`8 / 10`** unit-tested Python coding (`pass@1`).
- **`-37.8%` lower WikiText-2 mean KLD** than equal-size `3.11 bpw` `GSQ-RCO-IQ2_M` GGUF (`0.02747` vs `0.04420`), because EXL3 varies bitwidth across `14,336` individual `(w1, w2)` expert matrices rather than `56` layer-wide stacked expert slabs.
- On the `32 GB` tier, **`nemochonk-exl3-2.18bpw`** cuts median KLD by **`-28.3%` in-domain** and **`-33.1%` on WikiText-2** relative to uniform `sc_2.12bpw`.

[Full quality tables](./docs/QUALITY.md)

### Limits to know

- **Extreme `1%` rare-token tail (`P99` KLD):** Tokens routing heavily into the coldest `46%` (`2.5 bpw`) specialists show higher `P99` KLD than uniform `3.0 bpw` experts (`0.2626` vs `0.2278` in-domain; `0.3030` vs `0.2056` WikiText-2). Full breakdown in **[docs/QUALITY.md](docs/QUALITY.md)**.
- **Cold load repacking:** Repacking safetensors tiles into `Exl3FrontTile` device order takes `25.41 s` cold on `2.18 bpw`, `29.48 s` on `3.02 bpw`, and `24.44 s` on `3.16 bpw` on Strix Halo (`72.8–77.9 s` on DDR5-4800 Strix Point).
- **ROCm RDNA 3.5 scope:** Kernels use wave32 RDNA 3.5 DPP/permlane and `wmma_f32_16x16x16_{f16,bf16}_w32` / `wmma_i32_16x16x16_iu8_w32` intrinsics (`gfx1151` and `gfx1150` both verified on physical silicon). CDNA (`gfx90a`/`gfx942`, wave64) and RDNA 2 (`gfx1030`, no WMMA) are intentionally not targeted.

## Build and test from source

One unit test needs no Gufo and no GPU:

You need Git and a C++23 compiler. No GPU and no Gufo. This is not the project build route: it compiles the CPU reference decoder with its test and nothing else. The clone is about 1 MB.

```sh
git clone https://github.com/abliter8-ai/euroKitty-Gufo-extension.git
cd euroKitty-Gufo-extension
git checkout --detach 724250abc7134827b9bacc7c163972b1b2cb4b88
g++ -std=c++23 -O2 -I src tests/exl3_format_test.cpp src/exl3/reference.cpp -o /tmp/exl3_format_test
/tmp/exl3_format_test
```

The test prints `exl3_format_test PASS (all 11 bitrates 1.0..8.0 bpw verified)` and exits with 0. [Check the source](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/tests/exl3_format_test.cpp#L157-L196)

The project's own build routes follow. They were not run for this review.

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

## Known issues

- **Gufo 0.45.0 and later are outside the accepted API range.** See [Which Gufo version does it need?](#which-gufo-version-does-it-need)
- **`flake.nix` pins a Gufo commit that GitHub does not have.** The file names commit `6162ae21b72089262bf14a9a81f08b90fd440f01` ([`flake.nix`](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/flake.nix#L3)). GitHub answered "not found" for it on 2026-12-26. Gufo v0.44.0 is commit `6162ae2b8e6a1368fa421eddf60ecca300c2869d`, which has the same first seven characters. The Nix build above reads this flake.
- **One help text is out of date.** `extension.json` says that the dense prefill cache turns on from 8 GiB of headroom ([line 130](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/extension.json#L130)). The source uses 10 GiB ([`src/engine.hip`](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/src/engine.hip#L45)), as the options table above states.

## Contributing

Issues and pull requests are welcome, particularly soldered LPDDR5X-7500/8000 `gfx1150` benchmark comparisons and additional EXL3 model lock entries. Before opening a pull request:

1. Keep all Gufo includes strictly inside `include/gufo/ext/SURFACE` (zero private `src/` headers).
2. Verify all five CTest targets pass (`nemochonk_exl3_{format,pack,probe,text,ops}_test`) and `-Rpass-analysis=kernel-resource-usage` reports **`0` VGPR spills** across every HIP translation unit.
3. Regenerate `models.lock.json` via Gufo's `tools/models/lock.py` if `extension.json` model sources change.

## Help, licence and credits

[Report a problem](https://github.com/abliter8-ai/euroKitty-Gufo-extension/issues) with your GPU, the Gufo version, the output of Gufo's diagnose command, the model file, the command and the full error.

Original code in this repository is released under the **MIT Licence** ([LICENSE](LICENSE)). Adapted `mul1` trellis lane-window and front-tile HIP structures retain their upstream **Apache-2.0** and **MIT** notices (`SPDX-License-Identifier: MIT AND Apache-2.0`); see **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**, **[licenses/crucible.txt](licenses/crucible.txt)**, and **[licenses/exllamav3.txt](licenses/exllamav3.txt)**. Model weights downloaded via `gufo model install` remain governed by the **[Mistral 5 Ecosystem Open-Weight Licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)** (`LICENSE.md` inside each checkpoint; `"license": "other"` in `extension.json`).

Thanks to:

- **[Gufo](https://github.com/gufo-org/gufo)** (`gufo-org`, MIT) — Public `<gufo/ext/...>` extension SDK, `component-cache-v1` continuation engine, Tekken / Pixtral frontend foundations, and `qwen38_flash_next_exl3` front-tile reference.
- **[Crucible](https://github.com/jaedync/crucible-strix-halo)** (`jaedync`, Apache-2.0) — RDNA 3.5 wave32 `mul1` lane-window decode and `Exl3FrontTile` memory layout.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (`turboderp-org`, MIT) — EXL3 `mul1` trellis quantization format and LDLQ encoder.
- **[Mistral AI](https://huggingface.co/mistralai)** — Base `NemoChonk-Nano-95B-A7B-Preview` hybrid GDP + Sparse DSA + Latent MoE architecture.

Reviewed 2026-12-26
