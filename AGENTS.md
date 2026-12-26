# Working on euroKitty Gufo extension

Read [the README](./README.md), [the manifest](./extension.json), [the model lock](./models.lock.json), [the third-party notices](./THIRD_PARTY_NOTICES.md) and [the project record](./docs/abliter8/repo.json). The evidence applies to revision 724250abc7134827b9bacc7c163972b1b2cb4b88. Check the current revision and the working tree before you edit.

## What this repository holds

`nemochonk_exl3`, an out-of-tree extension for the Gufo engine. It has a CPU target (probe, safetensors pack reader, scalar EXL3 reference, tokenizer, chat template and tool dialect) and a HIP target for AMD RDNA 3.5 GPUs (`gfx1151`, `gfx1150`). The weights are on Hugging Face and are pinned in `models.lock.json`.

## First step

This test needs no GPU and no Gufo:

You need Git and a C++23 compiler. No GPU and no Gufo. This is not the project build route: it compiles the CPU reference decoder with its test and nothing else. The clone is about 1 MB.

```sh
git clone https://github.com/abliter8-ai/euroKitty-Gufo-extension.git
cd euroKitty-Gufo-extension
git checkout --detach 724250abc7134827b9bacc7c163972b1b2cb4b88
g++ -std=c++23 -O2 -I src tests/exl3_format_test.cpp src/exl3/reference.cpp -o /tmp/exl3_format_test
/tmp/exl3_format_test
```

The test prints `exl3_format_test PASS (all 11 bitrates 1.0..8.0 bpw verified)` and exits with 0. [Check the source](https://github.com/abliter8-ai/euroKitty-Gufo-extension/blob/724250abc7134827b9bacc7c163972b1b2cb4b88/tests/exl3_format_test.cpp#L157-L196)

The install into Gufo needs the hardware:

You need Gufo 0.44.0 on Linux with an AMD `gfx1151` or `gfx1150` GPU. The extension is native code that Gufo builds on your machine. The second command lists the installed extensions and the extension API version of the host.

```sh
gufo extension install https://github.com/abliter8-ai/euroKitty-Gufo-extension@724250abc7134827b9bacc7c163972b1b2cb4b88 --yes
gufo diagnose --section extensions
```

Gufo builds the module and stores it. The project expects `nemochonk_exl3` in the extensions section. If the host API is 0.3.123 or later, Gufo refuses the extension. [Check the source](https://github.com/gufo-org/gufo/blob/6162ae2b8e6a1368fa421eddf60ecca300c2869d/docs/extensions.md)

## Check the Gufo version first

- `extension.json` accepts extension API versions `>= 0.3.120, < 0.3.123`. Gufo 0.44.0 is API 0.3.122. Gufo 0.45.0 is API 0.3.138 and is outside the range.
- Do not widen the range without a build and a test run on the new Gufo. Gufo promises source compatibility inside one API series, and it does not promise the same behaviour.
- A module works only with the Gufo build it was compiled for. After a Gufo upgrade, rebuild the extension.
- Give Gufo a Git address that names a commit or tag.

## Rules for the code

- Keep all Gufo includes inside `include/gufo/ext/SURFACE`. Do not include private `src/` headers of Gufo.
- All five CTest targets must pass (`nemochonk_exl3_{format,pack,probe,text,ops}_test`). The `ops` test needs the GPU.
- `-Rpass-analysis=kernel-resource-usage` must report 0 VGPR spills in every HIP translation unit.
- If the model sources in `extension.json` change, regenerate `models.lock.json` with Gufo's `tools/models/lock.py`. Do not edit digests by hand.
- Adapted files keep their upstream copyright notices. `THIRD_PARTY_NOTICES.md` records the source revision of each adapted part. Update it when you take new upstream code.
- CDNA (`gfx90a`, `gfx942`) and RDNA 2 (`gfx1030`) are not targets. Do not add them without tests on that hardware.

## Known faults to fix, not to copy

- `flake.nix` pins Gufo commit `6162ae21b72089262bf14a9a81f08b90fd440f01`, which GitHub does not have. Gufo v0.44.0 is `6162ae2b8e6a1368fa421eddf60ecca300c2869d`.
- The help text of `--dense-prefill-cache` in `extension.json` says 8 GiB. The source uses 10 GiB (`kAutoDenseCacheHeadroom` in `src/engine.hip`).

## Rules for the evidence

- The speed figures are single runs at temperature 0 with synthetic prompts, on Gufo 0.44.0 and extension 0.1.3. State these conditions with each figure.
- Keep decode, prompt reading, load time and memory separate. Keep one-request rates separate from totals across several requests.
- The multi-user totals come from a homogeneous corpus with cached prompts. Do not present them as the rate for mixed traffic.
- `docs/benchmarks.json` holds the Strix Halo runs. The Strix Point figures are in prose only. Say so when you quote them.
- The 3.16 bpw file has a lower median divergence than the uniform file of the same size and a higher 99th percentile. Give both.
- Do not add raw model output, host names, addresses or private paths.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Report the result

Give the GPU, the Gufo version and its API version, the extension revision, the model file and its lock revision, the command, what you observed and what you skipped.

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**
