# Third-party notices

The extension's original source is MIT licensed ([LICENSE](LICENSE)); adapted
components retain their upstream licenses (`MIT AND Apache-2.0`). This does not
relicense adapted code or any model weights.

| Project | Use | License | Revision | Source and license |
| --- | --- | --- | --- | --- |
| Gufo (`nemochonk_nano`, `qwen38_flash_next_exl3`) | Adapted Tekken tokenizer/chat/tool frontend, Pixtral image preprocessor, and EXL3 front-tile HIP linears (`src/text/`, `src/vision/`, `src/exl3/`) | `MIT` | `6162ae2` | [gufo-org/gufo](https://github.com/gufo-org/gufo); [LICENSE](LICENSE) |
| Crucible | Adapted EXL3 trellis decode, lane window, front-tile order, and GEMV structure (`src/exl3/format.hpp`, `src/exl3/rocm/exl3.hpp`, `src/exl3/rocm/exl3.hip.cpp`) | `Apache-2.0` | `6c8b36f16a3dedfc759ce0eadae60eea437db459` | [jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo); [license and notice](licenses/crucible.txt) |
| ExLlamaV3 | EXL3 `mul1` trellis format reference; no source import | `MIT` | `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0` | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3); [license](licenses/exllamav3.txt) |

The build installs these texts with `LICENSE` under
`share/licenses/gufo/extensions/nemochonk_exl3`. Preserve the copyright notices
embedded in adapted files when you change them.
