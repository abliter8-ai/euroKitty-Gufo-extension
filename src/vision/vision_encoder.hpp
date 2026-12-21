// NemoChonk Nano's 30-layer Pixtral vision encoder + multimodal projector on
// gfx1151 HIP. Supports BOTH:
//   1. Native checkpoint 6 bpw EXL3 / BF16 `model.vision_tower.*` +
//      `model.multi_modal_projector.*` tensors (`OpenFromPack`) — lazily
//      uploaded on the first image request so text-only workloads on 32 GB
//      Ryzen AI systems pay 0 MiB vision memory!
//   2. Optional external `--mmproj mmproj-BF16.gguf` fallback (`OpenFromGguf`)
//      for third-party EXL3 checkpoints that omit `vision_tower.*`.
//
// Self-contained RDNA 3.5 `v_wmma_f32_16x16x16_bf16_w32` GEMMs + online-softmax
// FlashAttention (zero hipBLAS/hipBLASLt shared-library dependency).
#ifndef NEMOCHONK_EXL3_VISION_ENCODER_HPP_
#define NEMOCHONK_EXL3_VISION_ENCODER_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string>

#include "exl3/pack.hpp"
#include "vision/vision_image.hpp"

namespace gufo::ext::nemochonk_exl3::vision {

class VisionEncoder {
public:
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// Probes and binds `model.vision_tower.*` + `model.multi_modal_projector.*`
  /// from an open EXL3 safetensors `Pack` without allocating GPU memory yet.
  /// Returns nullptr if the checkpoint does not contain vision weights.
  [[nodiscard]] static std::unique_ptr<VisionEncoder> OpenFromPack(
      std::shared_ptr<const Pack> pack, std::string* error);

  /// Opens an external `mmproj-BF16.gguf` vision projector (`--mmproj`).
  [[nodiscard]] static std::unique_ptr<VisionEncoder> OpenFromGguf(
      const std::string& path, std::string* error);

  /// Lazily uploads / dequantizes vision weights onto the GPU (no-op if already
  /// uploaded). Called automatically on first `Encode()`.
  void Upload();

  [[nodiscard]] bool is_uploaded() const noexcept;
  [[nodiscard]] std::size_t resident_bytes() const noexcept;
  [[nodiscard]] const std::string& identity() const;
  [[nodiscard]] static std::size_t ScratchBytes(const ImageGrid& grid);

  /// Encodes preprocessed planar `[3][H][W]` FP32 pixels into `[grid.embeddings()][3072]`
  /// FP32 rows on `stream` (synchronizes `stream` before freeing temporary buffers).
  void Encode(std::span<const float> pixels, const ImageGrid& grid, float* out,
              hipStream_t stream);

private:
  struct Impl;
  explicit VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::ext::nemochonk_exl3::vision

#endif  // NEMOCHONK_EXL3_VISION_ENCODER_HPP_
