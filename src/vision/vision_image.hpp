// Image preprocessing for NemoChonk Nano's Pixtral vision encoder, matching
// mistral-common 2.0.0rc1 (`ImageEncoder`, `transform_image`).
// Adapted from Gufo's `nemochonk_nano` vision module (MIT, Copyright 2026 gufo
// contributors).
#ifndef NEMOCHONK_EXL3_VISION_IMAGE_HPP_
#define NEMOCHONK_EXL3_VISION_IMAGE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::ext::nemochonk_exl3::vision {

inline constexpr int kPatchSize = 14;
inline constexpr int kSpatialMerge = 2;
inline constexpr int kCellPixels = kPatchSize * kSpatialMerge;  // 28 px / token
inline constexpr int kMaxImageSize = 1540;
inline constexpr int kMaxGridSide = kMaxImageSize / kCellPixels;  // 55
inline constexpr unsigned kOutputWidth = 3072;

inline constexpr float kMean[3] = {0.48145466F, 0.4578275F, 0.40821073F};
inline constexpr float kStd[3] = {0.26862954F, 0.26130258F, 0.27577711F};

struct ImageGrid {
  int cols{0};
  int rows{0};
  [[nodiscard]] int width() const { return cols * kCellPixels; }
  [[nodiscard]] int height() const { return rows * kCellPixels; }
  [[nodiscard]] std::size_t patches() const {
    return std::size_t{4} * static_cast<std::size_t>(cols) *
           static_cast<std::size_t>(rows);
  }
  [[nodiscard]] std::size_t embeddings() const {
    return static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
  }
  [[nodiscard]] std::size_t tokens() const {
    return static_cast<std::size_t>(cols + 1) * static_cast<std::size_t>(rows);
  }
  friend bool operator==(const ImageGrid&, const ImageGrid&) = default;
};

struct RgbImage {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;
};

[[nodiscard]] RgbImage DecodeImage(std::span<const std::uint8_t> bytes);
[[nodiscard]] ImageGrid PlanGrid(int width, int height);
[[nodiscard]] std::vector<std::uint8_t> CompositeOnWhite(
    std::span<const std::uint8_t> rgba, std::size_t pixels);
[[nodiscard]] std::vector<float> ResizeArea(std::span<const float> src,
                                            int src_width, int src_height,
                                            int channels, int dst_width,
                                            int dst_height);
[[nodiscard]] std::vector<float> Preprocess(std::span<const std::uint8_t> rgb,
                                            int width, int height,
                                            const ImageGrid& grid);

}  // namespace gufo::ext::nemochonk_exl3::vision

#endif  // NEMOCHONK_EXL3_VISION_IMAGE_HPP_
