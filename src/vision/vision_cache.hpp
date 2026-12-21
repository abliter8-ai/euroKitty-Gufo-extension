// Decoded image & device embedding row LRU caches keyed by SHA-256 digest.
// Adapted from Gufo's `nemochonk_nano` vision module (MIT, Copyright 2026 gufo
// contributors).
#ifndef NEMOCHONK_EXL3_VISION_CACHE_HPP_
#define NEMOCHONK_EXL3_VISION_CACHE_HPP_

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>

#include "vision/vision_image.hpp"

namespace gufo::ext::nemochonk_exl3::vision {

using ImageDigest = std::array<std::uint8_t, 32>;

struct DecodedImage {
  ImageDigest digest{};
  RgbImage image;
  ImageGrid grid;
};

struct ImageRows {
  float* device{nullptr};
  std::size_t count{0};
  ImageRows() = default;
  ImageRows(const ImageRows&) = delete;
  ImageRows& operator=(const ImageRows&) = delete;
  ~ImageRows() {
    if (device != nullptr)
      (void)hipFree(device);
  }
  [[nodiscard]] std::size_t bytes() const {
    return count * kOutputWidth * sizeof(float);
  }
};

class ImageCache {
public:
  static constexpr std::size_t kDecodedBytes = std::size_t{64} << 20;
  static constexpr std::size_t kRowsBytes = std::size_t{128} << 20;

  [[nodiscard]] std::shared_ptr<const DecodedImage> Decoded(
      const ImageDigest& digest,
      const std::function<std::shared_ptr<const DecodedImage>()>& decode) {
    {
      const std::lock_guard lock(mutex_);
      if (auto hit = Find(decoded_, digest))
        return hit;
    }
    auto image = decode();
    const std::lock_guard lock(mutex_);
    Put(decoded_, decoded_bytes_, kDecodedBytes, digest, image,
        image->image.rgb.size());
    return image;
  }

  [[nodiscard]] std::shared_ptr<const ImageRows> FindRows(
      const ImageDigest& digest) {
    const std::lock_guard lock(mutex_);
    return Find(rows_, digest);
  }

  void PutRows(const ImageDigest& digest,
               std::shared_ptr<const ImageRows> rows) {
    const std::lock_guard lock(mutex_);
    const std::size_t cost = rows->bytes();
    Put(rows_, rows_bytes_, kRowsBytes, digest, std::move(rows), cost);
  }

  void ClearRows() {
    const std::lock_guard lock(mutex_);
    rows_.clear();
    rows_bytes_ = 0;
  }

private:
  template<class T>
  struct Entry {
    ImageDigest digest;
    std::shared_ptr<const T> value;
    std::size_t cost;
  };
  template<class T>
  static std::shared_ptr<const T> Find(std::list<Entry<T>>& list,
                                       const ImageDigest& digest) {
    for (auto it = list.begin(); it != list.end(); ++it) {
      if (it->digest != digest)
        continue;
      list.splice(list.begin(), list, it);
      return list.front().value;
    }
    return nullptr;
  }
  template<class T>
  static void Put(std::list<Entry<T>>& list, std::size_t& bytes,
                  std::size_t limit, const ImageDigest& digest,
                  std::shared_ptr<const T> value, std::size_t cost) {
    if (cost > limit || Find(list, digest) != nullptr)
      return;
    list.push_front({digest, std::move(value), cost});
    bytes += cost;
    while (bytes > limit) {
      bytes -= list.back().cost;
      list.pop_back();
    }
  }

  std::mutex mutex_;
  std::list<Entry<DecodedImage>> decoded_;
  std::list<Entry<ImageRows>> rows_;
  std::size_t decoded_bytes_{0};
  std::size_t rows_bytes_{0};
};

}  // namespace gufo::ext::nemochonk_exl3::vision

#endif  // NEMOCHONK_EXL3_VISION_CACHE_HPP_
