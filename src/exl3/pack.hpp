// Read-only view of an EXL3 safetensors checkpoint directory. Honors
// `model.safetensors.index.json` (`weight_map`) when present so overlay shards
// (such as NemoChonk's calibrated `mtp-s125-bf16-overlay.safetensors` alongside
// quantized MTP tensors in `model.safetensors.index.quant_mtp.json`) bind
// deterministically without duplicate-tensor collisions.
#ifndef NEMOCHONK_EXL3_PACK_HPP_
#define NEMOCHONK_EXL3_PACK_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::ext::nemochonk_exl3 {

enum class DType : std::uint8_t { kF16, kBF16, kF32, kI16, kI32, kI64, kU8, kI8 };

struct PackTensor {
  std::string name;
  DType dtype{DType::kF16};
  std::vector<std::uint64_t> shape;
  const std::uint8_t* data{nullptr};
  std::uint64_t size_bytes{0};
  std::uint32_t file{0};
  std::uint64_t file_offset{0};

  [[nodiscard]] std::uint64_t Elements() const noexcept {
    std::uint64_t n = 1;
    for (const auto d : shape)
      n *= d;
    return n;
  }

  [[nodiscard]] bool CheckedBytes(std::uint64_t element_bytes,
                                  std::uint64_t* bytes) const noexcept {
    std::uint64_t n = element_bytes;
    for (const auto d : shape) {
      if (__builtin_mul_overflow(n, d, &n))
        return false;
    }
    *bytes = n;
    return true;
  }
};

struct PackLinearView {
  bool is_exl3{false};
  int k2{0};                   ///< half-bit rate when is_exl3
  std::uint32_t in{0};         ///< input features K
  std::uint32_t out{0};        ///< output features N
  const PackTensor* trellis{}; ///< I16 [in/16, out/16, 8*k2] when is_exl3
  const PackTensor* suh{};     ///< F16 [in] when is_exl3
  const PackTensor* svh{};     ///< F16 [out] when is_exl3
  const PackTensor* weight{};  ///< BF16/F16 [out, in] when !is_exl3
};

class Pack {
public:
  /// Maps the checkpoint under `directory`. Uses `index_filename` (default
  /// `model.safetensors.index.json`) when present; falls back to scanning all
  /// `*.safetensors` files for single-shard unindexed directories.
  [[nodiscard]] static std::unique_ptr<Pack> Open(
      const std::filesystem::path& directory, std::string* error,
      std::string_view index_filename = "model.safetensors.index.json");

  [[nodiscard]] const PackTensor* Find(std::string_view name) const noexcept;

  /// Resolves either an EXL3 `{stem}.{trellis,suh,svh,mul1}` group or an
  /// unquantized `{stem}.weight` BF16/F16 matrix of logical shape [out, in].
  [[nodiscard]] bool FindLinear(std::string_view stem, std::uint32_t expected_in,
                                std::uint32_t expected_out, PackLinearView* out,
                                std::string* error) const;

  [[nodiscard]] const json::Value& Config() const noexcept { return config_; }
  [[nodiscard]] const json::Value& TextConfig() const noexcept;
  [[nodiscard]] const std::filesystem::path& Directory() const noexcept {
    return directory_;
  }
  [[nodiscard]] std::size_t TensorCount() const noexcept {
    return tensors_.size();
  }
  [[nodiscard]] std::span<const PackTensor> Tensors() const noexcept {
    return tensors_;
  }
  [[nodiscard]] const std::string& Identity() const noexcept {
    return identity_;
  }
  [[nodiscard]] const std::uint8_t* FileBase(std::uint32_t file) const noexcept {
    return files_[file].data();
  }
  /// Advises the OS kernel (`POSIX_MADV_DONTNEED`) to drop cold mapped shard
  /// pages once weights have been uploaded to GPU/UMA memory.
  void ReleasePageCache() const noexcept;

private:
  Pack() = default;
  bool AddFile(
      const std::filesystem::path& path,
      const std::unordered_map<std::string, std::string>* allow_in_shard,
      std::string* error);

  std::filesystem::path directory_;
  json::Value config_;
  std::vector<platform::ReadOnlyMappedFile> files_;
  std::vector<PackTensor> tensors_;
  std::unordered_map<std::string_view, std::size_t> index_;
  std::string identity_;
};

/// Fast GPU-free probe: true iff `directory` holds a valid NemoChonk EXL3 mul1
/// checkpoint (`config.json` with `model_type == "nemochonk"` or architecture
/// `NemoChonkForConditionalGeneration`, `quant_method == "exl3"`, `mul1`
/// codebook, `tekken.json`, and at least one `.safetensors` file).
[[nodiscard]] bool IsNemoChonkExl3Pack(const std::filesystem::path& directory);

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_PACK_HPP_
