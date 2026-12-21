// NemoChonk Nano 95B-A7B mixed-width EXL3 engine on gfx1151: 40-block hybrid
// GDP + Sparse DSA MQA + Dense/Shortcut Latent MoE backbone, embedded s125 BF16
// or EXL3 MTP drafter, Pixtral [IMG] row overrides, adaptive Q8 dense prefill
// caching, and per-request rank-R PEFT LoRA residuals.
#ifndef NEMOCHONK_EXL3_ENGINE_HPP_
#define NEMOCHONK_EXL3_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "exl3/pack.hpp"

namespace gufo::ext::nemochonk_exl3 {

inline constexpr std::string_view kDefaultLayerPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int kMaxDrafts = 3;
inline constexpr int kServeDrafts = 2;

enum class DensePrefillCacheMode : std::uint8_t { kAuto, kOn, kOff };

struct EngineOptions {
  int context{32768};
  int chunk{2048};
  DensePrefillCacheMode dense_prefill_cache{DensePrefillCacheMode::kAuto};
  bool load_mtp{true};
};

/// Device vision embeddings replacing `[first, first + count)` `[IMG]` tokens.
struct InputRows {
  std::size_t first{0};
  std::size_t count{0};
  const float* device_rows{nullptr};  ///< [count][3072] FP32 on device
};

enum class LoraSiteKind : std::uint8_t {
  kMixerOut = 0,
  kRoutedUp = 1,
  kSharedW2 = 2,
  kDenseW2 = 3,
};

struct LoraSitePatch {
  int layer{0};
  LoraSiteKind kind{LoraSiteKind::kMixerOut};
  int rank{0};
  int in_features{0};
  int out_features{0};
  const float* d_a{nullptr};  ///< [rank][in_features] FP32 on device
  const float* d_b{nullptr};  ///< [out_features][rank] FP32 on device
  std::size_t pair_index{0};
};

struct ActiveLoraTerm {
  const LoraSitePatch* patch{nullptr};
  float multiplier{0.0F};
};

struct Session;
struct Memory {
  void* device{nullptr};
  std::size_t bytes{0};
};

[[nodiscard]] std::size_t QueryEffectiveHeadroomBytes();

class Engine {
public:
  Engine(std::shared_ptr<const Pack> pack, const EngineOptions& options);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] const Pack& pack() const noexcept;
  [[nodiscard]] int context() const noexcept;
  [[nodiscard]] int chunk() const noexcept;
  [[nodiscard]] int vocab() const noexcept;
  [[nodiscard]] bool has_mtp() const noexcept;
  [[nodiscard]] bool dense_prefill_cache_enabled() const noexcept;
  [[nodiscard]] std::size_t weight_bytes() const noexcept;
  [[nodiscard]] std::size_t scratch_bytes() const noexcept;
  [[nodiscard]] std::size_t session_bytes() const noexcept;
  [[nodiscard]] int mixer_in_features(int layer) const;
  [[nodiscard]] bool layer_has_moe(int layer) const;
  [[nodiscard]] bool layer_has_dense(int layer) const;

  Session* Create();
  void Destroy(Session*);
  void Reset(Session*) const;
  [[nodiscard]] int Position(const Session*) const;
  void SetSessionLora(Session*, std::vector<ActiveLoraTerm> terms) const;

  using Logits = std::vector<float>;

  /// Appends up to `chunk()` tokens. Returns false if `cancelled()` returned
  /// true mid-pass (caller must reset/invalidate the session). When `prefill`
  /// is true, forces prompt-phase matrix kernels even for small tail chunks so
  /// chunked grid checkpoints match unsplit prefill bit-for-bit.
  bool Append(Session* s, std::span<const std::int32_t> tokens,
              std::span<const InputRows> vision_rows, Logits* logits,
              const std::function<bool()>& cancelled = {},
              const std::function<void(int, const float*)>& each = {},
              bool prefill = false);

  /// Drafts up to `drafts` tokens after `pending` via embedded MTP and verifies
  /// `1 + drafts` rows in one backbone pass.
  std::vector<std::int32_t> Verify(Session* s, std::int32_t pending, int drafts,
                                   Logits* logits);
  void Commit(Session* s, int accepted);

  [[nodiscard]] std::vector<Memory> Rows(Session*) const;
  [[nodiscard]] std::vector<Memory> StateAt(Session*, int position) const;
  void Restore(Session*, int position) const;
  void ReleaseOptionalCaches();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_ENGINE_HPP_
