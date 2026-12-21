// HIP launchers of EXL3 mul1 trellis linears for gfx1151 wave32 across all 11
// ExLlamaV3 bitrates (k2 in {2,3,4,5,6,7,8,10,12,14,16}), supporting both
// uniform tensors and per-expert mixed-bitrate MoE stacks, BF16/F32 inputs and
// outputs, fused clamped_relu2 activations, and GPU BF16/Q8_0 dequantization.
//
// Adapted from qwen38-flash-next-exl3-gufo-extension (MIT, Copyright 2026 gufo
// contributors) and Crucible (Apache-2.0, Copyright 2026 jaedync).
// See THIRD_PARTY_NOTICES.md.
#ifndef NEMOCHONK_EXL3_ROCM_EXL3_HPP_
#define NEMOCHONK_EXL3_ROCM_EXL3_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::ext::nemochonk_exl3::rocm {

struct Exl3Weights {
  const std::uint32_t* tiles{nullptr};  ///< uniform: [experts][A*B*4*k2]; mixed: packed slab
  const __half* suh{nullptr};           ///< [experts][in]
  const __half* svh{nullptr};           ///< [experts][out]
  std::uint32_t in{0};
  std::uint32_t out{0};
  std::uint32_t experts{1};
  int k2{0};     ///< half-bit rate (round(2*bpw)) when uniform; 0 when mixed per-expert
  int front{0};  ///< 0: column-block-major; >0: Exl3FrontTile split factor S = front

  /// Non-null for per-expert mixed-bitrate MoE stacks:
  const std::uint64_t* expert_word_offsets{nullptr};  ///< [experts] uint32 offset into `tiles`
  const std::uint8_t* expert_k2{nullptr};             ///< [experts] half-bit width k2 per expert

  [[nodiscard]] __host__ __device__ std::size_t UniformExpertWords() const noexcept {
    return static_cast<std::size_t>(in) * out * static_cast<unsigned>(k2) / 64;
  }

  [[nodiscard]] __host__ __device__ std::size_t ExpertWordOffset(
      std::uint32_t e) const noexcept {
    return expert_word_offsets != nullptr
               ? static_cast<std::size_t>(expert_word_offsets[e])
               : static_cast<std::size_t>(e) * UniformExpertWords();
  }

  [[nodiscard]] __host__ __device__ int ExpertK2(std::uint32_t e) const noexcept {
    return expert_k2 != nullptr ? static_cast<int>(expert_k2[e]) : k2;
  }

  [[nodiscard]] __host__ __device__ bool IsMixed() const noexcept {
    return expert_k2 != nullptr && expert_word_offsets != nullptr;
  }
};

/// Tile of column block b and row tile a in front order, for A row tiles,
/// B column blocks and decode split S.
__host__ __device__ inline std::size_t Exl3FrontTile(
    std::size_t b, std::size_t a, std::size_t A, std::size_t B, std::size_t S) {
  const std::size_t span = A / S;
  const std::size_t s = a / span;
  const std::size_t a2 = a % span;
  return ((a2 / 4) * S * (B / 8) + s * (B / 8) + b / 8) * 32 + (b % 8) * 4 +
         a2 % 4;
}

/// Split-K factor chosen by GEMVs for shape (in, out). Depends on shape only
/// (independent of k2!), so mixed-width experts share the same `front` layout.
[[nodiscard]] int Exl3DecodeSplits(std::uint32_t in, std::uint32_t out,
                                   bool experts);

struct Exl3Scratch {
  __half* xh{nullptr};
  std::size_t xh_elems{0};
  float* partial{nullptr};
  std::size_t partial_elems{0};
  unsigned* done{nullptr};
  std::size_t done_elems{0};
};

inline constexpr std::uint32_t kExl3GemvRows = 8;
inline constexpr std::uint32_t kExl3GemvWideRows = 64;

/// Optional input/output modifiers for Exl3Linear and Exl3Job.
struct Exl3LinearIO {
  const std::uint16_t* x_bf16{nullptr};  ///< Read BF16 bits instead of float* x
  std::uint16_t* y_bf16{nullptr};        ///< Write BF16 bits instead of float* y
  bool clamped_relu2_input{false};       ///< Apply clamped_relu2(x, 16) before * suh
  bool clamped_relu2_output{false};      ///< Apply clamped_relu2(y, 16) before store
};

/// y[r][0, out) for `rows` rows (supports uniform or mixed-expert `w`).
[[nodiscard]] bool Exl3Linear(const Exl3Weights& w, const float* x,
                              std::uint32_t ldx, std::uint32_t x_div,
                              const std::int32_t* ids, float* y,
                              std::uint32_t ldy, std::uint32_t rows,
                              const Exl3Scratch& scratch, hipStream_t stream,
                              const Exl3LinearIO& io = {});

struct Exl3Job {
  Exl3Weights w;
  const float* x{nullptr};
  std::uint32_t ldx{0};
  std::uint32_t x_div{1};
  const std::int32_t* ids{nullptr};
  float* y{nullptr};
  std::uint32_t ldy{0};
  std::uint32_t rows{1};
  Exl3LinearIO io{};
};
inline constexpr int kExl3GroupJobs = 6;

[[nodiscard]] bool Exl3LinearGroup(const Exl3Job* jobs, int count,
                                   const Exl3Scratch& scratch,
                                   hipStream_t stream);

inline constexpr std::uint32_t kExl3GemmRows = 128;
inline constexpr std::uint32_t kExl3TransformedGemmRows = 128;

struct Exl3GemmRoute {
  const std::int32_t* tiles{nullptr};
  std::uint32_t n_tiles{0};
  const std::int32_t* bounds{nullptr};
  const std::int32_t* x_rows{nullptr};
  const std::int32_t* y_rows{nullptr};
};

struct Exl3GemmOut {
  const __half* x_half{nullptr};
  const std::uint16_t* x_bf16{nullptr};
  __half* y_half{nullptr};
  std::uint16_t* y_bf16{nullptr};
  bool fused_input{false};
  bool x_transformed{false};
  bool clamped_relu2_output{false};
  const __half* next_suh{nullptr};
};

[[nodiscard]] bool Exl3LinearGemm(
    const Exl3Weights& w, const float* x, std::uint32_t ldx,
    std::uint32_t x_div, const std::int32_t* ids, std::uint32_t x_rows,
    float* y, std::uint32_t ldy, std::uint32_t rows, const Exl3GemmRoute& route,
    const Exl3Scratch& scratch, hipStream_t stream,
    const Exl3GemmOut& out = {});

[[nodiscard]] inline std::size_t Exl3Q8Bytes(const Exl3Weights& w) {
  return static_cast<std::size_t>(w.out) * (w.in / 32) * 34;
}

/// Dequantizes expert `expert` of `w` into ggml Q8_0 rows ([out][in]).
[[nodiscard]] bool Exl3DequantizeQ8(const Exl3Weights& w, std::uint32_t expert,
                                    void* dst, hipStream_t stream);

/// Dequantizes expert `expert` of `w` into BF16 rows ([out][dst_stride]).
[[nodiscard]] bool Exl3DequantizeBf16(const Exl3Weights& w,
                                      std::uint32_t expert,
                                      std::uint16_t* dst_bf16,
                                      std::uint32_t dst_stride,
                                      hipStream_t stream);

/// Repacks one matrix's stored trellis tiles [in/16][out/16][8*k2] uint16 into
/// column-block-major or Exl3FrontTile order on the device.
void Exl3RepackOne(const std::uint16_t* src_trellis_d, std::uint32_t* dst_tiles,
                   std::uint32_t in, std::uint32_t out, int k2, int front,
                   hipStream_t stream);

}  // namespace gufo::ext::nemochonk_exl3::rocm

#endif  // NEMOCHONK_EXL3_ROCM_EXL3_HPP_
