// Scalar host reference of EXL3 mul1 linear tensors across integer and half-bit
// widths (k2 in {2,3,4,5,6,7,8,10,12,14,16}), plus 2-projection clamped_relu2
// Latent MoE reference.
#ifndef NEMOCHONK_EXL3_REFERENCE_HPP_
#define NEMOCHONK_EXL3_REFERENCE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::ext::nemochonk_exl3 {

/// Host view of one EXL3 linear: y = H(W^T H(x * suh)) * svh, where W is the
/// decoded [in, out] trellis matrix and H the 128-point Hadamard per block.
struct HostLinear {
  const std::uint16_t* trellis{nullptr};  ///< [in/16][out/16][8 * k2] uint16
  const std::uint16_t* suh{nullptr};      ///< [in] fp16
  const std::uint16_t* svh{nullptr};      ///< [out] fp16
  std::uint32_t in{0};
  std::uint32_t out{0};
  int k2{0};  ///< half-bit rate: round(2 * bpw)
};

/// All 65536 mul1 codebook values, indexed by 16-bit trellis state.
[[nodiscard]] const float* Mul1Table();

/// The 256 decoded fp16 values of one tile in row-major [16][16] order.
void DecodeTile(const std::uint16_t* tile, int k2, float out[256]);

/// The rotated-basis decoded matrix [in][out] (no transforms).
[[nodiscard]] std::vector<float> ReconstructInner(const HostLinear& w);

/// Full dequantized matrix M = diag(svh) H W^T H diag(suh) in [out][in] order.
[[nodiscard]] std::vector<float> ReconstructFullOutIn(const HostLinear& w);

/// In-place orthonormal 128-point Hadamard over each 128 block of `v`.
void Hadamard128(std::span<float> v);

/// Mistral 5 clamped ReLU^2 activation: relu(c * tanh(x / c))^2 with c = 16.
[[nodiscard]] float ClampedRelu2(float x, float clamp_scale = 16.0F) noexcept;

/// ExLlamaV3's activation path: x rounded to fp16, times suh (fp16),
/// Hadamard (fp32, rounded to fp16), decoded matvec in fp32, output
/// Hadamard and svh in fp32.
[[nodiscard]] std::vector<float> MatVec(const HostLinear& w,
                                        std::span<const float> x);

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_REFERENCE_HPP_
