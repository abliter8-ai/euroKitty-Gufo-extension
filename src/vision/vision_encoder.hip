#include "vision/vision_encoder.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "exl3/format.hpp"
#include "exl3/rocm/exl3.hpp"

namespace gufo::ext::nemochonk_exl3::vision {
namespace {

using Bf16 = hip_bfloat16;
using Bf16x16 = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr unsigned kHidden = 2048;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = kHidden / kHeads;  // 128
constexpr unsigned kFfn = 6144;
constexpr unsigned kLayers = 30;
constexpr unsigned kPatchDim = 3 * kPatchSize * kPatchSize;  // 588
constexpr unsigned kMergeDim = kHidden * kSpatialMerge * kSpatialMerge;  // 8192
constexpr unsigned kOut = kOutputWidth;  // 3072
constexpr unsigned kPairs = kHeadDim / 2;
constexpr unsigned kMaxPatchSide = kMaxImageSize / kPatchSize;  // 110
constexpr float kEps = 1e-5F;
constexpr unsigned kThreads = 256;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk_exl3 vision: ") + what +
                             ": " + hipGetErrorString(e));
  }
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

std::uint16_t ToBf16Bits(float x) {
  const auto bits = std::bit_cast<std::uint32_t>(x);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                    16);
}

float Bf16BitsToFloat(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

struct Buffer {
  void* data{nullptr};
  Buffer() = default;
  explicit Buffer(std::size_t bytes) {
    if (bytes != 0)
      Check(gufo::hip::AllocateDevice(&data, bytes), "scratch");
  }
  ~Buffer() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : data(std::exchange(o.data, nullptr)) {}
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(data, o.data);
    return *this;
  }
  template<class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data);
  }
};

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}
__device__ __forceinline__ float F(Bf16 x) {
  return static_cast<float>(x);
}

__device__ __forceinline__ unsigned Bf16BitsDev(float x) {
  const unsigned bits = __float_as_uint(x);
  const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
  return x != x ? (bits >> 16) | 0x40U : rounded;
}

__device__ __forceinline__ Bf16x16 LoadBf16x16(const std::uint16_t* p) {
  union {
    Bf16x16 h;
    uint4 u[2];
  } v;
  v.u[0] = *reinterpret_cast<const uint4*>(p);
  v.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return v.h;
}

/// Self-contained RDNA 3.5 BF16 WMMA GEMM:
/// Y[rows][out] = X[rows][in] @ W[out][in]^T (handles arbitrary `rows` and
/// non-multiple-of-16 `in` such as patch_conv's 588).
/// 8 waves/CTA: 4 N-tiles (64 cols) x 2 M-tiles (32 rows), K-step = 32.
__global__ void __launch_bounds__(256)
    WmmaBf16GemmKernel(const std::uint16_t* __restrict__ w,
                       const std::uint16_t* __restrict__ x,
                       std::uint16_t* __restrict__ y, unsigned rows,
                       unsigned out, unsigned in) {
  constexpr unsigned kStep = 32;
  constexpr unsigned kPitch = kStep + 8;  // 16-byte aligned, bank-conflict-free
  __shared__ __align__(16) std::uint16_t ws[64][kPitch];
  __shared__ __align__(16) std::uint16_t xs[32][kPitch];

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned wave = tid >> 5U;
  const unsigned wr = wave & 3U;   // 0..3 -> 64 N cols
  const unsigned wc = wave >> 2U;  // 0..1 -> 32 M rows
  const unsigned sub = lane & 15U;
  const unsigned half = lane >> 4U;

  const unsigned n_base = blockIdx.x * 64U;
  const unsigned m_base = blockIdx.y * 32U;

  Float8 acc = {};
  for (unsigned k0 = 0; k0 < in; k0 += kStep) {
    // 256 threads load 64 x 32 = 2048 elements of W (8/thread)
    for (unsigned idx = tid; idx < 64U * kStep; idx += 256U) {
      const unsigned r = idx / kStep;
      const unsigned c = idx % kStep;
      const unsigned gn = n_base + r;
      const unsigned gk = k0 + c;
      ws[r][c] = (gn < out && gk < in)
                     ? w[static_cast<std::size_t>(gn) * in + gk]
                     : std::uint16_t{0};
    }
    // 256 threads load 32 x 32 = 1024 elements of X (4/thread)
    for (unsigned idx = tid; idx < 32U * kStep; idx += 256U) {
      const unsigned r = idx / kStep;
      const unsigned c = idx % kStep;
      const unsigned gm = m_base + r;
      const unsigned gk = k0 + c;
      xs[r][c] = (gm < rows && gk < in)
                     ? x[static_cast<std::size_t>(gm) * in + gk]
                     : std::uint16_t{0};
    }
    __syncthreads();

#pragma unroll
    for (unsigned s = 0; s < 2U; ++s) {
      const Bf16x16 af = LoadBf16x16(&ws[wr * 16U + sub][s * 16U]);
      const Bf16x16 bf = LoadBf16x16(&xs[wc * 16U + sub][s * 16U]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
    }
    __syncthreads();
  }

  const unsigned gm = m_base + wc * 16U + sub;
  if (gm < rows) {
#pragma unroll
    for (unsigned i = 0; i < 8U; ++i) {
      const unsigned gn = n_base + wr * 16U + 2U * i + half;
      if (gn < out) {
        y[static_cast<std::size_t>(gm) * out + gn] =
            static_cast<std::uint16_t>(Bf16BitsDev(acc[i]));
      }
    }
  }
}

__device__ float BlockSum(float v, float* scratch) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_xor(v, o, 32);
  const unsigned wave = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  if (lane == 0)
    scratch[wave] = v;
  __syncthreads();
  float s = 0.0F;
  for (unsigned w = 0; w < kThreads / 32; ++w)
    s += scratch[w];
  __syncthreads();
  return s;
}

__global__ void Patchify(const float* chw, Bf16* patches, unsigned width,
                         unsigned height, unsigned grid_w, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kPatchDim)
    return;
  const unsigned patch = static_cast<unsigned>(i / kPatchDim);
  const unsigned e = static_cast<unsigned>(i % kPatchDim);
  const unsigned ch = e / (kPatchSize * kPatchSize);
  const unsigned py = e / kPatchSize % kPatchSize;
  const unsigned px = e % kPatchSize;
  const unsigned y = patch / grid_w * kPatchSize + py;
  const unsigned x = patch % grid_w * kPatchSize + px;
  patches[i] = Bf16(chw[(std::size_t{ch} * height + y) * width + x]);
}

__global__ void RmsNorm(const Bf16* x, const float* w, Bf16* out,
                        unsigned width) {
  __shared__ float scratch[kThreads / 32];
  const Bf16* row = x + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float v = F(row[j]);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

__global__ void QkvRope(const Bf16* qkv, const float2* rope_rows,
                        const float2* rope_cols, Bf16* q, Bf16* k, Bf16* vt,
                        unsigned count, unsigned padded, unsigned grid_w) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * (kHidden / 2))
    return;
  const unsigned token = static_cast<unsigned>(i / (kHidden / 2));
  const unsigned pair_all = static_cast<unsigned>(i % (kHidden / 2));
  const unsigned head = pair_all / kPairs;
  const unsigned pair = pair_all % kPairs;
  const unsigned r = token / grid_w;
  const unsigned c = token % grid_w;
  const float2 cs = pair < kPairs / 2
                        ? rope_rows[r * (kPairs / 2) + pair]
                        : rope_cols[c * (kPairs / 2) + (pair - kPairs / 2)];
  const Bf16* row = qkv + std::size_t{token} * 3 * kHidden;
  const unsigned d = head * kHeadDim + 2 * pair;
  const float q0 = F(row[d]), q1 = F(row[d + 1]);
  const float k0 = F(row[kHidden + d]), k1 = F(row[kHidden + d + 1]);
  const std::size_t t =
      (std::size_t{head} * padded + token) * kHeadDim + 2 * pair;
  q[t] = Bf16(q0 * cs.x - q1 * cs.y);
  q[t + 1] = Bf16(q0 * cs.y + q1 * cs.x);
  k[t] = Bf16(k0 * cs.x - k1 * cs.y);
  k[t + 1] = Bf16(k0 * cs.y + k1 * cs.x);
  const std::size_t v0 = (std::size_t{head} * kHeadDim + 2 * pair) * padded;
  vt[v0 + token] = row[2 * kHidden + d];
  vt[v0 + padded + token] = row[2 * kHidden + d + 1];
}

constexpr unsigned kDimSteps = kHeadDim / 16;
constexpr unsigned kAttnWaves = 8;
constexpr unsigned kAttnQueries = 16 * kAttnWaves;
constexpr unsigned kKeyTile = 32;

__device__ __forceinline__ Bf16x16 LoadBf16x16Obj(const Bf16* p) {
  return LoadBf16x16(reinterpret_cast<const std::uint16_t*>(p));
}

__global__ void __launch_bounds__(32 * kAttnWaves)
    Attention(const Bf16* q, const Bf16* k, const Bf16* vt, Bf16* out,
              unsigned count, unsigned padded) {
  constexpr float kLog2e = 1.4426950408889634F;
  const float c = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  constexpr unsigned kBlocks = kKeyTile / 16;
  constexpr unsigned kKPitch = kHeadDim + 8;
  constexpr unsigned kVPitch = kKeyTile + 8;
  __shared__ __align__(16) Bf16 k_lds[kKeyTile][kKPitch];
  __shared__ __align__(16) Bf16 v_lds[kHeadDim][kVPitch];
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned head = blockIdx.y;
  const unsigned q0 = (blockIdx.x * kAttnWaves + wave) * 16;
  const unsigned row = lane % 16;
  const unsigned half = lane / 16;
  const Bf16* qh = q + std::size_t{head} * padded * kHeadDim;
  const Bf16* kh = k + std::size_t{head} * padded * kHeadDim;
  const Bf16* vh = vt + std::size_t{head} * kHeadDim * padded;
  Bf16x16 query[kDimSteps];
#pragma unroll
  for (unsigned s = 0; s < kDimSteps; ++s)
    query[s] = LoadBf16x16Obj(qh + std::size_t{q0 + row} * kHeadDim + s * 16);
  Float8 acc[kDimSteps] = {};
  float m = -INFINITY, l = 0.0F;
  for (unsigned key0 = 0; key0 < count; key0 += kKeyTile) {
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kKeyTile * kHeadDim / 8;
         i += 32 * kAttnWaves) {
      const unsigned kr = i / (kHeadDim / 8);
      const unsigned kc = i % (kHeadDim / 8) * 8;
      *reinterpret_cast<uint4*>(&k_lds[kr][kc]) =
          *reinterpret_cast<const uint4*>(kh +
                                          std::size_t{key0 + kr} * kHeadDim +
                                          kc);
      const unsigned vr = i / (kKeyTile / 8);
      const unsigned vc = i % (kKeyTile / 8) * 8;
      *reinterpret_cast<uint4*>(&v_lds[vr][vc]) =
          *reinterpret_cast<const uint4*>(vh + std::size_t{vr} * padded +
                                          key0 + vc);
    }
    __syncthreads();
    Float8 score[kBlocks] = {};
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned s = 0; s < kDimSteps; ++s)
        score[b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16Obj(&k_lds[b * 16 + row][s * 16]), query[s], score[b]);
    }
    float maximum = -INFINITY;
    const bool tail = key0 + kKeyTile > count;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        if (tail && key0 + b * 16 + 2 * i + half >= count)
          score[b][i] = -INFINITY;
        maximum = fmaxf(maximum, score[b][i]);
      }
    }
    maximum = fmaxf(maximum, __shfl_xor(maximum, 16, 32));
    const float next = fmaxf(m, maximum);
    const float alpha = exp2f((m - next) * c);
    const float shift = next * c;
    float sum = 0.0F;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
      unsigned mine[4];
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const float p0 = exp2f(fmaf(score[b][2 * t], c, -shift));
        const float p1 = exp2f(fmaf(score[b][2 * t + 1], c, -shift));
        sum += p0;
        sum += p1;
        mine[t] = Bf16BitsDev(p0) | (Bf16BitsDev(p1) << 16);
      }
      union {
        Bf16x16 h;
        unsigned u[8];
      } probs;
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const unsigned other = __builtin_amdgcn_permlanex16(
            mine[t], mine[t], 0x76543210, 0xfedcba98, false, false);
        const unsigned even = half == 0 ? mine[t] : other;
        const unsigned odd = half == 0 ? other : mine[t];
        probs.u[2 * t] = __builtin_amdgcn_perm(odd, even, 0x05040100);
        probs.u[2 * t + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302);
      }
#pragma unroll
      for (unsigned d = 0; d < kDimSteps; ++d) {
        if (b == 0) {
#pragma unroll
          for (unsigned i = 0; i < 8; ++i)
            acc[d][i] *= alpha;
        }
        acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16Obj(&v_lds[d * 16 + row][b * 16]), probs.h, acc[d]);
      }
    }
    sum += __shfl_xor(sum, 16, 32);
    l = l * alpha + sum;
    m = next;
  }
  const unsigned token = q0 + row;
  if (token >= count)
    return;
  const float inv = 1.0F / l;
  Bf16* const o = out + std::size_t{token} * kHidden + head * kHeadDim;
#pragma unroll
  for (unsigned c = 0; c < kDimSteps; ++c) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      o[c * 16 + 2 * i + half] = Bf16(acc[c][i] * inv);
  }
}

__global__ void AddRmsNorm(Bf16* x, const Bf16* r, const float* w, Bf16* out,
                           unsigned width) {
  __shared__ float scratch[kThreads / 32];
  Bf16* row = x + std::size_t{blockIdx.x} * width;
  const Bf16* res = r + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const Bf16 h = Bf16(F(row[j]) + F(res[j]));
    row[j] = h;
    const float v = F(h);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

__global__ void SiluMul(const Bf16* gu, Bf16* out, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kFfn)
    return;
  const std::size_t t = i / kFfn;
  const std::size_t j = i % kFfn;
  const float g = F(gu[t * 2 * kFfn + j]);
  const float u = F(gu[t * 2 * kFfn + kFfn + j]);
  out[i] = Bf16(g / (1.0F + expf(-g)) * u);
}

__global__ void Merge(const Bf16* x, Bf16* out, unsigned grid_w,
                      unsigned merged_w, unsigned merged) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{merged} * kMergeDim)
    return;
  const unsigned token = static_cast<unsigned>(i / kMergeDim);
  const unsigned col = static_cast<unsigned>(i % kMergeDim);
  const unsigned d = col / 4;
  const unsigned tap = col % 4;
  const unsigned y = token / merged_w * 2 + tap / 2;
  const unsigned x0 = token % merged_w * 2 + tap % 2;
  out[i] = x[(std::size_t{y} * grid_w + x0) * kHidden + d];
}

__global__ void GeluTanh(Bf16* x, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float v = F(x[i]);
  const float inner = 0.7978845608028654F * (v + 0.044715F * v * v * v);
  x[i] = Bf16(0.5F * v * (1.0F + tanhf(inner)));
}

__global__ void Widen(const Bf16* x, float* out, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = F(x[i]);
}

struct Scratch {
  unsigned count;
  unsigned merged;
  unsigned padded;
  std::size_t pixels, hidden, norm, wide, qkv_split, attn, merge;
  explicit Scratch(const ImageGrid& g)
      : count(static_cast<unsigned>(g.patches())),
        merged(static_cast<unsigned>(g.embeddings())),
        padded((count + kAttnQueries - 1) / kAttnQueries * kAttnQueries),
        pixels(std::size_t{3} * g.width() * g.height() * sizeof(float)),
        hidden(std::size_t{count} * kHidden * sizeof(Bf16)),
        norm(std::max(std::size_t{count} * kFfn,
                      std::size_t{merged} * kMergeDim) *
             sizeof(Bf16)),
        wide(std::max(std::size_t{count} * 2 * kFfn,
                      std::size_t{merged} * 2 * kOut) *
             sizeof(Bf16)),
        qkv_split(std::size_t{3} * kHeads * padded * kHeadDim * sizeof(Bf16)),
        attn(std::size_t{count} * kHidden * sizeof(Bf16)),
        merge(std::size_t{merged} * kHidden * sizeof(Bf16)) {}
  [[nodiscard]] std::size_t Bytes() const {
    return pixels + hidden + norm + wide + qkv_split + attn + merge;
  }
};

std::vector<float> ConvertToFloat(const PackTensor& t) {
  const std::size_t n = t.Elements();
  std::vector<float> out(n);
  if (t.dtype == DType::kF32) {
    std::memcpy(out.data(), t.data, n * 4);
  } else if (t.dtype == DType::kBF16) {
    const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = Bf16BitsToFloat(p[i]);
  } else if (t.dtype == DType::kF16) {
    const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = HalfToFloat(p[i]);
  } else {
    throw std::runtime_error("unsupported vision float tensor dtype on " +
                             t.name);
  }
  return out;
}

std::vector<std::uint16_t> ConvertToBf16(const PackTensor& t) {
  const std::size_t n = t.Elements();
  std::vector<std::uint16_t> out(n);
  if (t.dtype == DType::kBF16) {
    std::memcpy(out.data(), t.data, n * 2);
  } else if (t.dtype == DType::kF16) {
    const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = ToBf16Bits(HalfToFloat(p[i]));
  } else if (t.dtype == DType::kF32) {
    const auto* p = reinterpret_cast<const float*>(t.data);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = ToBf16Bits(p[i]);
  } else {
    throw std::runtime_error("unsupported vision BF16 tensor dtype on " +
                             t.name);
  }
  return out;
}

}  // namespace

struct VisionEncoder::Impl {
  std::shared_ptr<const Pack> pack;
  std::unique_ptr<core::GgufReader> reader;
  std::string identity;
  std::mutex upload_mutex;
  bool uploaded{false};
  std::size_t bytes{0};

  struct Layer {
    const Bf16* qkv{nullptr};      // [6144][2048]
    const Bf16* wo{nullptr};       // [2048][2048]
    const Bf16* gate_up{nullptr};  // [12288][2048]
    const Bf16* down{nullptr};     // [2048][6144]
    const float* ln1{nullptr};
    const float* ln2{nullptr};
  };
  std::vector<Layer> layers;
  const Bf16* patch{nullptr};
  const float* ln_pre{nullptr};
  const float* pre_mm_norm{nullptr};
  const Bf16* merger{nullptr};
  const Bf16* w_in{nullptr};
  const Bf16* w_out{nullptr};
  const float2* rope_rows{nullptr};
  const float2* rope_cols{nullptr};
  std::vector<void*> allocations;

  ~Impl() {
    for (void* p : allocations)
      (void)hipFree(p);
  }

  void* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(gufo::hip::AllocateDevice(&p, n), "weights");
    allocations.push_back(p);
    bytes += n;
    return p;
  }

  void UploadRope() {
    std::vector<float> freqs(kPairs);
    for (unsigned m = 0; m < kPairs; ++m)
      freqs[m] = 1.0F / std::pow(10000.0F, static_cast<float>(2 * m) /
                                               static_cast<float>(kHeadDim));
    std::vector<float2> rows(kMaxPatchSide * (kPairs / 2)),
        cols(kMaxPatchSide * (kPairs / 2));
    for (unsigned p = 0; p < kMaxPatchSide; ++p) {
      for (unsigned j = 0; j < kPairs / 2; ++j) {
        const float ar = static_cast<float>(p) * freqs[2 * j];
        const float ac = static_cast<float>(p) * freqs[2 * j + 1];
        rows[p * (kPairs / 2) + j] = {std::cos(ar), std::sin(ar)};
        cols[p * (kPairs / 2) + j] = {std::cos(ac), std::sin(ac)};
      }
    }
    void* r = Alloc(rows.size() * sizeof(float2));
    void* c = Alloc(cols.size() * sizeof(float2));
    Check(hipMemcpy(r, rows.data(), rows.size() * sizeof(float2),
                    hipMemcpyHostToDevice),
          "rope rows");
    Check(hipMemcpy(c, cols.data(), cols.size() * sizeof(float2),
                    hipMemcpyHostToDevice),
          "rope cols");
    rope_rows = static_cast<const float2*>(r);
    rope_cols = static_cast<const float2*>(c);
  }

  void DequantPackLinearInto(const PackLinearView& v,
                             std::uint16_t* dst_bf16) {
    if (!v.is_exl3) {
      const auto host_bf16 = ConvertToBf16(*v.weight);
      Check(hipMemcpy(dst_bf16, host_bf16.data(), host_bf16.size() * 2,
                      hipMemcpyHostToDevice),
            "upload bf16 vision linear");
      return;
    }
    std::vector<std::uint8_t> h_raw(v.trellis->size_bytes);
    std::vector<std::uint8_t> h_suh(v.suh->size_bytes);
    std::vector<std::uint8_t> h_svh(v.svh->size_bytes);
    std::memcpy(h_raw.data(), v.trellis->data, h_raw.size());
    std::memcpy(h_suh.data(), v.suh->data, h_suh.size());
    std::memcpy(h_svh.data(), v.svh->data, h_svh.size());
    Buffer d_raw(v.trellis->size_bytes + 4096U);
    Buffer d_tiles(v.trellis->size_bytes + 4096U);
    Buffer d_suh(v.suh->size_bytes + 4096U);
    Buffer d_svh(v.svh->size_bytes + 4096U);
    Check(hipMemcpy(d_raw.data, h_raw.data(), h_raw.size(),
                    hipMemcpyHostToDevice),
          "upload vision trellis");
    Check(hipMemcpy(d_suh.data, h_suh.data(), h_suh.size(),
                    hipMemcpyHostToDevice),
          "upload vision suh");
    Check(hipMemcpy(d_svh.data, h_svh.data(), h_svh.size(),
                    hipMemcpyHostToDevice),
          "upload vision svh");
    const int front = rocm::Exl3DecodeSplits(v.in, v.out, false);
    rocm::Exl3RepackOne(d_raw.As<std::uint16_t>(), d_tiles.As<std::uint32_t>(),
                        v.in, v.out, v.k2, front, nullptr);
    rocm::Exl3Weights w{};
    w.tiles = d_tiles.As<std::uint32_t>();
    w.suh = d_suh.As<__half>();
    w.svh = d_svh.As<__half>();
    w.in = v.in;
    w.out = v.out;
    w.experts = 1;
    w.k2 = v.k2;
    w.front = front;
    if (!rocm::Exl3DequantizeBf16(w, 0, dst_bf16, v.in, nullptr)) {
      throw std::runtime_error("Exl3DequantizeBf16 failed on vision linear");
    }
    Check(hipDeviceSynchronize(), "vision exl3 dequant");
  }

  const Bf16* UploadPackConcat(std::initializer_list<std::string> stems,
                               std::uint32_t in, std::uint32_t each_out) {
    const std::size_t total_elems =
        stems.size() * static_cast<std::size_t>(each_out) * in;
    auto* dst = static_cast<std::uint16_t*>(Alloc(total_elems * 2));
    std::size_t off = 0;
    std::string err;
    for (const auto& s : stems) {
      PackLinearView v{};
      if (!pack->FindLinear(s, in, each_out, &v, &err))
        throw std::runtime_error("vision pack linear: " + err);
      DequantPackLinearInto(v, dst + off);
      off += static_cast<std::size_t>(each_out) * in;
    }
    return reinterpret_cast<const Bf16*>(dst);
  }

  const Bf16* UploadPackRawBf16(std::string_view name, std::size_t expected) {
    const auto* t = pack->Find(name);
    if (t == nullptr || t->Elements() != expected)
      throw std::runtime_error("missing or mis-sized vision tensor " +
                               std::string(name));
    const auto host = ConvertToBf16(*t);
    void* dst = Alloc(host.size() * 2);
    Check(hipMemcpy(dst, host.data(), host.size() * 2, hipMemcpyHostToDevice),
          "upload raw bf16");
    return static_cast<const Bf16*>(dst);
  }

  const float* UploadPackNormF32(std::string_view name, std::size_t expected) {
    const auto* t = pack->Find(name);
    if (t == nullptr || t->Elements() != expected)
      throw std::runtime_error("missing or mis-sized vision norm " +
                               std::string(name));
    const auto host = ConvertToFloat(*t);
    void* dst = Alloc(host.size() * 4);
    Check(hipMemcpy(dst, host.data(), host.size() * 4, hipMemcpyHostToDevice),
          "upload vision norm");
    return static_cast<const float*>(dst);
  }

  const Bf16* UploadGgufBf16(std::initializer_list<std::string> names) {
    std::size_t n = 0;
    for (const auto& name : names)
      n += reader->FindTensor(name)->ElementCount() * 2;
    auto* dst = static_cast<std::uint8_t*>(Alloc(n));
    std::size_t at = 0;
    for (const auto& name : names) {
      const auto* t = reader->FindTensor(name);
      const std::size_t b = t->ElementCount() * 2;
      std::vector<std::uint8_t> h(b);
      std::memcpy(h.data(), t->data, b);
      Check(hipMemcpy(dst + at, h.data(), b, hipMemcpyHostToDevice),
            "upload gguf bf16");
      at += b;
    }
    return reinterpret_cast<const Bf16*>(dst);
  }

  const Bf16* NarrowGgufF32(const std::string& name) {
    const auto* t = reader->FindTensor(name);
    const auto* src = static_cast<const float*>(t->data);
    std::vector<std::uint16_t> b(t->ElementCount());
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = ToBf16Bits(src[i]);
    void* dst = Alloc(b.size() * 2);
    Check(hipMemcpy(dst, b.data(), b.size() * 2, hipMemcpyHostToDevice),
          "narrow gguf f32");
    return static_cast<const Bf16*>(dst);
  }

  const float* UploadGgufF32(const std::string& name) {
    const auto* t = reader->FindTensor(name);
    const std::size_t b = t->ElementCount() * 4;
    std::vector<std::uint8_t> h(b);
    std::memcpy(h.data(), t->data, b);
    void* dst = Alloc(b);
    Check(hipMemcpy(dst, h.data(), b, hipMemcpyHostToDevice), "upload gguf f32");
    return static_cast<const float*>(dst);
  }

  void Upload() {
    const std::lock_guard lock(upload_mutex);
    if (uploaded)
      return;
    layers.reserve(kLayers);
    if (pack != nullptr) {
      for (unsigned il = 0; il < kLayers; ++il) {
        const std::string p =
            "model.vision_tower.layers." + std::to_string(il) + ".";
        Layer L{};
        L.qkv = UploadPackConcat({p + "attention.q_proj", p + "attention.k_proj",
                                  p + "attention.v_proj"},
                                 kHidden, kHidden);
        L.wo = UploadPackConcat({p + "attention.o_proj"}, kHidden, kHidden);
        L.gate_up = UploadPackConcat(
            {p + "feed_forward.w1", p + "feed_forward.w3"}, kHidden, kFfn);
        L.down = UploadPackConcat({p + "feed_forward.w2"}, kFfn, kHidden);
        L.ln1 = UploadPackNormF32(p + "attention_norm.weight", kHidden);
        L.ln2 = UploadPackNormF32(p + "ffn_norm.weight", kHidden);
        layers.push_back(L);
      }
      patch = UploadPackRawBf16("model.vision_tower.patch_conv.weight",
                                static_cast<std::size_t>(kHidden) * kPatchDim);
      ln_pre = UploadPackNormF32("model.vision_tower.ln_pre.weight", kHidden);
      pre_mm_norm = UploadPackNormF32(
          "model.multi_modal_projector.pre_mm_projector_norm.weight", kHidden);
      merger = UploadPackRawBf16("model.multi_modal_projector.patch_merger.weight",
                                 static_cast<std::size_t>(kHidden) * kMergeDim);
      w_in = UploadPackConcat({"model.multi_modal_projector.w_in"}, kHidden,
                              kOut);
      w_out =
          UploadPackConcat({"model.multi_modal_projector.w_out"}, kOut, kOut);
      pack->ReleasePageCache();
    } else {
      for (unsigned il = 0; il < kLayers; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        Layer L{};
        L.qkv = UploadGgufBf16({p + "attn_q.weight", p + "attn_k.weight",
                                p + "attn_v.weight"});
        L.wo = UploadGgufBf16({p + "attn_out.weight"});
        L.gate_up =
            UploadGgufBf16({p + "ffn_gate.weight", p + "ffn_up.weight"});
        L.down = UploadGgufBf16({p + "ffn_down.weight"});
        L.ln1 = UploadGgufF32(p + "ln1.weight");
        L.ln2 = UploadGgufF32(p + "ln2.weight");
        layers.push_back(L);
      }
      patch = NarrowGgufF32("v.patch_embd.weight");
      ln_pre = UploadGgufF32("v.pre_ln.weight");
      pre_mm_norm = UploadGgufF32("mm.input_norm.weight");
      merger = NarrowGgufF32("mm.patch_merger.weight");
      w_in = UploadGgufBf16({"mm.1.weight"});
      w_out = UploadGgufBf16({"mm.2.weight"});
    }
    UploadRope();
    uploaded = true;
  }

  static void Gemm(const Bf16* w, const Bf16* x, Bf16* y, unsigned rows,
                   unsigned out, unsigned in, hipStream_t stream) {
    if (rows == 0 || out == 0)
      return;
    const dim3 grid((out + 63U) / 64U, (rows + 31U) / 32U);
    WmmaBf16GemmKernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const std::uint16_t*>(w),
        reinterpret_cast<const std::uint16_t*>(x),
        reinterpret_cast<std::uint16_t*>(y), rows, out, in);
  }
};

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VisionEncoder::~VisionEncoder() = default;

std::unique_ptr<VisionEncoder> VisionEncoder::OpenFromPack(
    std::shared_ptr<const Pack> pack, std::string* error) {
  if (pack == nullptr)
    return nullptr;
  if (pack->Find("model.vision_tower.patch_conv.weight") == nullptr ||
      pack->Find("model.multi_modal_projector.patch_merger.weight") ==
          nullptr) {
    return nullptr;
  }
  std::string why;
  PackLinearView v{};
  for (unsigned il = 0; il < kLayers; ++il) {
    const std::string p =
        "model.vision_tower.layers." + std::to_string(il) + ".";
    if (!pack->FindLinear(p + "attention.q_proj", kHidden, kHidden, &v, &why) ||
        !pack->FindLinear(p + "attention.k_proj", kHidden, kHidden, &v, &why) ||
        !pack->FindLinear(p + "attention.v_proj", kHidden, kHidden, &v, &why) ||
        !pack->FindLinear(p + "attention.o_proj", kHidden, kHidden, &v, &why) ||
        !pack->FindLinear(p + "feed_forward.w1", kHidden, kFfn, &v, &why) ||
        !pack->FindLinear(p + "feed_forward.w3", kHidden, kFfn, &v, &why) ||
        !pack->FindLinear(p + "feed_forward.w2", kFfn, kHidden, &v, &why)) {
      if (error != nullptr)
        *error = why;
      return nullptr;
    }
  }
  if (!pack->FindLinear("model.multi_modal_projector.w_in", kHidden, kOut, &v,
                        &why) ||
      !pack->FindLinear("model.multi_modal_projector.w_out", kOut, kOut, &v,
                        &why)) {
    if (error != nullptr)
      *error = why;
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->pack = std::move(pack);
  impl->identity = "pack-exl3:" + impl->pack->Identity();
  return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

std::unique_ptr<VisionEncoder> VisionEncoder::OpenFromGguf(
    const std::string& path, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = why;
    return std::unique_ptr<VisionEncoder>();
  };
  auto impl = std::make_unique<Impl>();
  std::string why;
  impl->reader = core::GgufReader::OpenFile(path, &why);
  if (!impl->reader)
    return fail("cannot open " + path + ": " + why);
  const auto& r = *impl->reader;
  if (r.GetMetadataString("general.architecture") != "clip" ||
      r.GetMetadataString("clip.projector_type") != "pixtral" ||
      r.GetMetadataBool("clip.has_vision_encoder") != true) {
    return fail(path + " is not a Pixtral vision projector GGUF");
  }
  impl->identity = "gguf:" + core::GgufIdentityHex(r);
  return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

void VisionEncoder::Upload() {
  impl_->Upload();
}

bool VisionEncoder::is_uploaded() const noexcept {
  return impl_->uploaded;
}

std::size_t VisionEncoder::resident_bytes() const noexcept {
  return impl_->bytes;
}

const std::string& VisionEncoder::identity() const {
  return impl_->identity;
}

std::size_t VisionEncoder::ScratchBytes(const ImageGrid& grid) {
  return Scratch(grid).Bytes();
}

void VisionEncoder::Encode(std::span<const float> pixels, const ImageGrid& grid,
                           float* out, hipStream_t stream) {
  if (grid.cols <= 0 || grid.rows <= 0 || grid.cols > kMaxGridSide ||
      grid.rows > kMaxGridSide ||
      pixels.size() !=
          std::size_t{3} * static_cast<std::size_t>(grid.width()) *
              static_cast<std::size_t>(grid.height())) {
    throw std::invalid_argument(
        "nemochonk_exl3 vision: pixels do not match grid");
  }
  impl_->Upload();
  Impl& im = *impl_;
  const Scratch sz(grid);
  const unsigned n = sz.count;
  const unsigned merged = sz.merged;
  const unsigned padded = sz.padded;
  const unsigned grid_w = static_cast<unsigned>(grid.cols) * kSpatialMerge;
  Buffer px(sz.pixels), hidden(sz.hidden), norm(sz.norm), wide(sz.wide),
      split(sz.qkv_split), attn(sz.attn), merge(sz.merge);
  Check(hipMemcpyAsync(px.data, pixels.data(), sz.pixels,
                       hipMemcpyHostToDevice, stream),
        "pixels");
  Check(hipMemsetAsync(split.data, 0, sz.qkv_split, stream), "split");
  auto* const h = hidden.As<Bf16>();
  auto* const nb = norm.As<Bf16>();
  auto* const wb = wide.As<Bf16>();
  auto* const ab = attn.As<Bf16>();
  auto* const q = split.As<Bf16>();
  auto* const k = q + std::size_t{kHeads} * padded * kHeadDim;
  auto* const vt = k + std::size_t{kHeads} * padded * kHeadDim;

  Patchify<<<Blocks(std::size_t{n} * kPatchDim), kThreads, 0, stream>>>(
      px.As<float>(), nb, static_cast<unsigned>(grid.width()),
      static_cast<unsigned>(grid.height()), grid_w, n);
  Impl::Gemm(im.patch, nb, ab, n, kHidden, kPatchDim, stream);
  RmsNorm<<<n, kThreads, 0, stream>>>(ab, im.ln_pre, h, kHidden);
  RmsNorm<<<n, kThreads, 0, stream>>>(h, im.layers.front().ln1, nb, kHidden);
  for (std::size_t il = 0; il < im.layers.size(); ++il) {
    const auto& L = im.layers[il];
    Impl::Gemm(L.qkv, nb, wb, n, 3 * kHidden, kHidden, stream);
    QkvRope<<<Blocks(std::size_t{n} * (kHidden / 2)), kThreads, 0, stream>>>(
        wb, im.rope_rows, im.rope_cols, q, k, vt, n, padded, grid_w);
    Attention<<<dim3(padded / kAttnQueries, kHeads), 32 * kAttnWaves, 0,
                stream>>>(q, k, vt, ab, n, padded);
    Impl::Gemm(L.wo, ab, nb, n, kHidden, kHidden, stream);
    AddRmsNorm<<<n, kThreads, 0, stream>>>(h, nb, L.ln2, nb, kHidden);
    Impl::Gemm(L.gate_up, nb, wb, n, 2 * kFfn, kHidden, stream);
    SiluMul<<<Blocks(std::size_t{n} * kFfn), kThreads, 0, stream>>>(wb, nb, n);
    Impl::Gemm(L.down, nb, ab, n, kHidden, kFfn, stream);
    const float* next = il + 1 < im.layers.size() ? im.layers[il + 1].ln1
                                                   : im.pre_mm_norm;
    AddRmsNorm<<<n, kThreads, 0, stream>>>(h, ab, next, nb, kHidden);
  }
  Merge<<<Blocks(std::size_t{merged} * kMergeDim), kThreads, 0, stream>>>(
      nb, ab, grid_w, static_cast<unsigned>(grid.cols), merged);
  Impl::Gemm(im.merger, ab, merge.As<Bf16>(), merged, kHidden, kMergeDim,
             stream);
  Impl::Gemm(im.w_in, merge.As<Bf16>(), wb, merged, kOut, kHidden, stream);
  GeluTanh<<<Blocks(std::size_t{merged} * kOut), kThreads, 0, stream>>>(
      wb, std::size_t{merged} * kOut);
  Bf16* const y = wb + std::size_t{merged} * kOut;
  Impl::Gemm(im.w_out, wb, y, merged, kOut, kOut, stream);
  Widen<<<Blocks(std::size_t{merged} * kOut), kThreads, 0, stream>>>(
      y, out, std::size_t{merged} * kOut);
  Check(hipGetLastError(), "encode");
  Check(hipStreamSynchronize(stream), "encode");
}

}  // namespace gufo::ext::nemochonk_exl3::vision
