// gfx1151 kernels for NemoChonk Nano 95B-A7B EXL3: 3-stream Wide Residual +
// RMSNorm, Gated DeltaProduct (GDP) scan, Sparse MQA + top-2048 DSA Lightning
// Indexer, lossless BF16 small-control GEMV/WMMA, optional Q8 dense prefill
// WMMA, mixed-expert route grouping + normed sum, Pixtral [IMG] row injection,
// and rank-R PEFT LoRA residuals.
//
// Adapted from Gufo / IP-573 NemoChonk kernels (MIT, gufo contributors).
#ifndef NEMOCHONK_EXL3_KERNELS_HPP_
#define NEMOCHONK_EXL3_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::ext::nemochonk_exl3::kernels {

using u32 = unsigned int;
using u16 = unsigned short;
using u8 = unsigned char;
using i64 = long long;
using f4 = float __attribute__((ext_vector_type(4)));
using f8 = float __attribute__((ext_vector_type(8)));
using i32x4 = int __attribute__((__vector_size__(16)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using s16x16 = short __attribute__((__vector_size__(32)));

#define NX_UNROLL _Pragma("unroll")
#define NX_DEV __device__ __forceinline__
#define NX_KERNEL(threads) __launch_bounds__(threads) __global__ void

inline constexpr int D = 3072;
inline constexpr int VOCAB = 262144;
// Gated DeltaProduct
inline constexpr int GH = 24, KD = 128, VD = 64, HP = 3;
inline constexpr int QKV = GH * (KD * (1 + HP) + VD * HP);  // 16896
inline constexpr int GOUT = GH * VD;                        // 1536
inline constexpr int GCTL = GH * (1 + HP);                  // 96 (decay + beta)
inline constexpr int GIN = QKV + GOUT + GCTL;               // 18528
inline constexpr int SLOTS = 5, RING = 8, MAXROWS = 8;
// Sparse MQA + DSA Lightning Indexer
inline constexpr int QH = 16, HD = 256, IH = 4, ID = 128, SEL = 2048;
inline constexpr int PK = QH * HD;          // 4096
inline constexpr int PV = PK + HD;          // 4352
inline constexpr int PIK = PV + HD;         // 4608
inline constexpr int PIW = PIK + ID;        // 4736
inline constexpr int PIQ = PIW + 32;        // 4768
inline constexpr int PN = PIQ + IH * ID;    // 5280
// Latent MoE
inline constexpr int NE = 512, TOPK = 10, LAT = 768, EH = 4096;
inline constexpr int ROW_GAP = 128;

NX_DEV float f_of(u32 b) { return __uint_as_float(b); }
NX_DEV float bf(u16 b) { return __uint_as_float(static_cast<u32>(b) << 16); }
NX_DEV u16 to_bf(float f) {
  const u32 u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<u16>((u >> 16) | 0x40U);
  return static_cast<u16>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
NX_DEV f4 bf4(const u16* p) {
  const uint2 v = *reinterpret_cast<const uint2*>(p);
  return f4{f_of(v.x << 16), f_of(v.x & 0xffff0000u), f_of(v.y << 16),
            f_of(v.y & 0xffff0000u)};
}
NX_DEV void put_bf4(u16* p, f4 v) {
  *reinterpret_cast<uint2*>(p) =
      uint2{static_cast<u32>(to_bf(v.x)) | (static_cast<u32>(to_bf(v.y)) << 16),
            static_cast<u32>(to_bf(v.z)) | (static_cast<u32>(to_bf(v.w)) << 16)};
}
NX_DEV float dot4(f4 a, f4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
template<int O>
NX_DEV float lane_xor(float v) {
  const int i = __float_as_int(v);
  if constexpr (O == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        i, i, 0x76543210u, 0xfedcba98u, false, false));
  } else {
    return __int_as_float(
        __builtin_amdgcn_update_dpp(i, i, 0x160 | O, 0xf, 0xf, false));
  }
}
NX_DEV float wave_sum(float v) {
  v += lane_xor<16>(v);
  v += lane_xor<8>(v);
  v += lane_xor<4>(v);
  v += lane_xor<2>(v);
  v += lane_xor<1>(v);
  return v;
}
NX_DEV float wave_max(float v) {
  v = fmaxf(v, lane_xor<16>(v));
  v = fmaxf(v, lane_xor<8>(v));
  v = fmaxf(v, lane_xor<4>(v));
  v = fmaxf(v, lane_xor<2>(v));
  return fmaxf(v, lane_xor<1>(v));
}
NX_DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
NX_DEV float clamp_relu2(float a) {
  const float q = expf(-fmaxf(a, 0.f) * .125f);
  const float h = 16.f * (1.f - q) / (1.f + q);
  return h * h;
}
NX_DEV int slot_of(int r) { return (r & 1) * 16 + (r >> 1); }

// ---- Lossless BF16 small-control / overlay linear (T <= 8 GEMV & T > 8 WMMA) ----
template<int F32_IN, int F32_OUT, int ACT>
NX_KERNEL(256)
k_bf16_gemv(const void* __restrict__ x, int xs, const u16* __restrict__ w,
            int N, int K, void* __restrict__ out, int os, int T) {
  // 8 waves/CTA, 1 row per wave (8 rows/CTA), K must be a multiple of 128.
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  const int t = blockIdx.y;
  if (row >= N || t >= T)
    return;
  const u16* wrow = w + static_cast<i64>(row) * K;
  float acc = 0.f;
  for (int c = lane * 4; c < K; c += 128) {
    const f4 wf = bf4(wrow + c);
    const f4 xf = F32_IN ? *reinterpret_cast<const f4*>(
                               static_cast<const float*>(x) +
                               static_cast<i64>(t) * xs + c)
                         : bf4(static_cast<const u16*>(x) +
                               static_cast<i64>(t) * xs + c);
    acc += dot4(wf, xf);
  }
  acc = wave_sum(acc);
  if (ACT)
    acc = clamp_relu2(acc);
  if (lane == 0) {
    if (F32_OUT) {
      static_cast<float*>(out)[static_cast<i64>(t) * os + row] = acc;
    } else {
      static_cast<u16*>(out)[static_cast<i64>(t) * os + row] = to_bf(acc);
    }
  }
}

template<int F32_IN, int F32_OUT, int ACT>
NX_KERNEL(256)
k_bf16_wmma(const void* __restrict__ x, int xs, const u16* __restrict__ w,
            int N, int K, void* __restrict__ out, int os, int T) {
  constexpr int kStep = 32;
  constexpr int kPitch = kStep + 8;
  __shared__ __align__(16) u16 ws[64][kPitch];
  __shared__ __align__(16) u16 xs_lds[32][kPitch];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int wr = wave & 3;
  const int wc = wave >> 2;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int n_base = blockIdx.x * 64;
  const int m_base = blockIdx.y * 32;

  f8 acc = {};
  for (int k0 = 0; k0 < K; k0 += kStep) {
    for (int idx = tid; idx < 64 * kStep; idx += 256) {
      const int r = idx / kStep;
      const int c = idx % kStep;
      const int gn = n_base + r;
      const int gk = k0 + c;
      ws[r][c] = (gn < N && gk < K) ? w[static_cast<i64>(gn) * K + gk] : u16{0};
    }
    for (int idx = tid; idx < 32 * kStep; idx += 256) {
      const int r = idx / kStep;
      const int c = idx % kStep;
      const int gm = m_base + r;
      const int gk = k0 + c;
      if (gm < T && gk < K) {
        xs_lds[r][c] =
            F32_IN ? to_bf(static_cast<const float*>(x)[static_cast<i64>(gm) * xs + gk])
                   : static_cast<const u16*>(x)[static_cast<i64>(gm) * xs + gk];
      } else {
        xs_lds[r][c] = u16{0};
      }
    }
    __syncthreads();
    NX_UNROLL
    for (int s = 0; s < 2; ++s) {
      s16x16 af, bf_frag;
      __builtin_memcpy(&af, &ws[wr * 16 + sub][s * 16], 32);
      __builtin_memcpy(&bf_frag, &xs_lds[wc * 16 + sub][s * 16], 32);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf_frag, acc);
    }
    __syncthreads();
  }

  const int gm = m_base + wc * 16 + sub;
  if (gm < T) {
    NX_UNROLL
    for (int i = 0; i < 8; ++i) {
      const int gn = n_base + wr * 16 + 2 * i + half;
      if (gn < N) {
        const float val = ACT ? clamp_relu2(acc[i]) : acc[i];
        if (F32_OUT) {
          static_cast<float*>(out)[static_cast<i64>(gm) * os + gn] = val;
        } else {
          static_cast<u16*>(out)[static_cast<i64>(gm) * os + gn] = to_bf(val);
        }
      }
    }
  }
}

// ---- Optional Q8_0 Dense Prefill Cache (64 GB+ hosts) ----
struct LinQ8 {
  u8* w{nullptr};
  u16* sc{nullptr};
  int N{0};
  int K{0};
  int stride{0};
};

/// Unpacks ggml Q8_0 rows (`Exl3DequantizeQ8` output: [N][K/32 * 34] bytes)
/// into `LinQ8` int8 rows + 32-row grouped BF16 scales for `k_gemm`.
NX_KERNEL(256)
k_ggml_q8_to_lin(const u8* __restrict__ q8, u8* __restrict__ w,
                 u16* __restrict__ sc, int N, int K, int stride) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int kb = blockIdx.x * 8 + wave;
  const int row = blockIdx.y;
  if (row >= N || kb >= K / 32)
    return;
  const i64 row_bytes = static_cast<i64>(K / 32) * 34;
  const u8* blk = q8 + static_cast<i64>(row) * row_bytes + kb * 34;
  if (lane == 0) {
    u16 dh = *reinterpret_cast<const u16*>(blk);
    const float df = __half2float(*reinterpret_cast<const __half*>(&dh));
    sc[(static_cast<i64>(row / 32) * (K / 32) + kb) * 32 + slot_of(row & 31)] =
        to_bf(df);
  }
  w[static_cast<i64>(row) * stride + kb * 32 + lane] = blk[2 + lane];
}

NX_DEV i32x8 wmma_iu8(uint4 a, uint4 b, i32x8 c) {
  return reinterpret_cast<i32x8>(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
      true, *reinterpret_cast<const i32x4*>(&a), true,
      *reinterpret_cast<const i32x4*>(&b),
      reinterpret_cast<int __attribute__((__vector_size__(32)))>(c), true));
}
NX_DEV f8 to_f8(i32x8 v) { return __builtin_convertvector(v, f8); }

template<int F32>
NX_KERNEL(256)
k_quant_act(const void* x, int xs, int K, u8* q, float* qs) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const i64 t = blockIdx.x;
  const auto get = [&](int c) {
    return F32 ? static_cast<const float*>(x)[t * xs + c]
               : bf(static_cast<const u16*>(x)[t * xs + c]);
  };
  for (int b = wave; b < K / 32; b += 8) {
    const float v = get(b * 32 + lane);
    const float s = wave_max(fabsf(v)) / 127.f;
    q[t * K + b * 32 + lane] =
        static_cast<u8>(static_cast<int>(s > 0.f ? rintf(v / s) : 0.f));
    if (lane == 0)
      qs[t * (K / 32) + b] = s;
  }
}

inline constexpr int GBM = 128, GBN = 128, GKS = 2, GRW = GKS * 2 + 1;
template<int ACT>
NX_KERNEL(256)
k_gemm_q8(const u8* x, const float* xs, LinQ8 m, void* out, int os, int out32,
          int T) {
  __shared__ uint4 Ws[2][GBM][GRW], Xs[2][GBN][GRW], Wsc[2][GBM / 32][GKS][4];
  __shared__ float Xsc[2][GKS][GBN];
  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15,
            par = lane >> 4, wave = tid >> 5, wr = wave & 3, wc = wave >> 2;
  const int r_block = blockIdx.x * GBM, t_block = blockIdx.y * GBN,
            kbs = m.K / 32, stages = kbs / GKS;
  const u8 *wsrc[2], *xsrc[2];
  int dst[2];
  NX_UNROLL
  for (int j = 0; j < 2; j++) {
    const int idx = tid + 256 * j, row = idx >> 2, part = idx & 3;
    dst[j] = row * GRW + part;
    wsrc[j] =
        m.w + static_cast<i64>(min(r_block + row, m.N - 1)) * m.stride + part * 16;
    xsrc[j] =
        x + static_cast<i64>(min(t_block + row, T - 1)) * m.K + part * 16;
  }
  const int sg = tid >> 3, skb = (tid >> 2) & 1, sq = tid & 3, xt = tid & 127,
            xk = tid >> 7;
  const u16* ssrc =
      m.sc +
      (static_cast<i64>(min(r_block / 32 + sg, m.N / 32 - 1)) * kbs + skb) *
          32 +
      sq * 8;
  const float* xssrc =
      xs + static_cast<i64>(min(t_block + xt, T - 1)) * kbs + xk;
  struct {
    uint4 w[2], x[2], s;
    float xs;
  } pre;
  const auto fetch = [&](int st) {
    NX_UNROLL
    for (int j = 0; j < 2; j++) {
      pre.w[j] = *reinterpret_cast<const uint4*>(wsrc[j] + st * GKS * 32);
      pre.x[j] = *reinterpret_cast<const uint4*>(xsrc[j] + st * GKS * 32);
    }
    if (tid < 32)
      pre.s = *reinterpret_cast<const uint4*>(
          ssrc + static_cast<i64>(st) * GKS * 32);
    pre.xs = xssrc[st * GKS];
  };
  const auto store = [&](int b) {
    NX_UNROLL
    for (int j = 0; j < 2; j++) {
      (&Ws[b][0][0])[dst[j]] = pre.w[j];
      (&Xs[b][0][0])[dst[j]] = pre.x[j];
    }
    if (tid < 32)
      Wsc[b][sg][skb][sq] = pre.s;
    Xsc[b][xk][xt] = pre.xs;
  };
  const int nt = min(4, (T - (t_block + wc * 64) + 15) / 16);
  f8 acc[4][2];
  NX_UNROLL
  for (int t = 0; t < 4; t++)
    acc[t][0] = acc[t][1] = f8{};
  fetch(0);
  store(0);
  __syncthreads();
  for (int st = 0; st < stages; st++) {
    const int b = st & 1;
    if (st + 1 < stages)
      fetch(st + 1);
    NX_UNROLL
    for (int k = 0; k < GKS; k++) {
      uint4 a[2][2], xv[4][2];
      f8 rs[2];
      float xsv[4];
      NX_UNROLL
      for (int i = 0; i < 2; i++) {
        NX_UNROLL
        for (int h = 0; h < 2; h++)
          a[i][h] = Ws[b][wr * 32 + 16 * i + sub][k * 2 + h];
        const uint4 sv = Wsc[b][wr][k][par * 2 + i];
        NX_UNROLL
        for (int l = 0; l < 4; l++) {
          const u32 v = reinterpret_cast<const u32*>(&sv)[l];
          rs[i][2 * l] = f_of(v << 16);
          rs[i][2 * l + 1] = f_of(v & 0xffff0000u);
        }
      }
      NX_UNROLL
      for (int t = 0; t < 4; t++) {
        NX_UNROLL
        for (int h = 0; h < 2; h++)
          xv[t][h] = Xs[b][wc * 64 + 16 * t + sub][k * 2 + h];
        xsv[t] = Xsc[b][k][wc * 64 + 16 * t + sub];
      }
      NX_UNROLL
      for (int t = 0; t < 4; t++)
        if (t < nt) {
          acc[t][0] += to_f8(wmma_iu8(a[0][1], xv[t][1],
                                      wmma_iu8(a[0][0], xv[t][0], i32x8{}))) *
                       (rs[0] * xsv[t]);
          acc[t][1] += to_f8(wmma_iu8(a[1][1], xv[t][1],
                                      wmma_iu8(a[1][0], xv[t][0], i32x8{}))) *
                       (rs[1] * xsv[t]);
        }
    }
    if (st + 1 < stages)
      store(b ^ 1);
    __syncthreads();
  }
  const int row0 = r_block + wr * 32;
  if (row0 >= m.N)
    return;
  NX_UNROLL
  for (int t = 0; t < 4; t++) {
    const int tok = t_block + wc * 64 + 16 * t + sub;
    if (tok < T)
      NX_UNROLL
      for (int i = 0; i < 2; i++)
        NX_UNROLL
        for (int l = 0; l < 8; l++) {
          const int r = row0 + 16 * i + 2 * l + par;
          if (r < m.N) {
            const float y = ACT ? clamp_relu2(acc[t][i][l]) : acc[t][i][l];
            const i64 o = static_cast<i64>(tok) * os + r;
            if (out32)
              static_cast<float*>(out)[o] = y;
            else
              static_cast<u16*>(out)[o] = to_bf(y);
          }
        }
  }
}

// ---- Embeddings, Vision Injection, 3-Stream Wide Residual & MTP Input ----
NX_KERNEL(256)
k_embed(const u16* table, const int* ids, float* S) {
  const i64 id = ids[blockIdx.x];
  NX_UNROLL
  for (int c = threadIdx.x * 4; c < D; c += 1024) {
    const f4 v = bf4(table + id * D + c);
    NX_UNROLL
    for (int k = 0; k < 3; k++)
      *reinterpret_cast<f4*>(S + (static_cast<i64>(blockIdx.x) * 3 + k) * D + c) = v;
  }
}

NX_KERNEL(256)
k_inject_vision_span(const float* __restrict__ rows, float* __restrict__ S,
                     int dst_tok0) {
  const i64 r = blockIdx.x;
  const i64 t = dst_tok0 + r;
  NX_UNROLL
  for (int c = threadIdx.x * 4; c < D; c += 1024) {
    const f4 raw = *reinterpret_cast<const f4*>(rows + r * D + c);
    // Round through BF16 to match inputs_embeds[img_mask] = image_embeds.to(bf16)
    const f4 v{bf(to_bf(raw.x)), bf(to_bf(raw.y)), bf(to_bf(raw.z)),
               bf(to_bf(raw.w))};
    NX_UNROLL
    for (int k = 0; k < 3; k++)
      *reinterpret_cast<f4*>(S + (t * 3 + k) * D + c) = v;
  }
}

struct Write {
  float keep[3]{};
  float gain[3]{};
};
struct Read {
  const u16* w{};
  u16* out{};
  float mix[3]{};
};

NX_KERNEL(256)
k_residual(float* S, const u16* u0, const u16* u1, Write wr, Read a, Read b,
           float eps) {
  __shared__ float red[8][2];
  const i64 t = blockIdx.x;
  float* s = S + t * 3 * D;
  f4 ma[3], mb[3];
  float sa = 0.f, sbb = 0.f;
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    const int c = threadIdx.x * 4 + i * 1024;
    f4 u = {0.f, 0.f, 0.f, 0.f};
    ma[i] = mb[i] = u;
    if (u0)
      u = bf4(u0 + t * D + c);
    if (u1)
      u += bf4(u1 + t * D + c);
    NX_UNROLL
    for (int k = 0; k < 3; k++) {
      f4 v = *reinterpret_cast<const f4*>(s + k * D + c);
      if (u0) {
        v = wr.keep[k] == 0.f ? u * wr.gain[k] : v * wr.keep[k] + u * wr.gain[k];
        *reinterpret_cast<f4*>(s + k * D + c) = v;
      }
      ma[i] += v * a.mix[k];
      mb[i] += v * b.mix[k];
    }
    sa += dot4(ma[i], ma[i]);
    sbb += dot4(mb[i], mb[i]);
  }
  sa = wave_sum(sa);
  sbb = wave_sum(sbb);
  if ((threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5][0] = sa;
    red[threadIdx.x >> 5][1] = sbb;
  }
  __syncthreads();
  sa = sbb = 0.f;
  NX_UNROLL
  for (int i = 0; i < 8; i++) {
    sa += red[i][0];
    sbb += red[i][1];
  }
  sa = rsqrtf(sa / D + eps);
  sbb = rsqrtf(sbb / D + eps);
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    const int c = threadIdx.x * 4 + i * 1024;
    if (a.out)
      put_bf4(a.out + t * D + c, ma[i] * sa * bf4(a.w + c));
    if (b.out)
      put_bf4(b.out + t * D + c, mb[i] * sbb * bf4(b.w + c));
  }
}

NX_KERNEL(256)
k_mtp_in(const u16* table, const int* ids, const u16* h, const u16* we,
         const u16* wh, u16* out, float eps) {
  __shared__ float red[8][2];
  const i64 t = blockIdx.x;
  const u16 *e = table + static_cast<i64>(ids[t]) * D, *g = h + t * D;
  f4 a[3], b[3];
  float sa = 0.f, sbb = 0.f;
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    const int c = threadIdx.x * 4 + i * 1024;
    a[i] = bf4(e + c);
    b[i] = bf4(g + c);
    sa += dot4(a[i], a[i]);
    sbb += dot4(b[i], b[i]);
  }
  sa = wave_sum(sa);
  sbb = wave_sum(sbb);
  if ((threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5][0] = sa;
    red[threadIdx.x >> 5][1] = sbb;
  }
  __syncthreads();
  sa = sbb = 0.f;
  NX_UNROLL
  for (int i = 0; i < 8; i++) {
    sa += red[i][0];
    sbb += red[i][1];
  }
  sa = rsqrtf(sa / D + eps);
  sbb = rsqrtf(sbb / D + eps);
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    const int c = threadIdx.x * 4 + i * 1024;
    put_bf4(out + t * 2 * D + c, a[i] * sa * bf4(we + c));
    put_bf4(out + (t * 2 + 1) * D + c, b[i] * sbb * bf4(wh + c));
  }
}

NX_KERNEL(256)
k_argmax(const float* x, int* out) {
  __shared__ float lv[8];
  __shared__ int li[8];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  float best = -INFINITY;
  int at = 0;
  for (int c = threadIdx.x * 4; c < VOCAB; c += 1024) {
    const f4 v = *reinterpret_cast<const f4*>(x + c);
    NX_UNROLL
    for (int j = 0; j < 4; j++)
      if (v[j] > best) {
        best = v[j];
        at = c + j;
      }
  }
  const auto take = [&](float v, int i) {
    if (v > best || (v == best && i < at)) {
      best = v;
      at = i;
    }
  };
  NX_UNROLL
  for (int o = 16; o > 0; o >>= 1) {
    const float v = __shfl_xor(best, o);
    const int i = __shfl_xor(at, o);
    take(v, i);
  }
  if (lane == 0) {
    lv[wave] = best;
    li[wave] = at;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    NX_UNROLL
    for (int w = 1; w < 8; w++)
      take(lv[w], li[w]);
    *out = at;
  }
}

// ---- Gated DeltaProduct (GDP) with explicit o_norm readout ----
NX_KERNEL(256)
k_gdp(const u16* __restrict__ x, const u16* __restrict__ conv,
      u16* __restrict__ ring, float* __restrict__ state, const float* a_log,
      const float* dt_bias, const u16* __restrict__ o_norm,
      u16* __restrict__ out, int p0, int T, float eps, bool has_decay_lb,
      float decay_lb) {
  constexpr int W = 8, CONV = KD * (1 + HP) + VD * HP, CH = CONV + VD,
                NC = CH / 256, NG = 1 + HP;
  static_assert(CH % 256 == 0 && 256 % VD == 0);
  __shared__ float ch[W * CH], yo[W * VD], ys[W * 8], gt[W * NG];
  const int h = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5,
            row0 = wave * 8, col0 = lane * 4;
  f4 S[8];
  {
    const float* p =
        state + (((static_cast<i64>(p0 % SLOTS) * GH + h) * VD + row0) * KD + col0);
    NX_UNROLL
    for (int r = 0; r < 8; r++)
      S[r] = p0 > 0 ? *reinterpret_cast<const f4*>(p + r * KD)
                    : f4{0.f, 0.f, 0.f, 0.f};
  }
  const auto unit = [&](f4 v, float s) {
    return v * (s / sqrtf(wave_sum(dot4(v, v)) + 1e-6f));
  };
  const float rate = -expf(a_log[h]), bias = dt_bias[h];
  int g[NC];
  f4 w[NC];
  float s0[NC], s1[NC], s2[NC];
  NX_UNROLL
  for (int j = 0; j < NC; j++) {
    const int c = threadIdx.x + 256 * j;
    g[j] = c < KD ? h * KD + c
           : c < KD * (1 + HP) ? (GH + h * HP) * KD + c - KD
           : c < CONV ? GH * (1 + HP) * KD + h * HP * VD + c - KD * (1 + HP)
                      : QKV + h * VD + c - CONV;
    if (c < CONV) {
      const auto in = [&](int t) {
        return p0 + t >= 0
                   ? bf(ring[static_cast<i64>((p0 + t) % RING) * QKV + g[j]])
                   : 0.f;
      };
      w[j] = bf4(conv + static_cast<i64>(g[j]) * 4);
      s0[j] = in(-3);
      s1[j] = in(-2);
      s2[j] = in(-1);
    }
  }
  const int gi = threadIdx.x % NG, gcol = gi ? GH + h * HP + gi - 1 : h;
  for (int t0 = 0; t0 < T; t0 += W) {
    const int n = min(W, T - t0);
    u16 raw[NC][W];
    NX_UNROLL
    for (int j = 0; j < NC; j++)
      NX_UNROLL
      for (int t = 0; t < W; t++)
        if (t < n)
          raw[j][t] = x[static_cast<i64>(t0 + t) * GIN + g[j]];
    if (threadIdx.x < W * NG && static_cast<int>(threadIdx.x) / NG < n)
      gt[threadIdx.x] =
          bf(x[static_cast<i64>(t0 + threadIdx.x / NG) * GIN + QKV + GOUT + gcol]);
    NX_UNROLL
    for (int j = 0; j < NC; j++) {
      const int c = threadIdx.x + 256 * j;
      if (c < CONV) {
        NX_UNROLL
        for (int t = 0; t < W; t++)
          if (t < n) {
            if (t0 + t >= T - RING)
              ring[static_cast<i64>((p0 + t0 + t) % RING) * QKV + g[j]] =
                  raw[j][t];
            const float v = bf(raw[j][t]),
                        a = s0[j] * w[j].x + s1[j] * w[j].y + s2[j] * w[j].z +
                            v * w[j].w;
            ch[t * CH + c] = bf(to_bf(a * sigmoid(a)));
            s0[j] = s1[j];
            s1[j] = s2[j];
            s2[j] = v;
          }
      } else {
        NX_UNROLL
        for (int t = 0; t < W; t++)
          if (t < n) {
            const float z = bf(raw[j][t]);
            ch[t * CH + c] = z * sigmoid(z);
          }
      }
    }
    __syncthreads();
    for (int t = 0; t < n; t++) {
      const float* c = ch + t * CH;
      const float d = gt[t * NG] + bias;
      float log_g = rate * (d > 20.f ? d : log1pf(expf(d)));
      if (has_decay_lb)
        log_g = fmaxf(log_g, decay_lb);
      const float e = expf(log_g);
      NX_UNROLL
      for (int r = 0; r < 8; r++)
        S[r] *= e;
      NX_UNROLL
      for (int p = 0; p < HP; p++) {
        const f4 k = unit(*reinterpret_cast<const f4*>(c + KD * (1 + p) + col0),
                          1.f);
        const float b = sigmoid(gt[t * NG + 1 + p]);
        NX_UNROLL
        for (int r = 0; r < 8; r++)
          S[r] += k * ((c[KD * (1 + HP) + p * VD + row0 + r] -
                        wave_sum(dot4(S[r], k))) *
                       b);
      }
      const f4 q =
          unit(*reinterpret_cast<const f4*>(c + col0), 0.08838834764831845f);
      float ss = 0.f;
      NX_UNROLL
      for (int r = 0; r < 8; r++) {
        const float o = wave_sum(dot4(S[r], q)) * c[CONV + row0 + r];
        ss += o * o;
        if (lane == 0)
          yo[t * VD + row0 + r] = o;
      }
      if (lane == 0)
        ys[t * 8 + wave] = ss;
      if (T <= 4 || t0 + t == T - 1) {
        float* p = state +
                   (((static_cast<i64>((p0 + t0 + t + 1) % SLOTS) * GH + h) *
                         VD +
                     row0) *
                        KD +
                    col0);
        NX_UNROLL
        for (int r = 0; r < 8; r++)
          *reinterpret_cast<f4*>(p + r * KD) = S[r];
      }
    }
    __syncthreads();
    for (int t = threadIdx.x / VD; t < n; t += 256 / VD) {
      const int i = threadIdx.x % VD;
      float ss = 0.f;
      NX_UNROLL
      for (int w8 = 0; w8 < 8; w8++)
        ss += ys[t * 8 + w8];
      const float nw = bf(o_norm[h * VD + i]);
      out[static_cast<i64>(t0 + t) * GOUT + h * VD + i] =
          to_bf(yo[t * VD + i] * rsqrtf(ss / VD + eps) * nw);
    }
    __syncthreads();
  }
}

// ---- Sparse MQA + top-2048 DSA Lightning Indexer ----
NX_KERNEL(256)
k_mqa_store(const float* P, const u16* X, const u16* kw, const u16* kb,
            const float* c1, const float* c2, u16* kv, u8* ik, float* is,
            u8* qi, float* qw, int p0, int queries, float eps) {
  __shared__ float v[IH * ID], red[16];
  const i64 t = blockIdx.x, pos = p0 + t;
  const float* p = P + t * PN;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  NX_UNROLL
  for (int i = tid; i < 2 * HD; i += 256)
    kv[pos * 2 * HD + i] = to_bf(p[PK + i]);
  if (tid < ID)
    v[tid] = p[PIK + tid];
  __syncthreads();
  if (tid < ID) {
    float mean = 0.f, var = 0.f;
    for (int i = 0; i < ID; i++)
      mean += v[i];
    mean /= ID;
    for (int i = 0; i < ID; i++) {
      const float d = v[i] - mean;
      var += d * d;
    }
    v[ID + tid] =
        (v[tid] - mean) * rsqrtf(var / ID + eps) * bf(kw[tid]) + bf(kb[tid]);
  }
  __syncthreads();
  if (tid < ID) {
    float m = 0.f;
    for (int i = 0; i < ID; i++)
      m = fmaxf(m, fabsf(v[ID + i]));
    m /= 127.f;
    ik[pos * ID + tid] =
        static_cast<u8>(static_cast<int>(m > 0.f ? rintf(v[ID + tid] / m) : 0.f));
    if (tid == 0)
      is[pos] = m;
  }
  if (!queries)
    return;
  __syncthreads();
  f4 x[3];
  float s = 0.f;
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    x[i] = bf4(X + t * D + tid * 4 + i * 1024);
    s += x[i].x + x[i].y + x[i].z + x[i].w;
  }
  s = wave_sum(s);
  if (lane == 0)
    red[wave] = s;
  __syncthreads();
  float mean = 0.f;
  NX_UNROLL
  for (int i = 0; i < 8; i++)
    mean += red[i];
  mean /= D;
  s = 0.f;
  NX_UNROLL
  for (int i = 0; i < 3; i++) {
    const f4 d = x[i] - mean;
    s += dot4(d, d);
  }
  s = wave_sum(s);
  if (lane == 0)
    red[8 + wave] = s;
  __syncthreads();
  float r = 0.f;
  NX_UNROLL
  for (int i = 0; i < 8; i++)
    r += red[8 + i];
  r = rsqrtf(r / D + eps);
  NX_UNROLL
  for (int i = tid; i < IH * ID; i += 256)
    v[i] = (p[PIQ + i] - mean * c1[i]) * r + c2[i];
  __syncthreads();
  NX_UNROLL
  for (int i = tid; i < IH * ID; i += 256) {
    const int h = i / ID;
    float m = 0.f;
    for (int j = 0; j < ID; j++)
      m = fmaxf(m, fabsf(v[h * ID + j]));
    m /= 127.f;
    qi[t * IH * ID + i] =
        static_cast<u8>(static_cast<int>(m > 0.f ? rintf(v[i] / m) : 0.f));
    if (i % ID == 0)
      qw[t * IH + h] = m * p[PIW + h];
  }
}

NX_KERNEL(256)
k_mqa_score(const u8* ik, const float* is, const u8* qi, const float* qw,
            float* scores, int stride, int p0, int T) {
  const int lane = threadIdx.x & 31, sub = lane & 15, par = lane >> 4,
            tt = blockIdx.y * 4 + (sub >> 2), t = min(tt, T - 1), h = sub & 3;
  const uint4* q =
      reinterpret_cast<const uint4*>(qi + (static_cast<i64>(t) * IH + h) * ID);
  const float w = qw[t * IH + h];
  for (int rep = 0; rep < 4; rep++) {
    const int key = blockIdx.x * 512 + rep * 128 + (threadIdx.x >> 5) * 16;
    const uint4* k =
        reinterpret_cast<const uint4*>(ik + static_cast<i64>(key + sub) * ID);
    i32x8 c = {};
    NX_UNROLL
    for (int g = 0; g < ID / 16; g++)
      c = wmma_iu8(k[g], q[g], c);
    f8 v;
    NX_UNROLL
    for (int l = 0; l < 8; l++) {
      float a = c[l] > 0 ? static_cast<float>(c[l]) * w : 0.f;
      a += __shfl_xor(a, 1);
      a += __shfl_xor(a, 2);
      v[l] = a;
    }
    if (h == 0 && tt < T)
      NX_UNROLL
      for (int l = 0; l < 8; l++) {
        const int j = key + 2 * l + par;
        if (j < stride)
          scores[static_cast<i64>(t) * stride + j] =
              j <= p0 + t ? v[l] * is[j] : -INFINITY;
      }
  }
}

inline constexpr int PICK = 1024;
NX_KERNEL(PICK)
k_mqa_pick(const float* scores, int stride, int p0, int* idx, int* count) {
  constexpr int NW = PICK / 32, U = 4;
  __shared__ int hist[256], sfx[257], wt[NW], dec[2];
  const i64 t = blockIdx.x;
  const int n = p0 + t + 1, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int* o = idx + t * SEL;
  if (n <= SEL) {
    for (int j = tid; j < n; j += PICK)
      o[j] = j;
    if (tid == 0)
      count[t] = n;
    return;
  }
  const float* s = scores + t * stride;
  const auto key = [&](int j) {
    const u32 u = __float_as_uint(s[j]);
    return u ^ (static_cast<u32>(static_cast<int>(u) >> 31) | 0x80000000u);
  };
  u32 prefix = 0;
  int need = SEL;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256)
      hist[tid] = 0;
    __syncthreads();
    const u32 hi = shift == 24 ? 0u : ~0u << (shift + 8);
    for (int base = 0; base < n; base += PICK * U) {
      u32 u[U];
      NX_UNROLL
      for (int k = 0; k < U; k++) {
        const int j = base + k * PICK + tid;
        u[k] = j < n ? key(j) : 0u;
      }
      NX_UNROLL
      for (int k = 0; k < U; k++) {
        const int j = base + k * PICK + tid;
        if (j < n && (u[k] & hi) == prefix)
          atomicAdd(&hist[(u[k] >> shift) & 255], 1);
      }
    }
    __syncthreads();
    if (tid < 256) {
      int v = hist[255 - tid];
      NX_UNROLL
      for (int d = 1; d < 32; d <<= 1) {
        const int x = __shfl_up(v, d);
        if (lane >= d)
          v += x;
      }
      if (lane == 31)
        wt[w] = v;
      sfx[255 - tid] = v;
    }
    if (tid == 0)
      sfx[256] = 0;
    __syncthreads();
    int add = 0;
    if (tid < 256)
      for (int i = 0; i < w; i++)
        add += wt[i];
    __syncthreads();
    if (tid < 256)
      sfx[255 - tid] += add;
    __syncthreads();
    if (tid < 256 && (tid == 0 || sfx[tid] >= need) && sfx[tid + 1] < need) {
      dec[0] = tid;
      dec[1] = need - sfx[tid + 1];
    }
    __syncthreads();
    prefix |= static_cast<u32>(dec[0]) << shift;
    need = dec[1];
    __syncthreads();
  }
  int gbase = 0, ebase = 0;
  for (int base = 0; base < n; base += PICK * U) {
    const int j0 = base + tid * U;
    u32 u[U];
    int ge = 0;
    NX_UNROLL
    for (int k = 0; k < U; k++) {
      const int j = j0 + k;
      u[k] = j < n ? key(j) : 0u;
      if (j < n)
        ge += u[k] > prefix ? 1 : u[k] == prefix ? 0x10000 : 0;
    }
    int v = ge;
    NX_UNROLL
    for (int d = 1; d < 32; d <<= 1) {
      const int x = __shfl_up(v, d);
      if (lane >= d)
        v += x;
    }
    if (lane == 31)
      wt[w] = v;
    __syncthreads();
    int before = v - ge, tot = 0;
    NX_UNROLL
    for (int i = 0; i < NW; i++) {
      if (i < w)
        before += wt[i];
      tot += wt[i];
    }
    int g = gbase + (before & 0xffff), e = ebase + (before >> 16);
    NX_UNROLL
    for (int k = 0; k < U; k++) {
      const int j = j0 + k;
      if (j < n) {
        if (u[k] > prefix)
          o[g++ + min(e, need)] = j;
        else if (u[k] == prefix) {
          if (e < need)
            o[g + e] = j;
          e++;
        }
      }
    }
    gbase += tot & 0xffff;
    ebase += tot >> 16;
    __syncthreads();
  }
  if (tid == 0)
    count[t] = SEL;
}

NX_KERNEL(256)
k_mqa_attend(const float* P, const u16* kv, const int* idx, const int* count,
             int p0, float* probs, float* out) {
  constexpr int KB = 256, DS = 64, KR = DS / 8 + 1, NS = HD / DS, VB = 64;
  __shared__ float q[QH * HD], red[8 * QH];
  __shared__ uint4 buf[KB * KR];
  static_assert(VB * HD / 8 + VB * QH / 4 <= KB * KR);
  const i64 t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5,
            n = count ? count[t] : p0 + t + 1;
  const int* list = idx ? idx + t * SEL : nullptr;
  float* pr = probs + t * SEL * QH;
  const float* qs = P + t * PN;
  NX_UNROLL
  for (int i = tid * 4; i < QH * HD; i += 1024)
    *reinterpret_cast<f4*>(q + i) = *reinterpret_cast<const f4*>(qs + i);
  const auto row = [&](int j) {
    return static_cast<i64>(list ? list[j] : j) * 2 * HD;
  };
  const auto reduce = [&](float* v, auto op) {
    NX_UNROLL
    for (int h = 0; h < QH; h++) {
      float m = v[h];
      NX_UNROLL
      for (int o = 16; o > 0; o >>= 1)
        m = op(m, __shfl_xor(m, o));
      if (lane == 0)
        red[wave * QH + h] = m;
    }
    __syncthreads();
    NX_UNROLL
    for (int h = 0; h < QH; h++) {
      v[h] = red[h];
      NX_UNROLL
      for (int w = 1; w < 8; w++)
        v[h] = op(v[h], red[w * QH + h]);
    }
    __syncthreads();
  };
  const int kq = tid & 63, hq = tid >> 6, nst = (n + KB - 1) / KB * NS;
  const u16* src[8];
  uint4 pre[8];
  const auto rows = [&](int j0) {
    NX_UNROLL
    for (int m = 0; m < 8; m++) {
      const int key = j0 + (tid >> 3) + 32 * m;
      src[m] = kv + (key < n ? row(key) : 0) + (tid & 7) * 8;
    }
  };
  const auto load = [&](int d0) {
    NX_UNROLL
    for (int m = 0; m < 8; m++)
      pre[m] = *reinterpret_cast<const uint4*>(src[m] + d0);
  };
  float top4[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, s[4][4];
  rows(0);
  load(0);
  for (int st = 0; st < nst; st++) {
    const int j0 = st / NS * KB, d0 = st % NS * DS;
    __syncthreads();
    NX_UNROLL
    for (int m = 0; m < 8; m++)
      buf[((tid >> 3) + 32 * m) * KR + (tid & 7)] = pre[m];
    __syncthreads();
    if (st + 1 < nst) {
      if ((st + 1) % NS == 0)
        rows(j0 + KB);
      load((st + 1) % NS * DS);
    }
    if (d0 == 0)
      NX_UNROLL
      for (int i = 0; i < 4; i++)
        NX_UNROLL
        for (int h = 0; h < 4; h++)
          s[i][h] = 0.f;
    for (int c = 0; c < DS; c += 8) {
      f4 a[4][2];
      NX_UNROLL
      for (int i = 0; i < 4; i++) {
        const u16* kp =
            reinterpret_cast<const u16*>(&buf[(kq + 64 * i) * KR + c / 8]);
        a[i][0] = bf4(kp);
        a[i][1] = bf4(kp + 4);
      }
      NX_UNROLL
      for (int h = 0; h < 4; h++)
        NX_UNROLL
        for (int j = 0; j < 2; j++) {
          const f4 b =
              *reinterpret_cast<const f4*>(q + (4 * hq + h) * HD + d0 + c + 4 * j);
          NX_UNROLL
          for (int i = 0; i < 4; i++) {
            s[i][h] += a[i][j].x * b.x;
            s[i][h] += a[i][j].y * b.y;
            s[i][h] += a[i][j].z * b.z;
            s[i][h] += a[i][j].w * b.w;
          }
        }
    }
    if (d0 == HD - DS)
      NX_UNROLL
      for (int i = 0; i < 4; i++) {
        const int key = j0 + kq + 64 * i;
        if (key < n) {
          const f4 v = f4{s[i][0], s[i][1], s[i][2], s[i][3]} * .0625f;
          *reinterpret_cast<f4*>(pr + key * QH + 4 * hq) = v;
          NX_UNROLL
          for (int l = 0; l < 4; l++)
            top4[l] = fmaxf(top4[l], v[l]);
        }
      }
  }
  float top[QH];
  NX_UNROLL
  for (int h = 0; h < QH; h++)
    top[h] = h / 4 == hq ? top4[h % 4] : -INFINITY;
  __syncthreads();
  reduce(top, [](float a, float b) { return fmaxf(a, b); });
  float sum[QH];
  NX_UNROLL
  for (int h = 0; h < QH; h++)
    sum[h] = 0.f;
  for (int j = tid; j < n; j += 256)
    NX_UNROLL
    for (int h = 0; h < QH; h += 4) {
      f4 v = *reinterpret_cast<f4*>(pr + j * QH + h);
      NX_UNROLL
      for (int l = 0; l < 4; l++) {
        v[l] = expf(v[l] - top[h + l]);
        sum[h + l] += v[l];
      }
      *reinterpret_cast<f4*>(pr + j * QH + h) = v;
    }
  __syncthreads();
  reduce(sum, [](float a, float b) { return a + b; });
  const int h0 = wave * 2;
  const float inv[2] = {1.f / sum[h0], 1.f / sum[h0 + 1]};
  uint4* Vs = buf;
  float* Ps = reinterpret_cast<float*>(buf + VB * HD / 8);
  const u16* vsrc[8];
  uint4 vpre[8];
  f4 ppre;
  const auto vrows = [&](int j0) {
    NX_UNROLL
    for (int m = 0; m < 8; m++) {
      const int key = j0 + (tid >> 5) + 8 * m;
      vsrc[m] = kv + (key < n ? row(key) : 0) + HD + (tid & 31) * 8;
    }
  };
  const auto vload = [&](int j0) {
    NX_UNROLL
    for (int m = 0; m < 8; m++)
      vpre[m] = *reinterpret_cast<const uint4*>(vsrc[m]);
    const int key = j0 + (tid >> 2);
    ppre = key < n ? *reinterpret_cast<const f4*>(pr + key * QH + (tid & 3) * 4)
                   : f4{};
  };
  f4 acc[2][2] = {};
  vrows(0);
  vload(0);
  for (int j0 = 0; j0 < n; j0 += VB) {
    __syncthreads();
    NX_UNROLL
    for (int m = 0; m < 8; m++)
      Vs[((tid >> 5) + 8 * m) * (HD / 8) + (tid & 31)] = vpre[m];
    *reinterpret_cast<f4*>(Ps + (tid >> 2) * QH + (tid & 3) * 4) = ppre;
    __syncthreads();
    if (j0 + VB < n) {
      vrows(j0 + VB);
      vload(j0 + VB);
    }
    const int m = min(VB, n - j0);
    for (int j = 0; j < m; j++) {
      const u16* v = reinterpret_cast<const u16*>(&Vs[j * (HD / 8) + lane]);
      const uint2 pb = *reinterpret_cast<const uint2*>(Ps + j * QH + h0);
      const f4 a = bf4(v), b = bf4(v + 4);
      acc[0][0] += a * f_of(pb.x);
      acc[0][1] += b * f_of(pb.x);
      acc[1][0] += a * f_of(pb.y);
      acc[1][1] += b * f_of(pb.y);
    }
  }
  NX_UNROLL
  for (int h = 0; h < 2; h++)
    NX_UNROLL
    for (int j = 0; j < 2; j++)
      *reinterpret_cast<f4*>(out + t * QH * HD + (h0 + h) * HD + lane * 8 +
                             4 * j) = acc[h][j] * inv[h];
}

inline constexpr int SPLIT = 32, MAX_SPLITS = SEL / SPLIT,
                     PART = QH * HD + 2 * QH;
NX_KERNEL(256)
k_mqa_part(const float* P, const u16* kv, const int* idx, const int* count,
           int p0, float* part) {
  __shared__ float sc[SPLIT][QH];
  const i64 t = blockIdx.y;
  const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n = count ? count[t] : p0 + t + 1, j0 = s * SPLIT;
  if (j0 >= n)
    return;
  const int* list = idx ? idx + t * SEL : nullptr;
  const auto row = [&](int j) {
    return static_cast<i64>(list ? list[j] : j) * 2 * HD;
  };
  f4 qr[QH][2];
  const float* qs = P + t * PN + lane * 8;
  NX_UNROLL
  for (int h = 0; h < QH; h++) {
    qr[h][0] = *reinterpret_cast<const f4*>(qs + h * HD);
    qr[h][1] = *reinterpret_cast<const f4*>(qs + h * HD + 4);
  }
  NX_UNROLL
  for (int i = 0; i < SPLIT / 8; i++) {
    const int k = wave + i * 8, j = j0 + k;
    float sh[QH];
    if (j < n) {
      const u16* kp = kv + row(j) + lane * 8;
      const f4 a = bf4(kp), b = bf4(kp + 4);
      NX_UNROLL
      for (int h = 0; h < QH; h++)
        sh[h] = wave_sum(dot4(a, qr[h][0]) + dot4(b, qr[h][1])) * .0625f;
    } else {
      NX_UNROLL
      for (int h = 0; h < QH; h++)
        sh[h] = -INFINITY;
    }
    if (lane == 0)
      NX_UNROLL
      for (int h = 0; h < QH; h++)
        sc[k][h] = sh[h];
  }
  __syncthreads();
  float* o = part + (t * MAX_SPLITS + s) * PART;
  {
    const int h = tid >> 4, k = tid & 15;
    const float a = sc[k][h], b = sc[k + 16][h];
    float m = fmaxf(a, b);
    NX_UNROLL
    for (int x = 8; x > 0; x >>= 1)
      m = fmaxf(m, __shfl_xor(m, x));
    const float ea = expf(a - m), eb = expf(b - m);
    float l = ea + eb;
    NX_UNROLL
    for (int x = 8; x > 0; x >>= 1)
      l += __shfl_xor(l, x);
    __syncthreads();
    sc[k][h] = ea;
    sc[k + 16][h] = eb;
    if (k == 0) {
      o[QH * HD + h] = m;
      o[QH * HD + QH + h] = l;
    }
  }
  __syncthreads();
  const int c = (tid & 63) * 4, h0 = (tid >> 6) * 4, last = min(SPLIT, n - j0);
  f4 acc[4] = {};
  for (int k = 0; k < last; k++) {
    const f4 v = bf4(kv + row(j0 + k) + HD + c),
             p = *reinterpret_cast<const f4*>(&sc[k][h0]);
    NX_UNROLL
    for (int h = 0; h < 4; h++)
      acc[h] += v * p[h];
  }
  NX_UNROLL
  for (int h = 0; h < 4; h++)
    *reinterpret_cast<f4*>(o + (h0 + h) * HD + c) = acc[h];
}

NX_KERNEL(256)
k_mqa_merge(const float* part, const int* count, int p0, float* out) {
  const i64 t = blockIdx.x;
  const int tid = threadIdx.x, h = tid >> 4, c = (tid & 15) * 16,
            n = count ? count[t] : p0 + t + 1, runs = (n + SPLIT - 1) / SPLIT;
  const float* base = part + t * MAX_SPLITS * PART;
  float m = -INFINITY;
  for (int s = 0; s < runs; s++)
    m = fmaxf(m, base[s * PART + QH * HD + h]);
  f4 acc[4] = {};
  float l = 0.f;
  for (int s = 0; s < runs; s++) {
    const float *o = base + s * PART, w = expf(o[QH * HD + h] - m);
    l += w * o[QH * HD + QH + h];
    NX_UNROLL
    for (int i = 0; i < 4; i++)
      acc[i] += *reinterpret_cast<const f4*>(o + h * HD + c + 4 * i) * w;
  }
  const float inv = 1.f / l;
  NX_UNROLL
  for (int i = 0; i < 4; i++)
    *reinterpret_cast<f4*>(out + t * QH * HD + h * HD + c + 4 * i) =
        acc[i] * inv;
}

// ---- Latent MoE Router, Mixed-Width WMMA Grouping, and Normed Sum ----
NX_KERNEL(256)
k_route(const float* logits, int stride, const float* bias, bool logit_space,
        float routed_scale, int* ids, float* weights) {
  __shared__ float key[NE], val[TOPK];
  __shared__ int top[TOPK];
  const i64 t = blockIdx.x;
  const int tid = threadIdx.x;
  float sg[2];
  NX_UNROLL
  for (int i = 0; i < 2; i++) {
    const int e = tid + i * 256;
    const float lg = logits[t * stride + e];
    sg[i] = sigmoid(lg);
    key[e] = (logit_space ? lg : sg[i]) + bias[e];
  }
  __syncthreads();
  NX_UNROLL
  for (int i = 0; i < 2; i++) {
    const int e = tid + i * 256;
    const float k = key[e];
    int rank = 0;
    for (int j = 0; j < NE; j++)
      rank += key[j] > k || (key[j] == k && j < e);
    if (rank < TOPK) {
      top[rank] = e;
      val[rank] = sg[i];
    }
  }
  __syncthreads();
  if (tid < TOPK) {
    float sum = 0.f;
    NX_UNROLL
    for (int i = 0; i < TOPK; i++)
      sum += val[i];
    ids[t * TOPK + tid] = top[tid];
    weights[t * TOPK + tid] = val[tid] / fmaxf(sum, 1e-20f) * routed_scale;
  }
}

/// Converts BF16 `[n]` to FP16 `[n]` for `Exl3LinearGemm` fused_input.
NX_KERNEL(256)
k_bf16_to_f16(const u16* __restrict__ src, __half* __restrict__ dst, i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n)
    dst[i] = __float2half(bf(src[i]));
}

NX_KERNEL(256)
k_moe_count(const int* ids, int pairs, int* count) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < pairs)
    atomicAdd(&count[ids[i]], 1);
}

/// Builds `bounds[NE + 1]` and `route_tiles` (`(rt << 16) | e`, 128 rows/tile)
/// matching `rocm::Exl3GemmRoute`.
NX_KERNEL(32)
k_moe_plan(const int* count, int* bounds, int* write_cursor, int* route_tiles,
           int* n_tiles) {
  if (threadIdx.x != 0)
    return;
  int off = 0, nt = 0;
  for (int e = 0; e < NE; ++e) {
    bounds[e] = off;
    write_cursor[e] = off;
    const int c = count[e];
    const int tiles128 = (c + 127) / 128;
    for (int rt = 0; rt < tiles128; ++rt)
      route_tiles[nt++] = (rt << 16) | e;
    off += c;
  }
  bounds[NE] = off;
  *n_tiles = nt;
}

NX_KERNEL(256)
k_moe_place(const int* ids, int pairs, int* write_cursor, int* x_rows,
            int* orig_pair_ids) {
  const int pair = blockIdx.x * 256 + threadIdx.x;
  if (pair < pairs) {
    const int pos = atomicAdd(&write_cursor[ids[pair]], 1);
    x_rows[pos] = pair / TOPK;
    orig_pair_ids[pos] = pair;
  }
}

/// Weighted top-10 sum + RMSNorm(`LAT=768`, `eps`) + `* norm_w` -> BF16 `[T, 768]`.
NX_KERNEL(256)
k_expert_sum_norm(const float* __restrict__ y, const float* __restrict__ weights,
                  const u16* __restrict__ norm_w, u16* __restrict__ out_bf16,
                  float eps) {
  __shared__ float red[8];
  const i64 t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  float val[3];
  float ss = 0.f;
  NX_UNROLL
  for (int j = 0; j < 3; ++j) {
    const int c = tid + j * 256;  // 3 * 256 == 768 == LAT
    float sum = 0.f;
    NX_UNROLL
    for (int k = 0; k < TOPK; ++k)
      sum += weights[t * TOPK + k] * y[(t * TOPK + k) * LAT + c];
    val[j] = sum;
    ss += sum * sum;
  }
  ss = wave_sum(ss);
  if (lane == 0)
    red[wave] = ss;
  __syncthreads();
  ss = 0.f;
  NX_UNROLL
  for (int w = 0; w < 8; ++w)
    ss += red[w];
  const float scale = rsqrtf(ss / LAT + eps);
  NX_UNROLL
  for (int j = 0; j < 3; ++j) {
    const int c = tid + j * 256;
    out_bf16[t * LAT + c] = to_bf(val[j] * scale * bf(norm_w[c]));
  }
}

// ---- Rank-R PEFT LoRA Residual Kernels (y_bf16 += mult * ((x @ A^T) @ B^T)) ----
template<int F32_IN>
NX_KERNEL(256)
k_lora_down(const void* __restrict__ x, int xs, const float* __restrict__ a,
            int K, int R, float* __restrict__ tmp) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const float* arow = a + static_cast<i64>(r) * K;
  float acc = 0.f;
  for (int c = tid * 4; c < K; c += 1024) {
    const f4 af = *reinterpret_cast<const f4*>(arow + c);
    const f4 xf = F32_IN ? *reinterpret_cast<const f4*>(
                               static_cast<const float*>(x) +
                               static_cast<i64>(t) * xs + c)
                         : bf4(static_cast<const u16*>(x) +
                               static_cast<i64>(t) * xs + c);
    acc += dot4(af, xf);
  }
  acc = wave_sum(acc);
  if (lane == 0)
    red[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.f;
    NX_UNROLL
    for (int w = 0; w < 8; ++w)
      s += red[w];
    tmp[static_cast<i64>(t) * R + r] = s;
  }
}

NX_KERNEL(256)
k_lora_up_add(const float* __restrict__ tmp, const float* __restrict__ b,
              int N, int R, float mult, u16* __restrict__ y_bf16, int ys) {
  const int col = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (col >= N)
    return;
  const float* trow = tmp + static_cast<i64>(t) * R;
  const float* brow = b + static_cast<i64>(col) * R;
  float acc = 0.f;
  for (int r = 0; r < R; ++r)
    acc += trow[r] * brow[r];
  u16& dst = y_bf16[static_cast<i64>(t) * ys + col];
  dst = to_bf(bf(dst) + mult * acc);
}

}  // namespace gufo::ext::nemochonk_exl3::kernels

#endif  // NEMOCHONK_EXL3_KERNELS_HPP_
